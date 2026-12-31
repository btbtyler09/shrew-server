"""/health concurrency section (v0.3.7): capacity + live conversion activity.

Acceptance list from the issue: queued->running transitions, aggregation,
effective-limit math, presence in healthy/degraded/unhealthy responses, both
endpoints tracked, shared per-worker gate, release on completion / error /
cancellation, no live inference from /health.
"""
import asyncio
import contextlib
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from PIL import Image

import app.server as server_module
from app.models import PipelineResult
from app.pipeline import CancelledException
from app.server import ServerConfig, app

GOOD_PAGE_JSON = json.dumps({
    "metadata": {"title": None, "authors": [], "organization": None,
                 "year": None, "doc_type": "report"},
    "summary": "s",
    "semantic_chunks": [{"chunk_id": "1", "title": "T", "content": "c",
                          "keywords": [], "section_type": "introduction"}],
    "figures": [], "tables": [],
})


class FakeVLMClient:
    ready = True

    def __init__(self, base_url=None, model=None, api_key=None, **kwargs):
        self.base_url = base_url
        self.model = model or "shrew-9b"

    def is_ready(self):
        return type(self).ready

    def readiness_snapshot(self):
        return {"ready": type(self).ready, "age_s": 0.0, "ever_ok": True}

    def probe(self, timeout=10, do_inference=None):
        return ("ok", None)

    def health_check(self, timeout=10):
        return type(self).ready

    def chat_completion(self, messages, max_tokens=8192, temperature=0.2,
                         timeout=None, extra_params=None):
        return {"choices": [{"finish_reason": "stop",
                              "message": {"content": GOOD_PAGE_JSON}}]}


@pytest.fixture
def api_client(monkeypatch, tmp_path):
    try:
        from fastapi.testclient import TestClient
    except Exception as e:
        pytest.skip(f"fastapi TestClient unavailable: {e}")

    monkeypatch.setenv("SHREW_CONCURRENCY_DIR", str(tmp_path / "leases"))
    FakeVLMClient.ready = True
    monkeypatch.setattr("app.server.VLMClient", FakeVLMClient)
    monkeypatch.setattr("app.structured_pipeline.VLMClient", FakeVLMClient)
    monkeypatch.setattr(server_module, "_config", ServerConfig(
        vlm_url="http://fake-vlm", vlm_model="shrew-9b",
        workers=2, pipeline_concurrency=1, vlm_concurrency=4,
    ))
    monkeypatch.setattr(server_module, "_figure_converter", None)
    monkeypatch.setattr(server_module, "_shrew_lora_map", None)
    monkeypatch.setattr(server_module, "_shrew_lora_format", "none")
    monkeypatch.setattr(server_module, "_vlm_pool", ThreadPoolExecutor(max_workers=2))
    monkeypatch.setattr(server_module, "_pipeline_gate", threading.Semaphore(1))
    monkeypatch.setattr(server_module, "SMALL_FILE_MB", 0.0)     # these tests need the one place for all

    return TestClient(app)


def _upload_png():
    buf = io.BytesIO()
    Image.new("RGB", (400, 500), "white").save(buf, format="PNG")
    buf.seek(0)
    return {"file": ("doc.png", buf, "image/png")}


def _wait_until(pred, timeout=15.0, msg="condition"):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {msg}")


def _conversions(api_client):
    # These tests assert the lease COUNTS; the additive `active` live-telemetry
    # list (GitLab #24) is exercised in test_health_telemetry.py.
    conv = api_client.get("/health").json()["concurrency"]["conversions"]
    return {k: conv[k] for k in ("running", "queued")}


class _BlockingPipeline:
    """Stands in for run_structured_pipeline: parks until released, honoring
    progress cancellation like the real pipeline (raises CancelledException)."""

    def __init__(self):
        self.release = threading.Event()
        self.entered = threading.Event()

    def __call__(self, tmp_path, output_dir, config, progress=None, raw=False,
                 client=None, trace=None, **kwargs):   # **kwargs: summary_mode/summary_max_chars
        self.entered.set()
        give_up = time.time() + 60      # a failed check never sets release: end, so that the test can report it
        while not self.release.wait(timeout=0.05) and time.time() < give_up:
            if progress is not None and progress.is_cancelled():
                raise CancelledException()
        return PipelineResult("# ok", {}, {"total_pages": 1, "total_figures": 0,
                                           "total_time_seconds": 0.0})


# ── capacity math + presence in every status ───────────────────────────────


def test_health_reports_capacity_and_effective_limits(api_client):
    body = api_client.get("/health").json()
    conc = body["concurrency"]
    assert conc["workers"] == 2
    assert conc["pipeline"] == {"per_worker_limit": 1, "effective_limit": 2, "small_file_places": 0}
    assert conc["vlm"] == {"limit": 4, "cross_process": True, "in_flight": 0}
    assert {k: conc["conversions"][k] for k in ("running", "queued")} == {"running": 0, "queued": 0}


def test_unhealthy_response_still_carries_concurrency(api_client):
    FakeVLMClient.ready = False
    resp = api_client.get("/health")
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "unhealthy"
    assert body["concurrency"]["pipeline"]["effective_limit"] == 2


def test_degraded_response_still_carries_concurrency(api_client, monkeypatch):
    monkeypatch.setattr(server_module, "empty_200_streak",
                        lambda: server_module.EMPTY_200_ALERT_THRESHOLD)
    resp = api_client.get("/health")
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "degraded"
    assert "concurrency" in body


def test_health_carries_no_secrets_in_concurrency(api_client):
    conc = api_client.get("/health").json()["concurrency"]
    blob = json.dumps(conc)
    assert "http" not in blob and "/" not in blob.replace("\\/", "")
    assert set(conc) == {"workers", "pipeline", "vlm", "conversions"}


# ── live activity through the endpoints ─────────────────────────────────────


def test_convert_transitions_queued_to_running_and_releases(api_client, monkeypatch):
    fake = _BlockingPipeline()
    monkeypatch.setattr(server_module, "run_structured_pipeline", fake)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut1 = pool.submit(api_client.post, "/v1/convert", files=_upload_png())
        assert fake.entered.wait(10), "first conversion never started"
        _wait_until(lambda: _conversions(api_client) == {"running": 1, "queued": 0},
                    msg="first request running")

        # Second request queues behind the size-1 gate: queued, NOT running.
        fut2 = pool.submit(api_client.post, "/v1/convert", files=_upload_png())
        _wait_until(lambda: _conversions(api_client) == {"running": 1, "queued": 1},
                    msg="second request queued")

        fake.release.set()
        assert fut1.result(timeout=30).status_code == 200
        assert fut2.result(timeout=30).status_code == 200
    _wait_until(lambda: _conversions(api_client) == {"running": 0, "queued": 0},
                msg="all leases released")


def test_stream_and_convert_share_one_pipeline_gate(api_client, monkeypatch):
    """With a size-1 gate held by a non-stream conversion, a STREAM conversion
    must queue — the streaming route has no separate capacity."""
    fake = _BlockingPipeline()
    monkeypatch.setattr(server_module, "run_structured_pipeline", fake)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut1 = pool.submit(api_client.post, "/v1/convert", files=_upload_png())
        assert fake.entered.wait(10)
        _wait_until(lambda: _conversions(api_client)["running"] == 1,
                    msg="convert running")

        fut2 = pool.submit(api_client.post, "/v1/convert/stream", files=_upload_png())
        _wait_until(lambda: _conversions(api_client) == {"running": 1, "queued": 1},
                    msg="stream queued behind convert")

        fake.release.set()
        assert fut1.result(timeout=30).status_code == 200
        assert fut2.result(timeout=30).status_code == 200
    _wait_until(lambda: _conversions(api_client) == {"running": 0, "queued": 0},
                msg="all leases released")


def test_stream_conversion_is_tracked(api_client, monkeypatch):
    fake = _BlockingPipeline()
    monkeypatch.setattr(server_module, "run_structured_pipeline", fake)

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(api_client.post, "/v1/convert/stream", files=_upload_png())
        assert fake.entered.wait(10), "stream conversion never started"
        _wait_until(lambda: _conversions(api_client) == {"running": 1, "queued": 0},
                    msg="stream running")
        fake.release.set()
        assert fut.result(timeout=30).status_code == 200
    _wait_until(lambda: _conversions(api_client) == {"running": 0, "queued": 0},
                msg="stream lease released")


def test_pipeline_error_releases_lease(api_client, monkeypatch):
    def _boom(*a, **k):
        raise ValueError("synthetic pipeline failure")
    monkeypatch.setattr(server_module, "run_structured_pipeline", _boom)
    resp = api_client.post("/v1/convert", files=_upload_png())
    assert resp.status_code == 500
    assert _conversions(api_client) == {"running": 0, "queued": 0}


def test_queued_request_cancelled_by_deadline_releases_lease(api_client, monkeypatch):
    """A request cancelled while WAITING for capacity (deadline fires in the
    queue) must release its queued lease and answer 500 (timed_out) — the running
    conversion is untouched."""
    monkeypatch.setenv("SHREW_CONVERT_DEADLINE_S", "1")
    fake = _BlockingPipeline()
    monkeypatch.setattr(server_module, "run_structured_pipeline", fake)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut1 = pool.submit(api_client.post, "/v1/convert", files=_upload_png())
        assert fake.entered.wait(10)
        _wait_until(lambda: _conversions(api_client)["running"] == 1,
                    msg="first running")
        # Queued request hits the 1s deadline before capacity frees up.
        # (The deadline also cancels fut1's watcher-cancelled pipeline: the
        # fake honors cancellation, so fut1 comes back 500 as well.)
        fut2 = pool.submit(api_client.post, "/v1/convert", files=_upload_png())
        assert fut2.result(timeout=30).status_code == 500
        _wait_until(lambda: _conversions(api_client)["queued"] == 0,
                    msg="queued lease released")
        fake.release.set()
        fut1.result(timeout=30)
    _wait_until(lambda: _conversions(api_client) == {"running": 0, "queued": 0},
                msg="all leases released")


def test_health_never_calls_inference(api_client, monkeypatch):
    calls = []
    monkeypatch.setattr(FakeVLMClient, "chat_completion",
                        lambda self, *a, **k: calls.append(1))
    for _ in range(3):
        api_client.get("/health")
    assert calls == []


def test_vlm_gate_serializes_across_clients(monkeypatch, tmp_path):
    """VLM_CONCURRENCY=1: two concurrent chat_completion calls must serialize
    on the machine-wide slot gate — never overlap."""
    import app.vlm_client as vc
    monkeypatch.setenv("SHREW_CONCURRENCY_DIR", str(tmp_path / "leases"))
    monkeypatch.setenv("VLM_CONCURRENCY", "1")

    active = []
    overlap = []

    def _fake_post(url, call=None, headers=None, json=None, timeout=None):
        active.append(1)
        if len(active) > 1:
            overlap.append(len(active))
        time.sleep(0.15)
        active.pop()

        class R:
            def raise_for_status(self):
                pass

            def json(self):
                return {"choices": [{"finish_reason": "stop",
                                      "message": {"content": "{}"}}],
                        "usage": {}}
        return R()

    monkeypatch.setattr(vc, "_post", _fake_post)
    client = vc.VLMClient("http://unused", "m")
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(client.chat_completion, [{"role": "user", "content": "x"}])
                for _ in range(3)]
        for f in futs:
            f.result(timeout=30)
    assert overlap == [], f"calls overlapped despite VLM_CONCURRENCY=1: {overlap}"


@pytest.mark.parametrize("state", ["ok", "unhealthy", "degraded"])
def test_health_names_the_version_in_every_state(api_client, monkeypatch, state):
    """After an update, one look must say which version runs."""
    from app import __version__
    if state == "unhealthy":
        monkeypatch.setattr(FakeVLMClient, "ready", False)
    if state == "degraded":
        monkeypatch.setattr(server_module, "empty_200_streak", lambda: 10_000)
    body = api_client.get("/health").json()
    assert body["status"] == state and body["server_version"] == __version__


def test_a_health_check_never_removes_a_new_request(api_client, monkeypatch):
    """/health can look between the creation of the lease file and its lock. It
    took the file for one of a dead process and deleted it; the request then
    ended with HTTP 500, because its file was gone."""
    from app import concurrency
    real, looked = concurrency.fcntl.flock, []

    def flock(fd, how):
        if not looked:
            looked.append(True)
            concurrency.snapshot()
        return real(fd, how)
    monkeypatch.setattr(concurrency.fcntl, "flock", flock)
    fake = _BlockingPipeline()
    fake.release.set()
    monkeypatch.setattr(server_module, "run_structured_pipeline", fake)
    resp = api_client.post("/v1/convert", files=_upload_png())
    assert looked and resp.status_code == 200, resp.text


def test_a_lost_lease_file_does_not_stop_a_conversion(tmp_path, monkeypatch):
    from app import concurrency
    monkeypatch.setenv("SHREW_CONCURRENCY_DIR", str(tmp_path / "leases"))
    lease = concurrency.new_lease()
    os.unlink(lease._path)
    lease.mark_running()
    lease.release()
    assert concurrency.snapshot() == {"running": 0, "queued": 0}


# ── a model server that takes the question and does not answer ──────────────


def _ask_together(coroutines, threads=None):
    """All requests on one event loop, as in the real server. `threads`: size of
    the common pool (the default is the number of processors + 4, at most 32)."""
    import httpx

    async def run():
        if threads:
            asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(threads))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=30) as client:
            return await asyncio.gather(*(c(client) for c in coroutines))
    start = time.time()
    return asyncio.run(run()), time.time() - start


@pytest.fixture
def silent_model(api_client, monkeypatch):
    asked = []

    def is_ready(self):
        asked.append(self.base_url)
        time.sleep(3)
        return True
    monkeypatch.setattr(FakeVLMClient, "is_ready", is_ready)
    return asked


def test_health_answers_soon_when_the_model_server_is_silent(silent_model):
    answers, seconds = _ask_together([lambda c: c.get("/health")] * 5)
    assert [a.status_code for a in answers] == [200] * 5 and seconds < 2.5
    assert len(silent_model) == 1       # one question for all who ask


@pytest.mark.parametrize("known, status", [({"ever_ok": False}, 503), ({"ever_ok": True, "transport_errors": {"tripped": True}}, 503)])
def test_a_silent_model_server_that_was_never_good_is_named(silent_model, monkeypatch, known, status):
    monkeypatch.setattr(FakeVLMClient, "readiness_snapshot", lambda self: known)
    answers, seconds = _ask_together([lambda c: c.get("/health")])
    assert answers[0].status_code == status and "vlm" in answers[0].json()["unavailable"] and seconds < 2.5


def test_a_document_does_not_hold_up_other_requests_while_the_model_server_is_silent(silent_model, monkeypatch):
    fake = _BlockingPipeline()
    fake.release.set()
    monkeypatch.setattr(server_module, "run_structured_pipeline", fake)

    async def version(client):
        await asyncio.sleep(0.5)            # the document is there first
        start = time.time()
        await client.get("/openapi.json")
        return time.time() - start
    (document, waited), _ = _ask_together([lambda c: c.post("/v1/convert", files=_upload_png()), version])
    assert document.status_code == 200 and waited < 1.5


def test_forty_documents_at_once_all_get_an_answer(api_client, monkeypatch):
    """Each waiting document held a thread of the common pool. With more of them
    than threads, the document whose turn it was found none: no document went
    on, and /health had to wait too."""
    fake = _BlockingPipeline()
    monkeypatch.setattr(server_module, "run_structured_pipeline", fake)

    async def health(client):
        await asyncio.sleep(2)
        start = time.time()
        answer = await client.get("/health")
        fake.release.set()
        return answer.json()["concurrency"]["conversions"]["queued"], time.time() - start
    results, _ = _ask_together([lambda c: c.post("/v1/convert", files=_upload_png())] * 40 + [health])
    assert results[-1][0] >= 30 and results[-1][1] < 1.5
    assert {r.status_code for r in results[:-1]} == {200}


def test_open_streams_do_not_take_the_place_of_a_document(api_client, monkeypatch):
    """Each open stream held a thread while it waited for its turn. A document
    that got its turn found none, kept the turn, and nothing went on."""
    monkeypatch.setattr(server_module, "run_structured_pipeline",
                        lambda *a, **k: time.sleep(0.05) or PipelineResult("# ok", {}, {"total_pages": 1}))
    results, _ = _ask_together([lambda c: c.post("/v1/convert/stream", files=_upload_png())] * 40
                               + [lambda c: c.post("/v1/convert", files=_upload_png())] * 4, threads=4)
    assert {r.status_code for r in results} == {200}
    assert all('"markdown"' in r.text for r in results)
    assert _conversions(api_client) == {"running": 0, "queued": 0}


def test_a_stream_that_its_client_left_gives_up_its_place(api_client, monkeypatch):
    fake = _BlockingPipeline()
    monkeypatch.setattr(server_module, "run_structured_pipeline", fake)

    async def leave(client):
        first = asyncio.ensure_future(client.post("/v1/convert", files=_upload_png()))
        while not fake.entered.is_set():
            await asyncio.sleep(0.05)
        stream = asyncio.ensure_future(client.post("/v1/convert/stream", files=_upload_png()))
        while (await _counts(client)) != {"running": 1, "queued": 1}:
            await asyncio.sleep(0.05)
        stream.cancel()
        left = time.time()
        while (await _counts(client))["queued"] and time.time() - left < 5:
            await asyncio.sleep(0.05)
        waiting = (await _counts(client))["queued"]
        fake.release.set()
        await first
        return waiting

    async def _counts(client):
        conv = (await client.get("/health")).json()["concurrency"]["conversions"]
        return {k: conv[k] for k in ("running", "queued")}
    (waiting,), _ = _ask_together([leave])
    assert waiting == 0


def test_a_telemetry_disk_that_stands_still_does_not_stop_the_server(api_client, monkeypatch):
    """The compose file puts the telemetry on a disk. A conversion wrote there on
    the event loop, and /health read there: a disk that stood still for a minute
    stopped every request."""
    from app import telemetry
    monkeypatch.setattr(server_module, "run_structured_pipeline",
                        lambda *a, **k: PipelineResult("# ok", {}, {"total_pages": 1}))
    disk, asked = threading.Event(), threading.Event()

    def stands_still(*args, **kwargs):
        asked.set()
        disk.wait(8)
        return []
    monkeypatch.setattr(telemetry.os, "fsync", stands_still)
    monkeypatch.setattr(telemetry, "read_live", stands_still)

    async def ask(client):
        document = asyncio.ensure_future(client.post("/v1/convert", files=_upload_png()))
        while not asked.is_set():
            await asyncio.sleep(0.05)
        start = time.time()
        health = await client.get("/health")
        waited = time.time() - start
        disk.set()
        return health, waited, await document
    ((health, waited, document),), _ = _ask_together([ask])
    assert health.status_code == 200 and waited < 5
    assert health.json()["concurrency"]["conversions"]["running"] == 1
    assert document.status_code == 200


def test_folders_that_stand_still_do_not_stop_the_server(api_client, monkeypatch):
    """Lease files and telemetry can be on a disk. While it stands still, documents
    and streams wait, /health answers, and afterwards everybody gets an answer."""
    from app import concurrency, telemetry
    monkeypatch.setattr(server_module, "_pipeline_gate", threading.Semaphore(3))
    fake = _BlockingPipeline()
    monkeypatch.setattr(server_module, "run_structured_pipeline", fake)
    disk = threading.Event()
    disk.set()
    for module in (concurrency, telemetry):
        def stands_still(*args, _dir=module._dir):
            disk.wait(12)
            return _dir(*args)
        monkeypatch.setattr(module, "_dir", stands_still)

    async def ask(client):
        both = ("/v1/convert", "/v1/convert/stream")
        running = [asyncio.ensure_future(client.post(url, files=_upload_png())) for url in both]
        while (await client.get("/health")).json()["concurrency"]["conversions"]["running"] < 2:
            await asyncio.sleep(0.05)
        disk.clear()
        waiting = [asyncio.ensure_future(client.post(url, files=_upload_png())) for url in both * 3]
        times, answers = [], []
        for _ in range(3):
            start = time.time()
            answers.append(await client.get("/health"))
            times.append(time.time() - start)
        fake.release.set()
        disk.set()
        return times, answers, await asyncio.gather(*running, *waiting)
    ((times, answers, documents),), _ = _ask_together([ask])
    assert max(times) < 3 and {a.status_code for a in answers} == {200}
    counts = answers[-1].json()["concurrency"]
    assert counts["conversions"]["running"] == 2            # the last known state
    assert counts["no_answer_from"] == ["conversions", "vlm", "active"]
    assert [d.status_code for d in documents] == [200] * 8
    assert all("# ok" in d.text or '"markdown"' in d.text for d in documents)
    assert _conversions(api_client) == {"running": 0, "queued": 0}
    assert "no_answer_from" not in api_client.get("/health").json()["concurrency"]


def test_a_client_that_leaves_during_the_upload_leaves_no_file(api_client, monkeypatch, tmp_path):
    from app import concurrency
    disk, asked, was = threading.Event(), threading.Event(), concurrency._dir

    def stands_still():
        asked.set()
        disk.wait(10)
        return was()
    kept = []
    save = server_module._save_upload
    monkeypatch.setattr(server_module, "_save_upload", lambda f: kept.append(save(f)) or kept[-1])
    monkeypatch.setattr(concurrency, "_dir", stands_still)

    async def leave(client):
        request = asyncio.ensure_future(client.post("/v1/convert", files=_upload_png()))
        while not asked.is_set():
            await asyncio.sleep(0.05)
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
        disk.set()
        for _ in range(100):
            if not os.path.exists(kept[0]):
                break
            await asyncio.sleep(0.05)
    _ask_together([leave])
    assert len(kept) == 1 and not os.path.exists(kept[0])
    assert _conversions(api_client) == {"running": 0, "queued": 0}


def test_a_document_that_ends_at_the_moment_it_starts_leaves_no_lease(tmp_path, monkeypatch):
    """A clean-up can delete the lease while the conversion marks it as running."""
    from app import concurrency
    monkeypatch.setenv("SHREW_CONCURRENCY_DIR", str(tmp_path / "leases"))
    with ThreadPoolExecutor(2) as pool:
        for _ in range(200):
            lease, together = concurrency.new_lease(), threading.Barrier(2)
            for done in [pool.submit(lambda step=step: (together.wait(5), step())) for step in (lease.mark_running, lease.release)]:
                done.result(timeout=10)
    assert concurrency.snapshot() == {"running": 0, "queued": 0}
    assert os.listdir(tmp_path / "leases") == []


def test_documents_that_are_cancelled_at_their_start_leave_nothing(api_client, monkeypatch, tmp_path):
    monkeypatch.setattr(server_module, "_pipeline_gate", threading.Semaphore(8))
    monkeypatch.setattr(server_module, "run_structured_pipeline",
                        lambda *a, **k: PipelineResult("# ok", {}, {"total_pages": 1}))
    kept, take_in = [], server_module._take_in
    monkeypatch.setattr(server_module, "_take_in", lambda f: kept.append(take_in(f)) or kept[-1])

    async def leave(client, wait):
        request = asyncio.ensure_future(client.post("/v1/convert", files=_upload_png()))
        await asyncio.sleep(wait)
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
    for part in range(10):      # 200 documents, cancelled between 0 and 0.2 s after their start
        _ask_together([lambda c, wait=(i * 10 + part) / 1000: leave(c, wait) for i in range(20)])
    _wait_until(lambda: _conversions(api_client) == {"running": 0, "queued": 0}, msg="no document")
    _wait_until(lambda: os.listdir(tmp_path / "leases") == [name for name in os.listdir(tmp_path / "leases")
                                                            if not name.endswith(".lease")], msg="no lease file")
    _wait_until(lambda: not [p for taken in kept for p in taken[:2] if os.path.exists(p)], msg="no upload")
    assert len(kept) > 50


def test_an_upload_that_is_saved_after_its_loop_ended_leaves_nothing(api_client, monkeypatch, tmp_path):
    """The caller leaves, and the server stops, while the upload is still being saved."""
    saved, take_in = threading.Event(), server_module._take_in

    def slow(upload):
        saved.wait(10)
        return take_in(upload)
    monkeypatch.setattr(server_module, "_take_in", slow)

    async def leave():
        request = asyncio.ensure_future(server_module._admit(server_module.UploadFile(io.BytesIO(b"made up"), filename="a.txt")))
        await asyncio.sleep(0.05)
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
    asyncio.run(leave())
    saved.set()
    _wait_until(lambda: _conversions(api_client) == {"running": 0, "queued": 0}, timeout=3, msg="no document")


# ── first come, first served ───────────────────────────────────────────────


class _InTurn:
    """Stands in for run_structured_pipeline. The width of the picture is the number of the document.
    Document 0 holds the only place until ``go``; ``bad`` documents fail."""

    def __init__(self, bad=()):
        self.order, self.go, self.bad = [], threading.Event(), bad

    def __call__(self, tmp_path, output_dir, config, progress=None, **kwargs):
        with Image.open(tmp_path) as picture:
            number = picture.width - 400
        self.order.append(number)
        if number == 0:
            assert self.go.wait(60)
        time.sleep(0.02)
        if number in self.bad:
            raise ValueError("this document fails")
        return PipelineResult("# ok", {}, {"total_pages": 1})


def _numbered(number):
    buf = io.BytesIO()
    Image.new("RGB", (400 + number, 500), "white").save(buf, format="PNG")
    return {"file": ("doc.png", buf.getvalue(), "image/png")}


async def _arrive(client, fake, routes):
    """One document after the other: the next one comes when the one before waits for its place."""
    documents = []
    for number, route in enumerate(routes):
        documents.append(asyncio.ensure_future(client.post(route, files=_numbered(number))))
        for _ in range(200):
            counts = (await client.get("/health")).json()["concurrency"]["conversions"]
            if counts["running"] == 1 and counts["queued"] == number and (number or fake.order):
                break
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.12)
    return documents


_C, _S = "/v1/convert", "/v1/convert/stream"


@pytest.mark.parametrize("routes", [[_C] * 9, [_S] * 9, [_C, _C, _S, _C, _S, _S, _C, _S, _C]],
                         ids=["convert", "stream", "both"])
def test_the_document_that_waits_longest_gets_the_next_place(api_client, monkeypatch, routes):
    fake = _InTurn()
    monkeypatch.setattr(server_module, "run_structured_pipeline", fake)

    async def ask(client):
        documents = await _arrive(client, fake, routes)
        fake.go.set()
        return await asyncio.gather(*documents)
    (answers,), _ = _ask_together([ask])
    assert [a.status_code for a in answers] == [200] * len(routes)
    assert fake.order == list(range(len(routes)))


def test_documents_that_leave_or_fail_do_not_hold_the_line(api_client, monkeypatch):
    """1 is the first in line when its client leaves, 4 stands in the middle, and 8 is the last; 3 fails."""
    fake = _InTurn(bad=(3,))
    monkeypatch.setattr(server_module, "run_structured_pipeline", fake)

    async def ask(client):
        documents = await _arrive(client, fake, [_C, _C, _S, _C, _S, _C, _S, _C, _C])
        for number in (1, 4, 8):
            documents[number].cancel()
        await asyncio.gather(*(documents[n] for n in (1, 4, 8)), return_exceptions=True)
        await asyncio.sleep(0.5)
        fake.go.set()
        return await asyncio.gather(*(documents[n] for n in (0, 2, 3, 5, 6, 7)))
    (answers,), _ = _ask_together([ask])
    assert [a.status_code for a in answers] == [200, 200, 500, 200, 200, 200]
    assert fake.order == [0, 2, 3, 5, 6, 7]
    _wait_until(lambda: _conversions(api_client) == {"running": 0, "queued": 0}, msg="no document")
    assert api_client.post("/v1/convert", files=_numbered(9)).status_code == 200


def test_a_document_whose_files_cannot_be_deleted_does_not_hold_the_line(api_client, monkeypatch):
    """The client of the first document in line leaves, and the disk stands still: the next one gets the place."""
    fake, disk, remove = _InTurn(), threading.Event(), server_module._remove
    monkeypatch.setattr(server_module, "run_structured_pipeline", fake)

    async def ask(client):
        documents = await _arrive(client, fake, [_C, _S, _C])
        monkeypatch.setattr(server_module, "_remove", lambda *a: disk.wait(20) and remove(*a))
        documents[1].cancel()
        await asyncio.sleep(0.5)
        fake.go.set()
        for _ in range(100):
            if fake.order == [0, 2]:
                break
            await asyncio.sleep(0.05)
        order = list(fake.order)
        disk.set()
        await asyncio.gather(*documents, return_exceptions=True)
        return order
    (order,), _ = _ask_together([ask])
    assert order == [0, 2]


# ── a small file does not wait behind long documents ───────────────────────


def _big(number):
    name, data, kind = _numbered(number)["file"]
    return {"file": (name, data + b"\0" * 2_000_000, kind)}


async def _until(what, seconds=15):
    for _ in range(int(seconds / 0.02)):
        if what():
            return True
        await asyncio.sleep(0.02)
    return False


@pytest.mark.parametrize("route", [_C, _S])
def test_a_small_file_has_a_place_of_its_own(api_client, monkeypatch, route):
    monkeypatch.setattr(server_module, "_pipeline_gate", threading.Semaphore(1))
    monkeypatch.setattr(server_module, "SMALL_FILE_MB", 1.0)
    fake = _InTurn()
    monkeypatch.setattr(server_module, "run_structured_pipeline", fake)

    async def ask(client):
        long_ones = []
        for number in range(3):             # one works, two wait
            long_ones.append(asyncio.ensure_future(client.post(_C, files=_big(number))))
            await _until(lambda: fake.order)
            await asyncio.sleep(0.15)
        small = [asyncio.ensure_future(client.post(route, files=_numbered(n))) for n in (10, 11)]
        done = await _until(lambda: all(s.done() for s in small))
        before = list(fake.order)
        fake.go.set()
        return done, before, await asyncio.gather(*long_ones, *small)
    ((done, before, answers),), _ = _ask_together([ask])
    assert done and before[0] == 0 and sorted(before[1:]) == [10, 11]
    assert fake.order[3:] == [1, 2]                         # the long ones keep their order
    assert [a.status_code for a in answers] == [200] * 5
    # Both places are free again.
    assert server_module._pipeline_gate.acquire(blocking=False) and server_module._small_gate.acquire(blocking=False)
    server_module._small_gate.release()


def test_only_one_small_file_more_and_a_failure_gives_its_place_back(api_client, monkeypatch):
    monkeypatch.setattr(server_module, "_pipeline_gate", threading.Semaphore(1))
    monkeypatch.setattr(server_module, "SMALL_FILE_MB", 1.0)
    now, most, lock, go, order = [0], [0], threading.Lock(), threading.Event(), []

    def fake(tmp_path, output_dir, config, progress=None, **kwargs):
        with Image.open(tmp_path) as picture:
            number = picture.width - 400
        with lock:
            now[0] += 1
            most[0] = max(most[0], now[0])
        order.append(number)
        try:
            if number == 0:
                assert go.wait(60)
            time.sleep(0.05)
            if number % 2:
                raise ValueError("this document fails")
        finally:
            with lock:
                now[0] -= 1
        return PipelineResult("# ok", {}, {"total_pages": 1})
    monkeypatch.setattr(server_module, "run_structured_pipeline", fake)

    async def ask(client):
        first = asyncio.ensure_future(client.post(_C, files=_big(0)))
        await _until(lambda: order)
        small = [asyncio.ensure_future(client.post((_C, _S)[n // 3 % 2], files=_numbered(n))) for n in range(1, 9)]
        done = await _until(lambda: all(s.done() for s in small), 30)
        go.set()
        await asyncio.gather(first, *small)
        return done
    (done,), _ = _ask_together([ask])
    assert done and most[0] == 2 and len(order) == 9


def test_the_place_for_small_files_can_be_switched_off(api_client, monkeypatch):
    monkeypatch.setattr(server_module, "_pipeline_gate", threading.Semaphore(1))
    fake = _InTurn()
    monkeypatch.setattr(server_module, "run_structured_pipeline", fake)

    async def ask(client):
        long_one = asyncio.ensure_future(client.post(_C, files=_big(0)))
        await _until(lambda: fake.order)
        small = asyncio.ensure_future(client.post(_C, files=_numbered(10)))
        early = await _until(small.done, 1)
        health = (await client.get("/health")).json()["concurrency"]["pipeline"]
        fake.go.set()
        await asyncio.gather(long_one, small)
        return early, health
    ((early, health),), _ = _ask_together([ask])
    assert not early and fake.order == [0, 10] and health["small_file_places"] == 0


# ── the calls to the model have their turn too ────────────────────────────


def test_a_waiting_call_is_not_overtaken_by_calls_that_come_later(tmp_path, monkeypatch):
    """The threads of a long document gave a slot back and took it again at once. Seen: 255 calls
    of long documents went before one call of a small file."""
    from app import concurrency
    monkeypatch.setenv("SHREW_CONCURRENCY_DIR", str(tmp_path / "leases"))
    turns, stop = [], threading.Event()

    def long_document():
        while not stop.is_set():
            with concurrency.acquire_vlm_slot(2, stopped=stop.is_set) or contextlib.nullcontext():
                time.sleep(0.02)
            turns.append(1)
    threads = [threading.Thread(target=long_document) for _ in range(6)]
    for thread in threads:
        thread.start()
    before = []
    try:
        for _ in range(10):
            time.sleep(0.05)
            n, start = len(turns), time.time()
            slot = concurrency.acquire_vlm_slot(2, stopped=lambda: time.time() - start > 10)
            before.append(len(turns) - n)
            assert slot is not None
            slot.release()
    finally:
        stop.set()
        for thread in threads:
            thread.join(10)
    assert max(before) <= 12, before        # 6 others wait at most, some calls are on their way
    assert concurrency.vlm_in_flight() == 0


def test_a_call_that_is_stopped_does_not_hold_the_line(tmp_path, monkeypatch):
    from app import concurrency
    monkeypatch.setenv("SHREW_CONCURRENCY_DIR", str(tmp_path / "leases"))
    held, stopped = concurrency.acquire_vlm_slot(1), threading.Event()
    with ThreadPoolExecutor(3) as pool:
        first = pool.submit(concurrency.acquire_vlm_slot, 1, stopped=stopped.is_set)
        time.sleep(0.1)
        second = pool.submit(concurrency.acquire_vlm_slot, 1)
        time.sleep(0.1)
        stopped.set()
        assert first.result(timeout=5) is None and not second.done()
        assert concurrency.acquire_vlm_slot(1, block=False) is None
        held.release()
        second.result(timeout=5).release()
    assert concurrency.vlm_in_flight() == 0


@pytest.mark.parametrize("route", [_C, _S])
def test_a_small_file_does_not_wait_until_a_long_document_is_drawn(api_client, monkeypatch, route):
    from app import rasterizer
    monkeypatch.setattr(server_module, "_pipeline_gate", threading.Semaphore(3))
    monkeypatch.setattr(server_module, "SMALL_FILE_MB", 1.0)
    order, go, now, most, lock = [], threading.Event(), [0], [0], threading.Lock()

    def fake(tmp_path, output_dir, config, progress=None, **kwargs):
        with Image.open(tmp_path) as picture:
            number = picture.width - 400
        with rasterizer.RASTERIZE_LOCK, rasterizer.RASTERIZE_LOCK:      # prepare_pages takes it once more
            with lock:
                now[0] += 1
                most[0] = max(most[0], now[0])
            order.append(number)
            assert number >= 10 or go.wait(60)
            time.sleep(0.05)
            with lock:
                now[0] -= 1
        return PipelineResult("# ok", {}, {"total_pages": 1})
    monkeypatch.setattr(server_module, "run_structured_pipeline", fake)

    async def ask(client):
        long_ones = [asyncio.ensure_future(client.post(_C, files=_big(n))) for n in range(2)]
        await _until(lambda: order)
        small = [asyncio.ensure_future(client.post(route, files=_numbered(n))) for n in (10, 11, 12)]
        done = await _until(lambda: all(s.done() for s in small))
        go.set()
        return done, await asyncio.gather(*long_ones, *small)
    ((done, answers),), _ = _ask_together([ask])
    assert done and [a.status_code for a in answers] == [200] * 5
    assert most[0] == 2         # one long document and one small file, never more
