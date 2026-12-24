"""Cases after which a server could stop converting until somebody restarts it.

Each document holds one of a few places. A place that is not given back, or a
wait without an end, takes the server out of work, and /health still says ok.
"""
import asyncio
import errno
import os
import shutil
import threading
import time

import pytest

import app.server as server_module
from app import concurrency, telemetry
from app.models import PipelineResult
from app.vlm_client import VLMClient
from tests.test_health_concurrency import _ask_together, _conversions, _upload_png, api_client  # noqa: F401
from tests.test_load import _Model, _conversions as _counts, _page, _server, ram  # noqa: F401


def _done(*args, **kwargs):
    return PipelineResult("# ok", {}, {"total_pages": 1})


def _in_thread(work, wait):
    """The result of `work`, or None when it is not there after `wait` seconds."""
    out = []
    thread = threading.Thread(target=lambda: out.append(work()), daemon=True)
    thread.start()
    thread.join(wait)
    return out[0] if out else None


# ── the places at the model server ───────────────────────────────────────────

def test_a_call_that_waits_goes_on_when_the_lease_folder_was_deleted(tmp_path, monkeypatch):
    """The folder is in /tmp, and a clean-up of /tmp deletes old folders."""
    monkeypatch.setenv("SHREW_CONCURRENCY_DIR", str(tmp_path / "leases"))
    held = concurrency.acquire_vlm_slot(1)
    got = []
    waiting = threading.Thread(target=lambda: got.append(concurrency.acquire_vlm_slot(1)), daemon=True)
    waiting.start()
    time.sleep(0.2)
    shutil.rmtree(tmp_path / "leases")
    held.release()
    waiting.join(5)
    assert got and got[0] is not None
    got[0].release()


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EACCES, errno.EROFS, errno.EMFILE])
def test_a_lease_folder_that_cannot_be_used_does_not_stop_the_calls(tmp_path, monkeypatch, code):
    """The limit still holds, inside of this process."""
    monkeypatch.setenv("SHREW_CONCURRENCY_DIR", str(tmp_path / "leases"))
    real = os.open

    def fails(path, *args, **kwargs):
        if "slot-" in str(path):
            raise OSError(code, os.strerror(code))
        return real(path, *args, **kwargs)
    monkeypatch.setattr(concurrency.os, "open", fails)
    first = _in_thread(lambda: concurrency.acquire_vlm_slot(1), 5)
    assert first is not None
    assert _in_thread(lambda: concurrency.acquire_vlm_slot(1, block=False) or "none free", 5) == "none free"
    first.release()
    second = _in_thread(lambda: concurrency.acquire_vlm_slot(1), 5)
    assert second is not None
    second.release()


# ── the places for documents ─────────────────────────────────────────────────

@pytest.mark.parametrize("path", ["/v1/convert", "/v1/convert/stream"])
@pytest.mark.parametrize("fault", ["new_trace", "close", "mark_running"])
def test_an_error_beside_the_conversion_gives_the_place_back(api_client, monkeypatch, path, fault):  # noqa: F811
    def breaks(*args, **kwargs):
        raise RuntimeError("made-up fault")
    monkeypatch.setattr(server_module, "run_structured_pipeline", _done)
    with monkeypatch.context() as broken:
        broken.setattr(*{"new_trace": (telemetry, "new_trace"), "close": (telemetry.RunTrace, "close"),
                         "mark_running": (concurrency.Lease, "mark_running")}[fault], breaks)
        assert _in_thread(lambda: api_client.post(path, files=_upload_png()).status_code, 10)
    assert _conversions(api_client) == {"running": 0, "queued": 0}
    after = _in_thread(lambda: api_client.post(path, files=_upload_png()).text, 10)
    assert after and "# ok" in after


def test_a_stream_that_gets_no_thread_leaves_nothing(api_client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(server_module, "run_structured_pipeline", _done)
    real = threading.Thread.start

    def start(self):
        if getattr(self._target, "__name__", "") == "run_in_thread":
            raise RuntimeError("can't start new thread")
        real(self)
    with monkeypatch.context() as broken:
        broken.setattr(threading.Thread, "start", start)
        try:
            api_client.post("/v1/convert/stream", files=_upload_png())
        except RuntimeError:
            pass
    end = time.time() + 5
    while _conversions(api_client)["queued"] and time.time() < end:
        time.sleep(0.05)
    assert _conversions(api_client) == {"running": 0, "queued": 0}


# ── a model server that does not answer ──────────────────────────────────────

@pytest.mark.parametrize("path", ["/v1/convert", "/v1/convert/stream"])
def test_a_client_that_leaves_a_silent_model_gives_up_its_place(ram, path):  # noqa: F811
    """The call to the model has a limit of 20 minutes. A document that nobody
    waits for held its place for that long, and each new document waited."""
    import requests
    model, page = _Model(), _page()
    with _server(ram, model) as url:
        model.silent.set()
        for _ in range(3):      # all places
            try:
                with requests.post(url + path, files={"file": ("a.png", page, "image/png")},
                                   stream=True, timeout=(5, 2)) as r:
                    for _ in r.iter_content(1):
                        pass
            except requests.RequestException:
                pass
        end = time.time() + 15
        while _counts(url) != (0, 0) and time.time() < end:
            time.sleep(0.2)
        left = _counts(url)
        model.silent.clear()
    assert left == (0, 0)


def test_an_answer_that_never_ends_has_a_limit(tmp_path, monkeypatch):
    """One byte now and then: the limit of the connection counts only the gaps."""
    import http.server
    stop = threading.Event()

    class Drips(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            try:
                while not stop.wait(0.2):
                    self.wfile.write(b" ")
                    self.wfile.flush()
            except OSError:
                pass
    monkeypatch.setenv("SHREW_CONCURRENCY_DIR", str(tmp_path / "leases"))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Drips)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call():
        try:
            VLMClient(base_url=f"http://127.0.0.1:{server.server_port}", model="m").chat_completion(
                [{"role": "user", "content": "x"}], timeout=1)
        except Exception as e:  # noqa: BLE001
            return type(e).__name__
    try:
        assert _in_thread(call, 6)
    finally:
        stop.set()
        server.shutdown()
