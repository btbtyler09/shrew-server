"""Some pages got no answer from the model server: the good ones stay for the next try, and the events count the others."""

import json
import os
import time

import requests
import pytest

import app.structured_pipeline as sp
from app import page_store
from tests.test_missing_text import BODY, _pdf, _reply, production_contract  # noqa: F401
from tests.test_page_store import (  # noqa: F401
    Model, _wait_until_empty, answer, server, store,
)

ROUTES = ["/v1/convert", "/v1/convert/stream"]


class Pages(Model):
    """Loses the connection at one call."""

    def __init__(self, fail_at=None, label="First"):
        super().__init__()
        self.fail_at, self.label = fail_at, label

    def chat_completion(self, messages, extra_params=None, **kwargs):
        with self.lock:
            self.pages += 1
            call = self.pages
        if call == self.fail_at:
            raise ConnectionError("made-up connection loss")
        return answer(_reply([f"{self.label} {call}."]))


@pytest.fixture(autouse=True)
def _forget_is_synchronous(monkeypatch):
    # Let the stream's delivery cleanup finish before TestClient returns.
    from app import server as srv
    submit = srv._file_pool.submit

    def submit_now(fn, *args, **kwargs):
        if fn is page_store.forget:
            fn(*args, **kwargs)
            return None
        return submit(fn, *args, **kwargs)

    monkeypatch.setattr(srv._file_pool, "submit", submit_now)


def _upload(tmp_path):
    return _pdf(tmp_path / "made-up.pdf", [[] for _ in range(4)], footer=False).read_bytes()


def _use_model(monkeypatch, model):
    monkeypatch.setattr("app.structured_pipeline.VLMClient", lambda *a, **k: model)


def _post(client, route, upload):
    reply = client.post(route, files={"file": ("made-up.pdf", upload)})
    assert reply.status_code == 200, reply.text
    return reply


def _events(reply):
    return [json.loads(line[5:]) for line in reply.text.splitlines() if line.startswith("data:")]


def _result(reply, route):
    if route == "/v1/convert":
        return reply.json()
    return [e["result"] for e in _events(reply) if "result" in e][-1]


def _stored(store):
    return [json.loads(f.read_text()) for f in store.glob("*.json")]


@pytest.mark.parametrize("route", ROUTES)
def test_transport_loss_keeps_good_pages_until_the_retry(tmp_path, store, server, monkeypatch, route):
    client, _ = server
    upload = _upload(tmp_path)
    first_model = Pages(fail_at=2)
    _use_model(monkeypatch, first_model)
    first = _result(_post(client, route, upload), route)
    assert first["processing_log"]["failed_pages"] == 1

    kept = _stored(store)
    assert len(kept) == 3
    assert all(page["ok"] for page in kept)
    assert {page["data"]["semantic_chunks"][0]["content"] for page in kept} == {
        "First 1.", "First 3.", "First 4."
    }

    retry = Pages(label="Recovered")
    _use_model(monkeypatch, retry)
    second = _result(_post(client, route, upload), route)
    assert retry.pages == 1
    assert "Recovered 1." in second["markdown"]
    assert len(second["semantic_chunks"]) == 4
    assert second["processing_log"]["failed_pages"] == 0
    assert _wait_until_empty(store)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("kind", ["complete", "other", "disabled"])
def test_nothing_stays_for_complete_other_or_disabled(tmp_path, store, server, monkeypatch, route, kind):
    client, _ = server
    if kind == "disabled":
        monkeypatch.setenv("SHREW_KEEP_PAGES_HOURS", "0")
    if kind == "other":
        real_extract = sp.extract_page

        def empty_page(image, client, *, page_no=None, **kwargs):
            if page_no == 2:
                return {"ok": False, "data": None, "status": "empty_completion",
                        "error": "made-up empty answer", "attempts": 1, "raw_len": 0}
            return real_extract(image, client, page_no=page_no, **kwargs)

        monkeypatch.setattr(sp, "extract_page", empty_page)
    model = Pages(fail_at=2 if kind == "disabled" else None, label=kind)
    _use_model(monkeypatch, model)
    result = _result(_post(client, route, _upload(tmp_path)), route)
    assert result["processing_log"]["failed_pages"] == (0 if kind == "complete" else 1)
    assert not list(store.glob("*.json"))


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("limit", ["old", "mb"])
def test_kept_pages_obey_the_store_limits(tmp_path, store, server, monkeypatch, route, limit):
    client, _ = server
    if limit == "old":
        monkeypatch.setenv("SHREW_KEEP_PAGES_HOURS", "1")
    else:
        monkeypatch.setenv("SHREW_KEEP_PAGES_MB", "0")
    upload = _upload(tmp_path)
    _use_model(monkeypatch, Pages(fail_at=2))
    first = _result(_post(client, route, upload), route)
    assert first["processing_log"]["failed_pages"] == 1
    if limit == "mb":
        assert not list(store.glob("*.json"))
        return

    assert len(_stored(store)) == 3
    for f in store.glob("*.json"):
        os.utime(f, (time.time() - 7200, time.time() - 7200))
    retry = Pages(label="Recovered")
    _use_model(monkeypatch, retry)
    second = _result(_post(client, route, upload), route)
    assert retry.pages == 4
    assert second["processing_log"]["failed_pages"] == 0
    assert _wait_until_empty(store)


def test_a_page_that_is_lost_again_keeps_the_others(tmp_path, store, server, monkeypatch):
    client, _ = server
    upload = _upload(tmp_path)
    for calls, model in ((4, Pages(fail_at=2)), (1, Pages(fail_at=1)), (1, Pages())):
        assert len(list(store.glob("*.json"))) == (0 if calls == 4 else 3)
        _use_model(monkeypatch, model)
        log = _result(_post(client, "/v1/convert", upload), "/v1/convert")["processing_log"]
        assert model.pages == calls and log["failed_pages"] == (model.fail_at is not None)
    assert _wait_until_empty(store)


def test_no_block_of_a_text_file_is_lost(tmp_path, store, server, monkeypatch):
    """A block without an answer has the text of the file at once. So nothing stays in memory."""
    client, _ = server
    text = "\n\n".join(f"Paragraph {n}: " + "the made-up valve is closed and tested. " * 12 for n in range(60))
    _use_model(monkeypatch, Pages(fail_at=2))
    reply = client.post("/v1/convert/stream", files={"file": ("a.txt", text.encode())})
    events = [e for e in _events(reply) if "pages_done" in e]
    assert events[-1]["pages_done"] == events[-1]["total_pages"] > 2 and events[-1]["pages_failed"] == 0
    assert all(f"Paragraph {n}: " in _result(reply, "/v1/convert/stream")["markdown"] for n in range(60))
    assert not list(store.glob("*.json"))


def test_a_lost_page_with_the_text_of_the_file_is_not_lost(tmp_path, store, server, monkeypatch):
    """Its text is in the answer, and it is named there. So nothing stays in memory."""
    client, _ = server
    _use_model(monkeypatch, Pages(fail_at=2))
    upload = _pdf(tmp_path / "a.pdf", [[f"Sheet {n} of the plant."] + BODY for n in range(1, 4)]).read_bytes()
    log = _result(_post(client, "/v1/convert", upload), "/v1/convert")["processing_log"]
    assert log["failed_pages"] == 0 and 2 in log["fallback_page_numbers"]
    assert not list(store.glob("*.json"))


@pytest.mark.parametrize("error", [ConnectionError, requests.ReadTimeout])
def test_the_lost_page_is_never_stored(store, error):
    names = []

    def ask():
        raise error("made-up transport loss")

    result = sp._kept_or_asked(1, "made-up-page", ask, Model(), None, names)
    assert result["status"] == "transport_error"
    assert names == [] and not list(store.glob("*"))


def test_stream_reports_pages_failed(tmp_path, store, server, monkeypatch):
    client, _ = server
    _use_model(monkeypatch, Pages(fail_at=2))
    reply = _post(client, "/v1/convert/stream", _upload(tmp_path))
    events = [e for e in _events(reply) if "pages_done" in e]
    result = _result(reply, "/v1/convert/stream")
    assert result["processing_log"]["failed_pages"] == 1
    assert [(e["pages_done"], e["total_pages"]) for e in events] == [(n, 4) for n in range(5)]
    assert all("pages_failed" in e for e in events)
    assert events[0]["pages_failed"] == 0
    assert events[-1]["pages_failed"] == 1
