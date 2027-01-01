"""Some pages got no answer from the model server: the others are in the answer, and the events count them."""

import json
import threading
import time

import pytest

from app.models import PipelineConfig
from app.structured_pipeline import run_structured_pipeline
from tests.test_empty_answers import BODY, _pdf, _reply, production_contract  # noqa: F401

ROUTES = ["/v1/convert", "/v1/convert/stream"]


def answer(text, reason="stop"):
    return {"choices": [{"finish_reason": reason, "message": {"content": text}}]}


class Model:
    """Reads a page by its picture. ``stop`` ends the document after so many pages."""
    model, base_url = "shrew-test", None

    def __init__(self, stop=None, progress=None):
        self.stop, self.progress, self.pages, self.lock = stop, progress, 0, threading.Lock()

    def chat_completion(self, messages, extra_params=None, **kwargs):
        if "image_url" not in str(messages):
            raise ConnectionError("only pages are answered here")
        with self.lock:
            if self.stop is not None and self.pages >= self.stop:
                self.progress.cancel()
                raise ConnectionError("the client left")
            self.pages += 1
        return answer(_reply(BODY))


def convert(path, tmp_path, model, progress=None, **options):
    cfg = PipelineConfig(vlm_url="http://unused", vlm_model="shrew-test", vlm_concurrency=1, **options)
    return run_structured_pipeline(str(path), str(tmp_path / f"out{time.monotonic_ns()}"), cfg, client=model, progress=progress)


@pytest.fixture
def server(monkeypatch):
    from fastapi.testclient import TestClient
    from app import server as srv
    model = Model()
    monkeypatch.setattr(srv, "_is_ready", _ready)
    monkeypatch.setattr("app.structured_pipeline.VLMClient", lambda *a, **k: model)
    monkeypatch.setattr(srv, "_config", srv.ServerConfig(vlm_url="http://unused", vlm_model="shrew-test", vlm_concurrency=1))
    monkeypatch.setattr(srv, "_pipeline_gate", threading.Semaphore(3))
    return TestClient(srv.app), model


async def _ready(*args, **kwargs):
    return True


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


def test_no_block_of_a_text_file_is_lost(tmp_path, server, monkeypatch):
    """A block without an answer has the text of the file at once."""
    client, _ = server
    text = "\n\n".join(f"Paragraph {n}: " + "the made-up valve is closed and tested. " * 12 for n in range(60))
    _use_model(monkeypatch, Pages(fail_at=2))
    reply = client.post("/v1/convert/stream", files={"file": ("a.txt", text.encode())})
    events = [e for e in _events(reply) if "pages_done" in e]
    assert events[-1]["pages_done"] == events[-1]["total_pages"] > 2 and events[-1]["pages_failed"] == 0
    assert all(f"Paragraph {n}: " in _result(reply, "/v1/convert/stream")["markdown"] for n in range(60))


def test_stream_reports_pages_failed(tmp_path, server, monkeypatch):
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
