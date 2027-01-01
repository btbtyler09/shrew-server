"""A short break of the model server costs no page: before the document ends, the lost pages are asked for once more."""
import json
import socket
import threading
import time

import pytest
import requests
from urllib3.exceptions import MaxRetryError, NewConnectionError

from app import second_look, structured_pipeline as sp
from app.pipeline import CancelledException
from app.progress import ProgressReporter
from tests.test_empty_answers import _pdf, _reply, production_contract  # noqa: F401
from tests.test_lost_pages import (  # noqa: F401
    ROUTES, Model, _events, _post, _result, _upload, _use_model, answer, convert, server,
)


def refused():
    return requests.ConnectionError(MaxRetryError(None, "/", NewConnectionError(None, "refused")))


def broken():
    return requests.ConnectionError("Connection aborted.")


class Away:
    """A model server that is away from call ``away`` on. ``back``: the question for its state that finds it there again."""
    model, base_url = "shrew-test", None

    def __init__(self, away=3, back=2, error=refused):
        self.away, self.back, self.error, self.calls, self.questions, self.lock = away, back, error, 0, 0, threading.Lock()

    def probe(self, timeout=5, do_inference=None):
        assert do_inference is False and timeout <= 5
        self.questions += 1
        return ("ok", None) if self.back is not None and self.questions >= self.back else ("soft", "away")

    def chat_completion(self, messages, extra_params=None, **kwargs):
        if "image_url" not in str(messages):
            raise refused()
        with self.lock:
            self.calls += 1
            if self.calls >= self.away and (self.back is None or self.questions < self.back):
                raise self.error()
            return answer(_reply([f"Answer {self.calls}."]))


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(second_look, "LOOK_S", 0.05)
    monkeypatch.setattr(second_look, "WAIT_S", 1.0)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("error", [refused, broken])
def test_the_model_comes_back(tmp_path, server, monkeypatch, route, error):
    # The second probe says when the model is back, not the clock.
    monkeypatch.setattr(second_look, "WAIT_S", 60.0)
    monkeypatch.setattr(second_look, "LOOK_S", 0)
    client, _ = server
    model = Away(error=error)
    _use_model(monkeypatch, model)
    reply = _post(client, route, _upload(tmp_path))
    result = _result(reply, route)
    assert result["processing_log"]["failed_pages"] == 0 and model.calls == 6
    assert "unavailable" not in result["markdown"] and len(result["semantic_chunks"]) == 4
    assert "unreached" not in json.dumps(result)
    if route.endswith("stream"):
        events = [e for e in _events(reply) if "pages_done" in e]
        done, failed = [e["pages_done"] for e in events], [e["pages_failed"] for e in events]
        assert done == sorted(done) and max(failed) == 2 and failed[-1] == 0 and events[-1]["percent"] == 85


@pytest.mark.parametrize("route", ROUTES)
def test_the_model_stays_away(tmp_path, server, monkeypatch, route):
    client, _ = server
    model = Away(back=None)
    _use_model(monkeypatch, model)
    start = time.monotonic()
    result = _result(_post(client, route, _upload(tmp_path)), route)
    assert 1 <= time.monotonic() - start < 8 and model.calls == 4        # nobody asks a server that is away
    assert result["processing_log"]["failed_page_numbers"] == [3, 4]


def test_a_document_that_is_cancelled_does_not_wait(tmp_path, monkeypatch):
    monkeypatch.setattr(second_look, "WAIT_S", 60.0)
    monkeypatch.setattr(second_look, "LOOK_S", 30.0)
    progress = ProgressReporter()
    model = Away(away=2, back=None)
    probe = model.probe
    model.probe = lambda **k: (threading.Timer(0.2, progress.cancel).start(), probe(**k))[1]
    start = time.monotonic()
    with pytest.raises(CancelledException):
        convert(_pdf(tmp_path / "a.pdf", [[] for _ in range(3)], footer=False), tmp_path, model, progress)
    assert time.monotonic() - start < 10 and model.questions == 1


# ---- the order of the second look, without a document

class Pages:
    """``breaks``: the pages that break the model server each time. All pages that are read then are lost with it."""

    def __init__(self, breaks=(), refuse=()):
        self.breaks, self.refuse, self.asked, self.saved = set(breaks), list(refuse), [], []
        self.reading, self.lock = set(), threading.Lock()

    def ask(self, page):
        with self.lock:
            self.asked.append(page)
            if page in self.refuse:
                self.refuse.remove(page)
                return self.lost(page, True)
            self.reading.add(page)
        time.sleep(0.1)
        with self.lock:
            down = bool(self.breaks & self.reading)
        time.sleep(0.05)
        with self.lock:
            self.reading.discard(page)
        return self.lost(page) if down else {"page": page, "ok": True, "status": "json_parsed"}

    @staticmethod
    def lost(page, unreached=False, error="ConnectionError"):
        return {"page": page, "ok": False, "status": "transport_error", "error": error, "unreached": unreached}

    def look(self, lost, there=lambda: True, wait=time.sleep, stopped=lambda: False):
        second_look.look(lost, self.ask, there, 4, self.saved.append, lambda left: None, wait, stopped)
        return sorted(pr["page"] for pr in self.saved if pr["ok"])


def test_a_page_that_breaks_the_server_breaks_it_once_more_and_costs_no_other_page(monkeypatch):
    """1 to 4 were read when the connection broke, so each can be the cause: one at a time, after the others."""
    monkeypatch.setattr(second_look, "WAIT_S", 60.0)
    p = Pages(breaks=[3])
    saved = p.look([p.lost(n) for n in range(1, 5)] + [p.lost(n, True) for n in range(5, 9)])
    assert saved == [n for n in range(1, 9) if n != 3]
    assert p.asked.count(3) == 1 and set(p.asked[:4]) == {5, 6, 7, 8}


def test_a_server_that_says_it_is_there_and_refuses_ends_the_look():
    p = Pages(refuse=[1] * 500)
    assert p.look([p.lost(1, True)]) == [] and len(p.asked) <= 3


def test_only_a_lost_connection_counts():
    lost = [Pages.lost(1, error=e) for e in ("ConnectionError", "ChunkedEncodingError", "HTTPError 502")]
    other = [Pages.lost(1, error=e) for e in ("ReadTimeout", "ConnectTimeout", "HTTPError 400")] + [{"page": 1, "status": "failed", "error": None}]
    assert all(map(second_look.is_lost, lost)) and not any(map(second_look.is_lost, other))


def test_a_refused_connection_is_known(monkeypatch):
    """With the real client: nobody listens, or somebody closes the connection in the middle."""
    from app.vlm_client import VLMClient
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]

        def close():
            c, _ = listener.accept()
            c.recv(100)
            c.close()
        threading.Thread(target=close, daemon=True).start()
        client = VLMClient(f"http://127.0.0.1:{port}", "m")

        def ask():
            return client.chat_completion([{"role": "user", "content": "x"}], timeout=5)
        cut = sp._asked(1, ask, client, None)
    closed = sp._asked(1, ask, client, None)
    assert (cut["status"], cut.get("unreached")) == ("transport_error", False)
    assert (closed["status"], closed.get("unreached")) == ("transport_error", True)


# ---- a gateway in front of the model: its list of models says "there", and the pages get an HTTP error

def said(status, **headers):
    reply = requests.Response()
    reply.status_code = status
    reply.headers.update({k.replace("_", "-"): v for k, v in headers.items()})
    return requests.HTTPError(f"{status} Server Error", response=reply)


class Gateway(Away):
    """``until``: the pages get ``error`` for so many seconds after the first one."""

    def __init__(self, until, error=lambda: said(503)):
        super().__init__(away=3, back=1, error=error)
        self.until, self.first = until, None

    def chat_completion(self, messages, extra_params=None, **kwargs):
        if "image_url" not in str(messages):
            raise refused()
        with self.lock:
            self.calls += 1
            now = time.monotonic()
            if self.calls >= self.away and now - (self.first or now) < self.until:
                self.first = self.first or now
                raise self.error()
            return answer(_reply([f"Answer {self.calls}."]))


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("status", [503, 504])
def test_a_gateway_that_finds_the_model_again(tmp_path, server, monkeypatch, route, status):
    client, _ = server
    monkeypatch.setattr(second_look, "PAUSE_S", 0.2)
    monkeypatch.setattr(second_look, "WAIT_S", 60.0)            # a busy machine can need more than a second
    model = Gateway(0.8, lambda: said(status))
    _use_model(monkeypatch, model)
    result = _result(_post(client, route, _upload(tmp_path)), route)
    assert result["processing_log"]["failed_pages"] == 0 and len(result["semantic_chunks"]) == 4
    assert "retry_after" not in json.dumps(result) and "lost_at" not in json.dumps(result)


@pytest.mark.parametrize("status, seconds, again", [(504, 1.2, False), (504, 0, True), (503, 1.2, True)])
def test_a_504_after_a_long_time_is_a_page_that_took_too_long(status, seconds, again):
    def ask():
        time.sleep(seconds)
        raise said(status)
    assert second_look.is_lost(sp._asked(1, ask, Model(), None)) is again
