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
from tests.test_lost_pages import ROUTES, _events, _post, _result, _upload, _use_model
from tests.test_empty_answers import _pdf, _reply, production_contract  # noqa: F401
from tests.test_page_store import Model, _wait_until_empty, answer, convert, server, store  # noqa: F401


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
def test_the_model_comes_back(tmp_path, store, server, monkeypatch, route, error):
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
    assert "unreached" not in json.dumps(result) and _wait_until_empty(store)
    if route.endswith("stream"):
        events = [e for e in _events(reply) if "pages_done" in e]
        done, failed = [e["pages_done"] for e in events], [e["pages_failed"] for e in events]
        assert done == sorted(done) and max(failed) == 2 and failed[-1] == 0 and events[-1]["percent"] == 85


@pytest.mark.parametrize("route", ROUTES)
def test_the_model_stays_away(tmp_path, store, server, monkeypatch, route):
    client, _ = server
    model = Away(back=None)
    _use_model(monkeypatch, model)
    start = time.monotonic()
    result = _result(_post(client, route, _upload(tmp_path)), route)
    assert 1 <= time.monotonic() - start < 8 and model.calls == 4        # nobody asks a server that is away
    assert result["processing_log"]["failed_page_numbers"] == [3, 4] and len(list(store.glob("*.json"))) == 2


@pytest.mark.parametrize("error, again", [
    (lambda: requests.ReadTimeout("slow"), 0), (lambda: requests.ConnectTimeout("slow"), 0), (broken, 1)])
def test_a_page_that_took_too_long_is_not_asked_again(tmp_path, monkeypatch, error, again):
    model = Away(away=4, back=1, error=error)
    monkeypatch.setattr(Away, "chat_completion", _loses({4}, error))
    convert(_pdf(tmp_path / "a.pdf", [[] for _ in range(4)], footer=False), tmp_path, model)
    assert model.calls == 4 + again


def _loses(calls, error):
    def chat_completion(self, messages, extra_params=None, **kwargs):
        if "image_url" not in str(messages):
            raise refused()
        with self.lock:
            self.calls += 1
            if self.calls in calls:
                raise error()
        return answer(_reply(["Good."]))
    return chat_completion


def test_no_lost_page_no_question(tmp_path):
    model = Away(away=99)
    convert(_pdf(tmp_path / "a.pdf", [[] for _ in range(3)], footer=False), tmp_path, model)
    assert model.questions == 0 and model.calls == 3


def test_after_25_lost_pages_the_document_ends_as_before(tmp_path, monkeypatch):
    monkeypatch.setenv("SHREW_BACKEND_DOWN_STREAK", "3")
    model = Away(away=2)
    with pytest.raises(sp.ModelBackendDownError, match="3 transport errors"):
        convert(_pdf(tmp_path / "a.pdf", [[] for _ in range(6)], footer=False), tmp_path, model)
    assert model.questions == 0


@pytest.mark.parametrize("away", [2, 1])
def test_a_document_that_is_cancelled_does_not_wait(tmp_path, monkeypatch, away):
    monkeypatch.setattr(second_look, "WAIT_S", 60.0)
    monkeypatch.setattr(second_look, "LOOK_S", 30.0)
    progress = ProgressReporter()
    model = Away(away=away, back=None)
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
        self.together = 0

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
            self.together = max(self.together, len(self.reading))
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


def test_the_first_page_is_read_alone_then_the_others_at_once():
    p = Pages()
    assert p.look([p.lost(n, True) for n in range(1, 6)]) == [1, 2, 3, 4, 5]
    assert p.asked[0] == 1 and p.together == 4


@pytest.mark.parametrize("breaker", [1, 3, 4])
def test_a_page_that_breaks_the_server_breaks_it_once_more_and_costs_no_other_page(monkeypatch, breaker):
    """1 to 4 were read when the connection broke, so each can be the cause: one at a time, after the others."""
    monkeypatch.setattr(second_look, "WAIT_S", 60.0)
    p = Pages(breaks=[breaker])
    saved = p.look([p.lost(n) for n in range(1, 5)] + [p.lost(n, True) for n in range(5, 9)])
    assert saved == [n for n in range(1, 9) if n != breaker]
    assert p.asked.count(breaker) == 1 and set(p.asked[:4]) == {5, 6, 7, 8}


def test_a_page_that_breaks_it_for_the_first_time_in_the_second_look(monkeypatch):
    monkeypatch.setattr(second_look, "WAIT_S", 60.0)
    p = Pages(breaks=[3])
    assert p.look([p.lost(n, True) for n in range(1, 7)]) == [1, 2, 4, 5, 6]
    assert p.asked.count(3) == 2 and max(p.asked.count(n) for n in range(1, 7)) == 2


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
        cut = sp._kept_or_asked(1, None, ask, client, None, None)
    closed = sp._kept_or_asked(1, None, ask, client, None, None)
    assert (cut["status"], cut.get("unreached")) == ("transport_error", False)
    assert (closed["status"], closed.get("unreached")) == ("transport_error", True)


# ---- a gateway in front of the model: its list of models says "there", and the pages get an HTTP error

def said(status, **headers):
    reply = requests.Response()
    reply.status_code = status
    reply.headers.update({k.replace("_", "-"): v for k, v in headers.items()})
    return requests.HTTPError(f"{status} Server Error", response=reply)


class FakeClock:
    """Time passes only in a pause, and a moment at each look at the clock: so a look without a pause ends too."""
    now = 10.0

    def monotonic(self):
        self.now += 0.01
        return self.now


class Gateway(Away):
    """``until``: the pages get ``error`` for so many seconds after the first one."""

    def __init__(self, until, error=lambda: said(503)):
        super().__init__(away=3, back=1, error=error)
        self.until, self.first, self.lost = until, None, []
        self.clock = time

    def chat_completion(self, messages, extra_params=None, **kwargs):
        if "image_url" not in str(messages):
            raise refused()
        with self.lock:
            self.calls += 1
            now = self.clock.monotonic()
            if self.calls >= self.away and now - (self.first or now) < self.until:
                self.first = self.first or now
                self.lost.append(now)
                raise self.error()
            return answer(_reply([f"Answer {self.calls}."]))


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("status", [503, 504])
def test_a_gateway_that_finds_the_model_again(tmp_path, store, server, monkeypatch, route, status):
    client, _ = server
    monkeypatch.setattr(second_look, "PAUSE_S", 0.2)
    monkeypatch.setattr(second_look, "WAIT_S", 60.0)            # a busy machine can need more than a second
    model = Gateway(0.8, lambda: said(status))
    _use_model(monkeypatch, model)
    result = _result(_post(client, route, _upload(tmp_path)), route)
    assert result["processing_log"]["failed_pages"] == 0 and len(result["semantic_chunks"]) == 4
    assert "retry_after" not in json.dumps(result) and "lost_at" not in json.dumps(result)
    assert _wait_until_empty(store)


@pytest.mark.parametrize("pages, reason", [(4, None), (2, "model_backend_unavailable")])
def test_a_gateway_that_never_finds_the_model(tmp_path, monkeypatch, pages, reason):
    monkeypatch.setattr(second_look, "PAUSE_S", 0.25)
    clock = FakeClock()
    model = Gateway(999)
    model.clock = clock
    model.away = 3 if reason is None else 1
    path = _pdf(tmp_path / "a.pdf", [[] for _ in range(pages)], footer=False)
    progress = ProgressReporter()

    def wait(seconds):
        clock.now += seconds

    monkeypatch.setattr(second_look, "time", clock)
    monkeypatch.setattr(progress.cancelled, "wait", wait)
    if reason:
        with pytest.raises(sp.ModelBackendDownError):
            convert(path, tmp_path, model, progress)
    else:
        assert convert(path, tmp_path, model, progress).processing_log["failed_page_numbers"] == [3, 4]
    asked = model.lost[2:]                                      # the first two were lost while the document was read
    assert 3 <= len(asked) <= 5 and all(b - a >= 0.24 for a, b in zip(asked, asked[1:-1]))     # the time ends in the last pause


@pytest.mark.parametrize("retry_after, asked", [("0.4", 3), ("77", 1), ("Wed, 21 Oct 2065 07:28:00 GMT", 5), ("0", 5), ("nan", 5)])
def test_retry_after_counts_but_not_past_the_limit(monkeypatch, retry_after, asked):
    monkeypatch.setattr(second_look, "PAUSE_S", 0.25)
    p = Pages()
    p.ask = lambda page: p.asked.append(page) or {**p.lost(page, True), "retry_after": second_look.retry_after(said(503, Retry_After=retry_after))}
    start = time.monotonic()
    assert p.look([p.lost(1, True), p.lost(2, True)]) == []
    assert 0.9 < time.monotonic() - start < 1.6 and asked <= len(p.asked) <= asked + 1


def test_one_page_with_a_502_does_not_hold_the_others(tmp_path, monkeypatch):
    monkeypatch.setattr(second_look, "PAUSE_S", 30.0)
    monkeypatch.setattr(second_look, "WAIT_S", 60.0)
    model = Gateway(0)
    monkeypatch.setattr(Gateway, "chat_completion", _loses({2, 5}, lambda: said(502)))
    start = time.monotonic()
    log = convert(_pdf(tmp_path / "a.pdf", [[] for _ in range(4)], footer=False), tmp_path, model).processing_log
    assert log["failed_page_numbers"] == [2] and model.calls == 5 and time.monotonic() - start < 10


def test_a_caller_that_hangs_up_in_a_pause(tmp_path, monkeypatch):
    monkeypatch.setattr(second_look, "PAUSE_S", 50.0)
    monkeypatch.setattr(second_look, "WAIT_S", 60.0)
    monkeypatch.setattr(second_look, "LOOK_S", 40.0)
    progress, model = ProgressReporter(), Gateway(999)
    real_wait = progress.cancelled.wait

    def cancel_in_pause(seconds):
        progress.cancel()
        return real_wait(seconds)

    monkeypatch.setattr(progress.cancelled, "wait", cancel_in_pause)
    with pytest.raises(CancelledException):
        convert(_pdf(tmp_path / "a.pdf", [[] for _ in range(4)], footer=False), tmp_path, model, progress)
    assert len(model.lost) == 3


def test_the_stream_shows_life_in_a_pause(monkeypatch):
    monkeypatch.setattr(second_look, "PAUSE_S", 0.9)
    p, signs = Pages(refuse=[1]), []
    second_look.look([p.lost(1, True)], p.ask, lambda: True, 4, p.saved.append, lambda left: signs.append(time.monotonic()), time.sleep, lambda: False)
    assert len(p.saved) == 1 and len(signs) > 10 and max(b - a for a, b in zip(signs, signs[1:])) < 0.4


@pytest.mark.parametrize("status, seconds, again", [(504, 1.2, False), (504, 0, True), (503, 1.2, True)])
def test_a_504_after_a_long_time_is_a_page_that_took_too_long(status, seconds, again):
    def ask():
        time.sleep(seconds)
        raise said(status)
    assert second_look.is_lost(sp._kept_or_asked(1, None, ask, Model(), None, None)) is again


def test_a_question_without_an_answer_costs_its_own_time(monkeypatch):
    monkeypatch.setattr(second_look, "PAUSE_S", 0.1)
    p = Pages()
    p.ask = lambda page: time.sleep(0.6) or p.asked.append(page) or p.lost(page, True)
    p.look([p.lost(1, True)])
    assert len(p.asked) == 2
