"""A model server that stops can send half a page with code 200. Half an answer is never taken for the whole one."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from app import second_look, structured_page
from app import structured_pipeline as sp
from app.vlm_client import VLMClient
from tests.test_lost_pages import ROUTES, _post, _result, _upload, _use_model
from tests.test_empty_answers import _reply, production_contract  # noqa: F401
from tests.test_page_store import server, store  # noqa: F401

ERROR = {"error": {"message": "EngineCore encountered an issue", "type": "InternalServerError", "code": 500}}
#         name: (what comes after the half text in a stream, the end of a whole answer)
ENDS = {"abort": ({"choices": [{"delta": {}, "finish_reason": "abort"}]}, "abort"), "error": (ERROR, ERROR), "nothing": (None, None)}


@pytest.fixture
def model_server():
    """A stand-in for vLLM. ``cut``: the numbers of the page questions that get half an answer, ``end``: how it ends."""
    class Stand(BaseHTTPRequestHandler):
        cut, end, asked, lock = (), "abort", 0, threading.Lock()

        def log_message(self, *args):
            pass

        def _say(self, body, kind="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._say(json.dumps({"data": [{"id": "shrew-test"}]}).encode())

        def do_POST(self):
            question = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text, cut = "A summary of the steps for the valve.", False
            if "image_url" in str(question["messages"]):
                with Stand.lock:
                    Stand.asked += 1
                    cut, text = Stand.asked in Stand.cut, _reply([f"Answer {Stand.asked}."])
            in_stream, whole = ENDS[Stand.end]
            text = text[:len(text) // 2] if cut else text
            if question.get("stream"):
                last = in_stream if cut else {"choices": [{"delta": {}, "finish_reason": "stop"}]}
                events = [{"choices": [{"delta": {"content": text}, "finish_reason": None}]}, *([last] if last else [])]
                self._say("".join(f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n" for e in [*events, "[DONE]"]).encode(),
                          "text/event-stream")
            elif cut and isinstance(whole, dict):
                self._say(json.dumps(whole).encode())
            else:
                self._say(json.dumps({"choices": [{"message": {"content": text}, "finish_reason": whole if cut else "stop"}]}).encode())

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Stand)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    Stand.url = f"http://127.0.0.1:{httpd.server_port}"
    yield Stand
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(second_look, "LOOK_S", 0.05)
    monkeypatch.setattr(second_look, "PAUSE_S", 0.1)
    monkeypatch.setattr(second_look, "WAIT_S", 3.0)


CASES = [("abort", True), ("abort", False), ("error", True), ("error", False), ("nothing", True)]


@pytest.mark.parametrize("end, stream", CASES)
def test_half_an_answer_is_an_error_of_the_connection(model_server, end, stream):
    model_server.cut, model_server.end = (1,), end
    client = VLMClient(model_server.url, "shrew-test")
    question = [{"role": "user", "content": [{"type": "image_url"}]}]
    with pytest.raises(requests.ConnectionError):
        (client.chat_completion_stream if stream else client.chat_completion)(question)


def test_the_old_pipeline_does_not_get_half_a_text(model_server):
    model_server.cut = (1,)
    with pytest.raises(requests.ConnectionError):
        VLMClient(model_server.url, "shrew-test").simple_completion("Read.", [{"type": "image_url"}])


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("end, stream", CASES)
def test_the_page_is_read_again(tmp_path, store, server, monkeypatch, model_server, route, end, stream):
    monkeypatch.setattr(structured_page, "STREAM_GUARD_ENABLED", stream)
    model_server.cut, model_server.end = (2, 3), end
    _use_model(monkeypatch, VLMClient(model_server.url, "shrew-test"))
    result = _result(_post(server[0], route, _upload(tmp_path)), route)
    assert result["processing_log"]["failed_pages"] == 0 and model_server.asked == 6
    assert len(result["semantic_chunks"]) == 4 and "schema_coerced\": true" not in json.dumps(result)


@pytest.mark.parametrize("end, first", [("abort", True), ("error", False), ("nothing", False)])
def test_only_a_server_that_stops_is_asked_for_all_pages_at_once(model_server, end, first):
    """After an error the page can be the cause: it goes alone, and last."""
    model_server.cut, model_server.end = (1,), end
    client = VLMClient(model_server.url, "shrew-test")
    page = sp._kept_or_asked(1, None, lambda: client.chat_completion_stream([{"role": "user", "content": [{"type": "image_url"}]}]), client, None, None)
    assert second_look.is_lost(page) and page["unreached"] is first


def test_a_question_that_the_model_refuses_in_a_stream_is_not_asked_again(model_server, monkeypatch):
    monkeypatch.setitem(ENDS, "refused", ({"error": {"message": "too long", "code": 400}}, None))
    model_server.cut, model_server.end = (1,), "refused"
    client = VLMClient(model_server.url, "shrew-test")
    page = sp._kept_or_asked(1, None, lambda: client.chat_completion_stream([{"role": "user", "content": [{"type": "image_url"}]}]), client, None, None)
    assert page["status"] == "transport_error" and not second_look.is_lost(page)
