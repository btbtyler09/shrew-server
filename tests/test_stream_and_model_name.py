"""The stream of the model server, byte by byte, and the name of the model."""
import http.server
import json
import threading

import pytest
import requests

from app import server as srv
from app.vlm_client import PinpointMismatchError, VLMClient


@pytest.fixture
def serve():
    """A small HTTP server. `serve(status, content type, chunks)` gives its address."""
    servers = []

    def start(status, kind, chunks, models=None):
        class Handler(http.server.BaseHTTPRequestHandler):
            def _send(self, code, kind, chunks):
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.end_headers()
                for chunk in chunks:
                    self.wfile.write(chunk)
                    self.wfile.flush()

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self._send(status, kind, chunks)

            def do_GET(self):
                self._send(200, "application/json", [json.dumps({"data": models or []}).encode()])

            def log_message(self, *a):
                pass
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_port}"
    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _event(text, finish=None):
    return b"data: " + json.dumps({"choices": [{"delta": {"content": text}, "finish_reason": finish}]},
                                  ensure_ascii=False).encode() + b"\n\n"


@pytest.mark.parametrize("kind", ["text/event-stream", "text/event-stream; charset=utf-8", "text/event-stream; charset=latin-1"])
@pytest.mark.parametrize("text", ["5 µm Å 20 °C", "Section 4\u2028Limits\u2029a\u0085b", "Насос 泵"])
@pytest.mark.parametrize("cut", [None, 1, 7])
def test_no_letter_of_the_stream_is_lost(serve, kind, text, cut):
    data = _event("a ") + _event(text) + _event(" z", "stop") + b"data: [DONE]\n\n"
    url = serve(200, kind, [data] if cut is None else [data[i:i + cut] for i in range(0, len(data), cut)])
    answer = VLMClient(base_url=url, model="m").chat_completion_stream([{"role": "user", "content": "x"}])
    assert answer["choices"][0]["message"]["content"] == f"a {text} z"
    assert answer["choices"][0]["finish_reason"] == "stop"


def test_the_reason_of_a_refused_stream_is_known(serve):
    url = serve(400, "application/json", [b'{"error": "Image features and image tokens do not match: 1, 2"}'])
    with pytest.raises(PinpointMismatchError):
        VLMClient(base_url=url, model="m").chat_completion_stream([{"role": "user", "content": "x"}])


def test_another_refused_stream_stays_an_http_error(serve, caplog):
    url = serve(422, "application/json", [b'{"error": "max_tokens is too large"}'])
    with pytest.raises(requests.HTTPError):
        VLMClient(base_url=url, model="m").chat_completion_stream([{"role": "user", "content": "x"}])
    assert "max_tokens is too large" in caplog.text


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(srv, "_served_max_model_len", None)

    def make(url, model):
        monkeypatch.setattr(srv, "_config", srv.ServerConfig(vlm_url=url, vlm_model=model))
        return TestClient(srv.app)
    return make


ROUTES = ["/v1/convert", "/v1/convert/stream"]
FILE = {"file": ("a.txt", b"text", "text/plain")}


@pytest.mark.parametrize("route", ROUTES)
def test_the_name_of_the_model_is_asked_again(serve, client, route, monkeypatch):
    """The model server was not there when this server started."""
    async def stop(file):
        raise srv.HTTPException(status_code=418, detail=srv._config.vlm_model)
    monkeypatch.setattr(srv, "_admit", stop)
    api = client(serve(200, "", [], models=[{"id": "found", "max_model_len": 32000}]), "")
    answer = api.post(route, files=FILE)
    assert (answer.status_code, answer.json()["detail"]) == (418, "found")
    assert srv._served_max_model_len == 32000


@pytest.mark.parametrize("route", ROUTES)
def test_no_model_name_and_no_answer_is_no_error_of_the_client(client, route):
    answer = client("http://127.0.0.1:9", "").post(route, files=FILE)
    assert answer.status_code == 503 and srv.MODEL_SERVER_DOWN in answer.text


@pytest.mark.parametrize("route", ROUTES)
def test_no_model_at_all(serve, client, route):
    answer = client(serve(200, "", [], models=[]), "").post(route, files=FILE)
    assert answer.status_code == 400 and "No model is set" in answer.text


@pytest.mark.parametrize("route", ROUTES)
def test_a_model_that_the_server_does_not_have_is_named(serve, client, route):
    answer = client(serve(200, "", [], models=[{"id": "good"}]), "good").post(route, files=FILE, data={"model": "goood"})
    assert answer.status_code == 503 and "does not have the model goood" in answer.text


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("mode", ["structred", "legacy"])
def test_an_unknown_pipeline_mode_is_refused(client, route, mode):
    answer = client("http://127.0.0.1:9", "m").post(route, files=FILE, data={"pipeline_mode": mode})
    assert answer.status_code == 400 and mode in answer.text and "structured, raw, vlm, conventional" in answer.text


@pytest.mark.parametrize("mode", ["Structured", " raw ", "", "vlm", "conventional"])
def test_the_known_modes(mode):
    assert srv._validate_mode(mode) == (mode.strip().lower() or "structured")
