"""The stream of the model server, byte by byte."""
import http.server
import json
import threading

import pytest
import requests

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
