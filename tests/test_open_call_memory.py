"""A client that leaves must not leave the pages of its document in the memory."""
import gc
import threading
import weakref
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from app import open_call


class Answer(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"               # the connection stays open and goes back to its pool

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args):
        pass


@pytest.fixture
def url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()
    server.server_close()


class Page:
    """Stands for the picture of a page: a local variable of the code that asks the model."""


def ask(url, pages, leaves):
    page = Page()
    pages.append(weakref.ref(page))
    with open_call.OpenCall() as call:
        answer = open_call.post(url, call=call, data=b"x")
        assert answer.text == "ok"
        if leaves:                              # just when the answer is complete
            call._left()


@pytest.mark.parametrize("leaves", [False, True])
def test_a_page_is_free_after_its_call(url, leaves):
    pages = []
    for _ in range(3):
        try:
            ask(url, pages, leaves)
        except requests.ConnectionError as e:
            assert leaves and isinstance(e, open_call.ClientLeft)
        else:
            assert not leaves
    gc.collect()
    assert [ref() for ref in pages] == [None] * 3
