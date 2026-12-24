"""The real server under load: many documents and open streams at once, clients
that leave, and a model that becomes slow and then silent for a time.

v0.6.1 stood still here, and only a new start helped: waiting documents and open
streams held all threads of the common pool (processors + 4, at most 32), and the
document whose turn it was found none.
"""
import http.server
import io
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest
import requests
from PIL import Image, ImageDraw

DOCUMENTS, STREAMS, LEAVING = 40, 20, 10      # together more than the largest pool

PAGE = json.dumps({
    "metadata": {"title": None, "authors": None, "organization": None, "year": None, "doc_type": None},
    "summary": None, "figures": [], "tables": [],
    "semantic_chunks": [{"chunk_id": "1", "title": None, "content": "Pump test 1", "keywords": [],
                         "section_type": "body"}]})


class _Model:
    """A stand-in model server. `delay`: seconds for one answer. While `silent`
    is set it accepts each connection, also of a health check, and says nothing."""

    def __init__(self):
        self.delay, self.silent, self.calls = 0.05, threading.Event(), 0
        model = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _wait(self):
                while model.silent.is_set():
                    time.sleep(0.05)

            def _send(self, kind, body):
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", kind)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass    # the server did not wait any longer

            def do_GET(self):
                self._wait()
                self._send("application/json", json.dumps(
                    {"object": "list", "data": [{"id": "shrew-ocr", "max_model_len": 32768}]}).encode())

            def do_POST(self):
                query = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                model.calls += 1
                self._wait()
                time.sleep(model.delay)
                usage = {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}
                if query.get("stream"):
                    chunk = {"choices": [{"index": 0, "delta": {"content": PAGE}, "finish_reason": "stop"}],
                             "usage": usage}
                    self._send("text/event-stream", f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
                else:
                    answer = {"choices": [{"index": 0, "finish_reason": "stop",
                                           "message": {"role": "assistant", "content": PAGE}}], "usage": usage}
                    self._send("application/json", json.dumps(answer).encode())

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@contextmanager
def _server(tmp_path, model):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "VLM_URL": model.url, "VLM_MODEL": "shrew-ocr", "SHREW_WORKERS": "1",
           "PIPELINE_CONCURRENCY": "3", "SHREW_SCRATCH_DIR": str(tmp_path / "scratch"),
           "SHREW_ALLOW_DISK_SCRATCH": "1",     # made-up pages only
           "SHREW_CONCURRENCY_DIR": str(tmp_path / "leases"), "SHREW_TELEMETRY_DIR": str(tmp_path / "tel")}
    with open(tmp_path / "server.log", "w") as log:
        process = subprocess.Popen([sys.executable, "-m", "app", "serve", "--host", "127.0.0.1", "--port", str(port)],
                                   env=env, stdout=log, stderr=log)
        url = f"http://127.0.0.1:{port}"
        try:
            for _ in range(240):
                try:
                    requests.get(url + "/health", timeout=2)
                    break
                except requests.RequestException:
                    assert process.poll() is None, (tmp_path / "server.log").read_text()[-3000:]
                    time.sleep(0.25)
            else:
                raise AssertionError("no start: " + (tmp_path / "server.log").read_text()[-3000:])
            yield url
        finally:
            process.terminate()
            try:
                process.wait(15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@pytest.fixture
def ram(tmp_path):
    """The server's folders, in RAM as in production. A disk that stands still
    for a minute stops a server that writes there, and says nothing about it."""
    if not os.access("/dev/shm", os.W_OK):
        yield tmp_path
        return
    with tempfile.TemporaryDirectory(prefix="shrew-load-", dir="/dev/shm") as folder:
        yield pathlib.Path(folder)


def _page():
    image = Image.new("RGB", (850, 1100), "white")
    ImageDraw.Draw(image).text((80, 80), "Pump test 1", fill="black")
    data = io.BytesIO()
    image.save(data, "PNG")
    return data.getvalue()


def _conversions(url):
    counts = requests.get(url + "/health", timeout=10).json()["concurrency"]["conversions"]
    return counts["running"], counts["queued"]


def test_everybody_gets_an_answer_under_load(ram):
    model, page = _Model(), _page()

    def document(url):
        r = requests.post(url + "/v1/convert", files={"file": ("a.png", page, "image/png")}, timeout=120)
        return r.status_code == 200 and "Pump test 1" in r.json()["markdown"]

    def stream(url):
        with requests.post(url + "/v1/convert/stream", files={"file": ("a.png", page, "image/png")},
                           stream=True, timeout=120) as r:
            end = time.time() + 120     # pings keep a waiting stream open for ever
            for line in r.iter_lines():
                if b'"markdown"' in line:
                    return b"Pump test 1" in line
                if time.time() > end:
                    break
        return False

    def leaves(url):
        with requests.post(url + "/v1/convert/stream", files={"file": ("a.png", page, "image/png")},
                           stream=True, timeout=120):
            time.sleep(1)
        return True

    with _server(ram, model) as url:
        slowest, done = [0.0], threading.Event()

        def watch():
            while not done.is_set():
                start = time.time()
                requests.get(url + "/health", timeout=60)
                slowest[0] = max(slowest[0], time.time() - start)
                time.sleep(0.2)

        jobs = [document] * DOCUMENTS + [stream] * STREAMS + [leaves] * LEAVING
        with ThreadPoolExecutor(len(jobs) + 1) as clients:
            watcher = clients.submit(watch)
            try:
                results = [(job.__name__, clients.submit(job, url)) for job in jobs]
                time.sleep(3)
                model.delay = 0.5           # slow
                time.sleep(3)
                model.silent.set()          # and silent for a time
                time.sleep(8)
                model.silent.clear()
                model.delay = 0.05
                answers = [(name, r.exception() is None and r.result()) for name, r in results]
            finally:
                model.silent.clear()
                done.set()
            watcher.result(timeout=60)

        wrong = [name for name, right in answers if not right]
        assert not wrong, {name: wrong.count(name) for name in wrong}
        assert slowest[0] < 5, f"/health took {slowest[0]:.1f} s"
        for _ in range(50):
            if _conversions(url) == (0, 0):
                break
            time.sleep(0.2)
        assert _conversions(url) == (0, 0)
        assert document(url)                # and the server still works
    log = (ram / "server.log").read_text()
    assert "Traceback" not in log, log[log.index("Traceback") - 500:][:3000]
