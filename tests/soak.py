"""Hours of trouble for a real server, to find a standstill that only a new
start ends. Not part of the test run:

    python tests/soak.py --minutes 120 --folder /dev/shm/soak [FILE ...]

FILE: more documents to convert, beside a made-up picture, text and workbook.

Rounds of about a minute. In each round clients come, wait, leave in the middle,
send half of a file or stop reading, while the model server is slow, silent,
gone, answers with errors, or never ends its answer, and the folders are full or
deleted. Then the trouble ends, and the server must be as new WITHOUT a restart:
no document counted, no place at the model held, no file left, /health says ok,
and a new document converts soon. Any other state is a fault and is printed.
"""
import argparse
import collections
import http.server
import io
import json
import os
import pathlib
import random
import shutil
import socket
import subprocess
import sys
import threading
import time

import requests
from PIL import Image, ImageDraw

PAGE = json.dumps({
    "metadata": {"title": None, "authors": None, "organization": None, "year": None, "doc_type": None},
    "summary": None, "figures": [], "tables": [],
    "semantic_chunks": [{"chunk_id": "1", "title": None, "content": "Pump test 1", "keywords": [],
                         "section_type": "body"}]})
MODES = ["good", "slow", "silent", "error", "drips", "half", "garbage", "gone"]
FOLDERS = ["good", "good", "good", "full", "deleted"]


class Model:
    def __init__(self):
        self.mode, self.open, self.most, self.lock = "good", 0, 0, threading.Lock()
        model = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _left(self):
                self.connection.settimeout(0.1)
                try:
                    return self.connection.recv(1) == b""
                except TimeoutError:
                    return False
                except OSError:
                    return True

            def _head(self, kind, length=None, status=200):
                self.send_response(status)
                self.send_header("Content-Type", kind)
                if length is not None:
                    self.send_header("Content-Length", str(length))
                self.end_headers()

            def do_GET(self):
                self._work(json.dumps({"data": [{"id": "shrew-ocr", "max_model_len": 32768}]}).encode(),
                           "application/json")

            def do_POST(self):
                query = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                usage = {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}
                if query.get("stream"):
                    chunk = {"choices": [{"index": 0, "delta": {"content": PAGE}, "finish_reason": "stop"}],
                             "usage": usage}
                    body, kind = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(), "text/event-stream"
                else:
                    body, kind = json.dumps({"choices": [{"index": 0, "finish_reason": "stop", "message": {
                        "role": "assistant", "content": PAGE}}], "usage": usage}).encode(), "application/json"
                with model.lock:
                    model.open += 1
                    model.most = max(model.most, model.open)
                try:
                    self._work(body, kind)
                finally:
                    with model.lock:
                        model.open -= 1

            def _work(self, body, kind):
                mode = model.mode
                try:
                    if mode == "silent":
                        while model.mode == "silent":
                            if self._left():
                                return
                    elif mode == "slow":
                        time.sleep(random.uniform(0.5, 4))
                    elif mode == "error":
                        body = b'{"error":"made-up"}'
                        return self._head("application/json", len(body), 500) or self.wfile.write(body)
                    elif mode == "garbage":
                        body = b"data: {no json\n\n\xff\xfe<html>"
                    elif mode == "half":        # the connection ends in the middle of the answer
                        self._head(kind, len(body))
                        self.wfile.write(body[:len(body) // 2])
                        return self.connection.close()
                    elif mode == "drips":
                        self._head(kind)
                        while model.mode == "drips":
                            self.wfile.write(b" ")
                            self.wfile.flush()
                            time.sleep(0.2)
                        return
                    self._head(kind, len(body))
                    self.wfile.write(body)
                except OSError:
                    pass

        self.handler = Handler
        self.server = None
        self.start()

    def start(self, port=0):
        class Server(http.server.ThreadingHTTPServer):
            daemon_threads, request_queue_size = True, 128
        self.server = Server(("127.0.0.1", port), self.handler)
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def set(self, mode):
        if self.mode == "gone" and mode != "gone":
            self.start(self.port)
        self.mode = mode
        if mode == "gone":
            self.server.shutdown()
            self.server.server_close()


def _page():
    image, data = Image.new("RGB", (850, 1100), "white"), io.BytesIO()
    ImageDraw.Draw(image).text((80, 80), "Pump test 1", fill="black")
    image.save(data, "PNG")
    return data.getvalue()


def documents(extra):
    text = b"Pump test 1\n\n" * 200
    out = [("a.png", _page()), ("a.txt", text)]
    try:
        import openpyxl
        book, data = openpyxl.Workbook(), io.BytesIO()
        for n in range(200):
            book.active.append([n, "Pump", n / 7])
        book.save(data)
        out.append(("a.xlsx", data.getvalue()))
    except ImportError:
        pass
    return out + [(os.path.basename(f), open(f, "rb").read()) for f in extra]


class Clients:
    def __init__(self, url, files):
        self.url, self.files, self.count = url, files, collections.Counter()

    def _file(self):
        name, data = random.choice(self.files)
        return {"file": (name, data)}

    def waits(self):
        r = requests.post(self.url + "/v1/convert", files=self._file(), timeout=200)
        self.count[f"convert {r.status_code}"] += 1

    def streams(self):
        end = "no end"
        with requests.post(self.url + "/v1/convert/stream", files=self._file(), stream=True, timeout=200) as r:
            for line in r.iter_lines():
                if line.startswith(b"event: ") and line[7:] in (b"complete", b"error"):
                    end = line[7:].decode()
        self.count[f"stream {r.status_code} {end}"] += 1

    def leaves(self):
        path = random.choice(["/v1/convert", "/v1/convert/stream"])
        try:
            with requests.post(self.url + path, files=self._file(), stream=True,
                               timeout=(5, random.uniform(0.05, 8))) as r:
                time.sleep(random.uniform(0, 5))
                self.count[f"left {r.status_code}"] += 1
        except requests.RequestException:
            self.count["left"] += 1

    def _raw(self, path, share, stay):
        body = requests.Request("POST", self.url + path, files=self._file()).prepare()
        host, port = self.url[7:].split(":")
        with socket.create_connection((host, int(port)), 10) as s:
            head = "".join(f"{k}: {v}\r\n" for k, v in body.headers.items())
            s.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\n{head}\r\n".encode() + body.body[:int(len(body.body) * share)])
            time.sleep(stay)

    def half(self):
        self._raw("/v1/convert", random.random() * 0.9, random.uniform(0, 20))
        self.count["half of a file"] += 1

    def reads_nothing(self):
        self._raw("/v1/convert/stream", 1, random.uniform(5, 30))
        self.count["does not read"] += 1

    def one(self, kind):
        try:
            getattr(self, kind)()
        except Exception as e:  # noqa: BLE001
            self.count[f"{kind}: {type(e).__name__}"] += 1


def state(pid):
    try:
        status = pathlib.Path(f"/proc/{pid}/status").read_text()
        number = lambda key: int(status.split(key + ":")[1].split()[0])  # noqa: E731
        return {"rss_mb": number("VmRSS") // 1024, "threads": number("Threads"),
                "files_open": len(os.listdir(f"/proc/{pid}/fd"))}
    except OSError:
        return {}


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("--minutes", type=float, default=5)
    ask.add_argument("--folder", required=True, help="a new folder on a small tmpfs: it is filled up")
    ask.add_argument("--clients", type=int, default=60)
    ask.add_argument("--seed", type=int, default=1)
    ask.add_argument("--calm", type=float, default=45, help="seconds without any answer that count as a standstill")
    ask.add_argument("files", nargs="*")
    a = ask.parse_args()
    random.seed(a.seed)
    folder = pathlib.Path(a.folder)
    folder.mkdir(parents=True)
    model, scratch = Model(), folder / "scratch"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "VLM_URL": f"http://127.0.0.1:{model.port}", "VLM_MODEL": "shrew-ocr", "SHREW_WORKERS": "1",
           "PIPELINE_CONCURRENCY": "3", "VLM_CONCURRENCY": "4", "SHREW_SCRATCH_DIR": str(scratch),
           "SHREW_EMPTY_ALERT_S": "8", "SHREW_CONCURRENCY_DIR": str(folder / "leases"), "SHREW_TELEMETRY_DIR": str(folder / "telemetry")}
    log = open(folder.parent / (folder.name + ".log"), "w")
    server = subprocess.Popen([sys.executable, "-m", "app", "serve", "--host", "127.0.0.1", "--port", str(port)],
                              env=env, stdout=log, stderr=log)
    url, clients, faults = f"http://127.0.0.1:{port}", None, []
    stop = threading.Event()

    def health(timeout=10):
        return requests.get(url + "/health", timeout=timeout)

    def fault(text):
        faults.append(text)
        print("FAULT", text, flush=True)

    def new_document():
        start = time.time()
        r = requests.post(url + "/v1/convert", files={"file": ("a.png", _page())}, timeout=60)
        if r.status_code != 200 or "Pump test 1" not in r.json()["markdown"]:
            return f"status {r.status_code} {r.text[:120]}"
        return None if time.time() - start < 20 else f"{time.time() - start:.0f} s"

    try:
        for _ in range(240):
            try:
                if health(2).ok:
                    break
            except requests.RequestException:
                time.sleep(0.5)
        clients = Clients(url, documents(a.files))
        slowest = [0.0, ""]

        def watch():
            while not stop.wait(1):
                start = time.time()
                try:
                    health(60).json()
                except Exception as e:  # noqa: BLE001
                    fault(f"/health: {type(e).__name__}")
                if time.time() - start > slowest[0]:
                    slowest[:] = [time.time() - start, model.mode]
        threading.Thread(target=watch, daemon=True).start()
        end, turn, table = time.time() + a.minutes * 60, 0, {}
        kinds = ["waits"] * 4 + ["streams"] * 3 + ["leaves"] * 6 + ["half", "reads_nothing"]
        while time.time() < end and server.poll() is None:
            turn += 1
            before, faults_before = collections.Counter(clients.count), len(faults)
            mode, place = random.choice(MODES), random.choice(FOLDERS)
            threads = [threading.Thread(target=clients.one, args=[random.choice(kinds)], daemon=True)
                       for _ in range(random.randint(5, a.clients))]
            for t in threads:
                t.start()
                time.sleep(random.uniform(0, 0.1))
            model.set(mode)
            if place == "deleted":
                shutil.rmtree(folder / "leases", ignore_errors=True)
            elif place == "full":
                try:                        # no buffer: a rest in it would be an error when the file is closed
                    with open(folder / "balloon", "wb", buffering=0) as f:
                        while True:
                            f.write(b"\0" * 2 ** 20)
                except OSError:
                    pass
            time.sleep(random.uniform(10, 30))
            model.set("good")
            (folder / "balloon").unlink(missing_ok=True)
            quiet = time.time()
            # Many documents need their time. A standstill is: nobody gets an answer any more.
            stuck, last = len(threads), time.time()
            while stuck and time.time() - last < a.calm:
                time.sleep(0.2)
                waiting = sum(t.is_alive() for t in threads)
                if waiting < stuck:
                    stuck, last = waiting, time.time()
            answered, what = time.time(), None
            while True:
                try:
                    c = health().json()
                    conv, held = c["concurrency"]["conversions"], c["concurrency"]["vlm"]["in_flight"]
                    left = [p.name for p in scratch.rglob("*") if p.is_file()] if scratch.exists() else []
                    what = {k: v for k, v in {"status": c["status"] != "ok" and c["status"], "running": conv["running"],
                                              "queued": conv["queued"], "at the model": held,
                                              "files": len(left)}.items() if v}
                except Exception as e:  # noqa: BLE001
                    what = {"health": type(e).__name__}
                if not what or time.time() > answered + 15:
                    break
                time.sleep(0.5)
            calm = time.time() - quiet
            if stuck:
                fault(f"round {turn} ({mode}, folder {place}): {stuck} clients without an answer")
            if what:
                fault(f"round {turn} ({mode}, folder {place}): not as new after {calm:.0f} s: {what}")
            wrong = new_document()
            if wrong:
                fault(f"round {turn} ({mode}, folder {place}): new document: {wrong}")
            done = clients.count["convert 200"] + clients.count["stream 200 complete"]
            print(f"round {turn}: {mode}, folder {place}, {len(threads)} clients, as new after {calm:.0f} s, "
                  f"{done} documents so far, {state(server.pid)}", flush=True)
            for key in (mode, f"folder {place}"):
                row = table.setdefault(key, {"rounds": 0, "faults": 0, "longest": 0, "answers": collections.Counter()})
                row["rounds"] += 1
                row["faults"] += len(faults) - faults_before
                row["longest"] = max(row["longest"], round(calm))
                row["answers"] += clients.count - before
        stop.set()
        if server.poll() is not None:
            fault(f"the server ended with {server.poll()}")
        print(f"rounds {turn}, faults {len(faults)}, slowest /health {slowest[0]:.1f} s ({slowest[1]}), "
              f"most calls at the model at once {model.most}")
        print("clients", dict(sorted(clients.count.items())))
        for key, row in sorted(table.items()):
            print(f"{key}: {row['rounds']} rounds, {row['faults']} faults, as new after {row['longest']} s at most,",
                  dict(sorted(row["answers"].items())))
    finally:
        stop.set()                          # a server that ends takes no new call: that is no fault
        server.terminate()
        try:
            server.wait(20)
        except subprocess.TimeoutExpired:
            print("FAULT the server did not end after SIGTERM")
            server.kill()
        shutil.rmtree(folder, ignore_errors=True)
    text = open(log.name, errors="replace").read()
    print("tracebacks in the log", text.count("Traceback"))
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main())
