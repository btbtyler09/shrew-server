"""Free memory goes back to the system after a document."""
import subprocess
import sys
import threading
import time

import pytest

from app import server

CODE = """
import ctypes, threading, time
from app import server
def rss():
    return int(open('/proc/self/statm').read().split()[1]) * 4 // 1024
threading.Thread(target=server._give_memory_back, args=[0.1], daemon=True).start()
# Small pieces, and one in use at the end: this is how glibc keeps all of the space before it.
pieces = [bytes(1000) + bytes([i % 250]) for i in range(200_000)]
last = ctypes.CDLL(None).malloc(500)
full = rss(); del pieces; kept = rss()
server._remove('/nothing', None); time.sleep(1); print(full - kept, full - rss())
"""


@pytest.mark.skipif(not server._trim, reason="this C library has no malloc_trim (musl)")
def test_the_memory_of_a_document_goes_back_to_the_system():
    out = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, check=True).stdout
    without, freed = map(int, out.split()[-2:])
    assert without < 50 and freed > 100


def test_one_call_at_a_time_and_no_more_than_one_in_the_wait(monkeypatch, tmp_path):
    calls, running, most = [], [0], [0]

    def trim(pad):
        running[0] += 1
        most[0] = max(most[0], running[0])
        calls.append(time.monotonic())
        time.sleep(0.05)
        running[0] -= 1
    monkeypatch.setattr(server, "_trim", trim)
    monkeypatch.setattr(server, "_document_ended", threading.Event())
    threading.Thread(target=server._give_memory_back, args=[0.3], daemon=True).start()
    end = time.monotonic() + 1.5
    while time.monotonic() < end:                   # a document ends every 10 ms
        start = time.monotonic()
        server._remove(str(tmp_path / "nothing"), None)
        assert time.monotonic() - start < 0.04      # the end of a document does not wait for it
        time.sleep(0.01)
    time.sleep(0.5)
    assert most[0] == 1 and 3 <= len(calls) <= 6 and min(b - a for a, b in zip(calls, calls[1:])) >= 0.3
    seen = len(calls)
    time.sleep(0.5)
    assert len(calls) == seen                       # no document, no call


def test_an_error_does_not_end_it_and_reaches_nobody(monkeypatch, tmp_path):
    calls = []

    def trim(pad):
        calls.append(pad)
        raise OSError("x")
    monkeypatch.setattr(server, "_trim", trim)
    monkeypatch.setattr(server, "_document_ended", threading.Event())
    threading.Thread(target=server._give_memory_back, args=[0.05], daemon=True).start()
    for n in (1, 2):
        server._remove(str(tmp_path / "nothing"), None)
        time.sleep(0.3)
        assert len(calls) == n


@pytest.mark.parametrize("there", [True, False])
def test_the_server_starts_it_only_where_the_system_has_it(monkeypatch, caplog, there):
    from fastapi.testclient import TestClient
    started = threading.Event()
    monkeypatch.setattr(server, "_trim", (lambda pad: None) if there else None)
    monkeypatch.setattr(server, "_give_memory_back", started.set)
    with caplog.at_level("INFO"), TestClient(server.app) as client:
        assert started.wait(1) is there
        assert client.get("/ui").status_code == 200
    assert ("no malloc_trim" in caplog.text) is not there
