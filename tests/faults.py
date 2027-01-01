"""Faults in the process that draws pages or reads a workbook. It is a new process, so it does not see a monkeypatch:
with ``set_faults`` it starts here, and goes on in app/rasterizer.py."""
import functools
import os
import signal
import time

from app import rasterizer


def set_faults(monkeypatch, **faults):
    """``crash``: at once. ``wait`` and ``work``: seconds. ``mb``: memory that grows at the start, ``page_mb``: that each page leaves.
    ``log``: a file with the number of each drawing. ``kill``: (page, file), one time; 2.5 is between the pages 2 and 3.
    ``form_crash``: at the form fields of this page, or with 0 when the form is opened."""
    monkeypatch.setattr(rasterizer, "_isolated_entry", functools.partial(entry, faults))


def in_this_process(monkeypatch):
    """No new process, so the test can change what it does."""
    def run(fn_name, *args, **kwargs):
        with rasterizer.RASTERIZE_LOCK:
            return getattr(rasterizer, fn_name)(*args)
    monkeypatch.setattr(rasterizer, "_run_isolated", run)


def entry(faults, conn, fn_name, args):
    held = []
    if faults.get("crash"):
        os.kill(os.getpid(), signal.SIGSEGV)
    time.sleep(faults.get("wait", 0))
    while time.process_time() < faults.get("work", 0):
        pass
    for _ in range(faults.get("mb", 0) // 10):
        held.append(b"x" * 10_000_000)
        time.sleep(0.02)
    told = _Told(conn, faults)
    if faults.get("form_crash"):
        hide = rasterizer._hide_passwords
        rasterizer._hide_passwords = lambda doc, page: (
            os.kill(os.getpid(), signal.SIGSEGV) if told.page == faults["form_crash"] else hide(doc, page))
    rasterizer._isolated_entry(told, fn_name, args)


class _Told:
    """The line to the server. What the process tells shows where it is."""

    def __init__(self, conn, faults):
        self.conn, self.faults, self.page, self.held = conn, faults, None, []

    def close(self):
        self.conn.close()

    def send(self, message):
        self.conn.send(message)
        kind, what = message
        if kind != "told":
            return
        if what[0] == "form" and self.faults.get("form_crash") == 0:
            os.kill(os.getpid(), signal.SIGSEGV)
        if what[0] == "drawing" and what[1] != self.page:
            self.page = what[1]
            if "log" in self.faults:
                with open(self.faults["log"], "a") as f:
                    f.write(f"{self.page}\n")
            self.held.append(b"x" * (self.faults.get("page_mb", 0) * 2 ** 20))
            self.kill(self.page)
        if what[0] == "done" and what[3]:
            self.kill(what[1] + 0.5)

    def kill(self, place):
        page, once = self.faults.get("kill", (None, None))
        if page == place and not os.path.exists(once):
            open(once, "w").close()
            time.sleep(0.2)                 # what was told is read
            os.kill(os.getpid(), signal.SIGKILL)
