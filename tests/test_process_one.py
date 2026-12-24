"""As process 1 of a container the server collects the ended processes of others.

The kernel gives them to process 1, or to a process that asks for them ("subreaper"),
so the tests need no container."""
import os
import signal
import subprocess
import sys
import time

import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only")

AS_PROCESS_ONE = "import ctypes, sys; ctypes.CDLL(None).prctl(36, 1, 0, 0, 0); from app import process_one; sys.exit(process_one.run([sys.executable, '-c', sys.argv[1]]))"
# A process whose own child ends after it: nobody waits for that one.
LEAVES_TEN = """
import subprocess, sys, time
for _ in range(10):
    subprocess.run([sys.executable, "-c", "import os, time\\nif os.fork() == 0: time.sleep(0.3)"])
code = subprocess.run([sys.executable, "-c", "raise SystemExit(7)"]).returncode
print("ready", code, flush=True)
"""


def start(program):
    return subprocess.Popen([sys.executable, "-c", AS_PROCESS_ONE, program], stdout=subprocess.PIPE, text=True)


def dead_children(pid):
    found = 0
    for name in filter(str.isdigit, os.listdir("/proc")):
        try:
            state, parent = open(f"/proc/{name}/stat").read().rsplit(")", 1)[1].split()[:2]
        except OSError:
            continue
        found += state == "Z" and int(parent) == pid
    return found


def test_ended_processes_are_collected_and_exit_codes_stay():
    one = start(LEAVES_TEN + "time.sleep(2)\nsys.exit(5)")
    assert one.stdout.readline() == "ready 7\n"
    time.sleep(1)
    assert one.poll() is None and dead_children(one.pid) == 0
    assert one.wait(20) == 5


@pytest.mark.parametrize("sent", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_reaches_the_server_once(sent):
    one = start("import signal, sys, time\ngot = []\nfor s in (15, 2): signal.signal(s, lambda *a: got.append(a[0]))\n"
                "print('ready', flush=True)\nwhile not got: time.sleep(0.05)\ntime.sleep(0.5)\nprint(got, flush=True)\nsys.exit(3)")
    assert one.stdout.readline() == "ready\n"
    one.send_signal(sent)
    assert one.stdout.readline() == f"[{int(sent)}]\n"
    assert one.wait(20) == 3


@pytest.mark.parametrize("program,code", [
    ("import os, signal; signal.signal(15, lambda *a: (signal.signal(15, signal.SIG_DFL), os.kill(os.getpid(), 15)))", 0),
    ("", 0),
])
def test_an_ordered_end_is_no_error(program, code):
    """uvicorn ends its work and then sends the signal to itself again."""
    one = start(program + "\nimport time\nprint('ready', flush=True)\ntime.sleep(20)")
    assert one.stdout.readline() == "ready\n"
    one.send_signal(signal.SIGTERM)
    assert one.wait(20) == code


def test_a_server_that_is_killed_gives_the_usual_code():
    one = start("import os; os.kill(os.getpid(), 9)")
    assert one.wait(20) == 137


def test_only_process_one_starts_a_second_process(monkeypatch):
    from app import cli, process_one
    calls = []
    monkeypatch.setattr(sys, "argv", ["shrew", "serve", "--port", "8099"])
    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", "app", "serve", "--port", "8099"])
    monkeypatch.setattr(cli, "_run_serve", lambda args: calls.append(args.port))
    monkeypatch.setattr(process_one, "run", lambda command: calls.append(command) or 4)
    cli.main()
    monkeypatch.setattr(os, "getpid", lambda: 1)
    with pytest.raises(SystemExit) as end:
        cli.main()
    assert calls == [8099, [sys.executable, "-m", "app", "serve", "--port", "8099"]] and end.value.code == 4


def test_process_one_stays_small():
    """It lives as long as the server: no libraries for documents in it."""
    code = "import sys, app.cli, app.process_one; print([m for m in ('fastapi', 'PIL', 'numpy', 'openpyxl', 'bs4') if m in sys.modules])"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout == "[]\n"
