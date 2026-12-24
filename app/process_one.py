"""Process 1 of a container.

The kernel gives each process whose parent has ended to process 1, and it stays in the
list as a dead process until process 1 collects it. LibreOffice leaves some at each
conversion. When the server itself is process 1, nobody collects them, and at the limit
of processes no conversion can start. The server cannot collect them itself: it would
take the exit codes of the programs that it waits for.

So process 1 only starts the server as its child, passes signals on, collects the dead,
and ends with the code of the server. ``docker run --init`` does the same from outside.
"""

from __future__ import annotations

import os
import signal
import subprocess

_ORDER_TO_END = (signal.SIGTERM, signal.SIGINT)       # the server handles these; process 1 ignores the others


def run(command: list[str]) -> int:
    """Start the command, wait for its end, and return the exit code for process 1."""
    ordered = False
    server: subprocess.Popen | None = None
    early: list[int] = []               # came before the server was there

    def pass_on(number, _frame=None):
        nonlocal ordered
        ordered = True
        if server is not None:
            try:
                os.kill(server.pid, number)
            except ProcessLookupError:
                pass
        else:
            early.append(number)

    for number in _ORDER_TO_END:
        signal.signal(number, pass_on)
    # A session of its own: Ctrl+C in a terminal then reaches the server once, from here.
    server = subprocess.Popen(command, start_new_session=True)
    for number in early:
        os.kill(server.pid, number)
    while True:
        pid, status = os.wait()
        if pid == server.pid:
            server.returncode = code = os.waitstatus_to_exitcode(status)
            if code >= 0:
                return code
            # The server ends its work and then sends itself the signal that ordered the end.
            return 0 if ordered and -code in _ORDER_TO_END else 128 - code
