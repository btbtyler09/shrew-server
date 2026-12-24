"""A call to a model server that another thread can end.

``requests`` limits only the time between two bytes. A call to a server that
says nothing waits for the whole limit (20 minutes for a page), also when the
client of the document left long ago, and an answer that comes one byte at a
time never ends. Each such call holds a place of the server.

An OpenCall knows the connection of its call. ``cut`` closes it: the waiting
thread wakes up at once, and the model server sees that nobody listens.
"""
import socket
import threading
import weakref

import requests
from requests.adapters import HTTPAdapter


class ClientLeft(requests.ConnectionError):
    """The document was cancelled; the call was ended. Not a fault of the model server."""


class OpenCall:
    """``limit_s``: the longest time for the whole call (None: no limit).
    ``progress``: the ProgressReporter of the document; its cancel() ends the call."""

    def __init__(self, limit_s: float | None = None, progress=None):
        self._limit_s, self._progress = limit_s, progress
        self._lock, self._sockets, self._error = threading.Lock(), [], None
        self._timer = None

    def _cut(self, error: Exception) -> None:
        with self._lock:
            if self._error is None:
                self._error = error
            sockets = list(self._sockets)
        for s in sockets:
            _shut(s)

    def _left(self) -> None:
        self._cut(ClientLeft("the document was cancelled"))

    def connected(self, sock) -> None:
        with self._lock:
            self._sockets.append(sock)
            late = self._error is not None
        if late:
            _shut(sock)

    def __enter__(self):
        if self._limit_s is not None:
            self._timer = threading.Timer(self._limit_s, self._cut, [requests.Timeout(
                f"no complete answer after {self._limit_s:.0f} s")])
            self._timer.daemon = True
            self._timer.start()
        if self._progress is not None:
            self._progress.on_cancel(self._left)
        return self

    def __exit__(self, kind, error, trace):
        if self._timer is not None:
            self._timer.cancel()
        if self._progress is not None:
            self._progress.off_cancel(self._left)
        # A closed connection can look like the end of the answer: the reason
        # counts, also when the reading ended without an error.
        if self._error is not None and (error is None or isinstance(error, Exception)):
            raise self._error from error


def _shut(sock) -> None:
    try:        # of the plain socket: a TLS object must not change while another thread reads it
        socket.socket.shutdown(sock, socket.SHUT_RDWR)
    except OSError:
        pass


class _Adapter(HTTPAdapter):
    """Tells the call about each connection that it opens, also through a proxy."""

    def __init__(self, call: OpenCall):
        self._call = call
        super().__init__()

    def _watched(self, manager):
        # Not the call itself: urllib3 holds each connection of a pool until the pool
        # is gone. The error of the call holds, by its traceback, the pool and the
        # pictures of the page: all of it stayed in the memory for good.
        known = weakref.ref(self._call)

        def watched(pool):
            class Connection(pool.ConnectionCls):
                def connect(self):
                    super().connect()
                    if (call := known()) is not None:
                        call.connected(self.sock)
            return type(pool.__name__, (pool,), {"ConnectionCls": Connection})
        manager.pool_classes_by_scheme = {
            scheme: watched(pool) for scheme, pool in manager.pool_classes_by_scheme.items()}
        return manager

    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, **kwargs)
        self._watched(self.poolmanager)

    def proxy_manager_for(self, proxy, **kwargs):
        known = proxy in self.proxy_manager
        manager = super().proxy_manager_for(proxy, **kwargs)
        return manager if known else self._watched(manager)


def post(url, call: OpenCall | None = None, **kwargs):
    """requests.post, on connections that ``call`` can close."""
    if call is None:
        return requests.post(url, **kwargs)
    with requests.Session() as session:
        for scheme in ("http://", "https://"):
            session.mount(scheme, _Adapter(call))
        return session.post(url, **kwargs)
