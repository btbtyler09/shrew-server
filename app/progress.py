"""Progress reporting for SSE streaming."""

import queue
import threading


class ProgressReporter:
    """Thread-safe progress reporter.

    The pipeline thread calls emit() / emit_complete() / emit_error().
    The SSE endpoint reads dicts from the queue.
    """

    def __init__(self):
        self.queue: queue.Queue = queue.Queue()
        self.cancelled = threading.Event()
        self._lock, self._callbacks = threading.Lock(), []

    def is_cancelled(self) -> bool:
        return self.cancelled.is_set()

    def cancel(self):
        with self._lock:
            self.cancelled.set()
            callbacks = list(self._callbacks)
        for callback in callbacks:
            callback()

    def on_cancel(self, callback):
        """Call ``callback`` when the document is cancelled; at once when it already is."""
        with self._lock:
            self._callbacks.append(callback)
            late = self.cancelled.is_set()
        if late:
            callback()

    def off_cancel(self, callback):
        with self._lock:
            if callback in self._callbacks:
                self._callbacks.remove(callback)

    def emit(self, percent: int, message: str, **counts: int):
        """Push a progress event. ``counts``: pages_done, pages_failed and total_pages while pages are read."""
        self.queue.put({
            "percent": percent,
            "message": message,
            **counts,
        })

    def emit_complete(self, result: dict):
        """Push the final result event."""
        self.queue.put({
            "event": "complete",
            "percent": 100,
            "message": "Complete",
            "result": result,
        })

    def emit_error(self, text: str, reason: str | None = None, message: str | None = None):
        """Push an error event. ``message``: three old errors have their word in front of the sentence there."""
        self.queue.put({
            "event": "error",
            "message": message or text,
            "detail": text,
            **({"reason": reason} if reason else {}),
        })

    def sentinel(self):
        """Place a None sentinel to signal end-of-stream."""
        self.queue.put(None)
