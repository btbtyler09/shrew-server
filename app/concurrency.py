"""Cross-process conversion-activity tracking for /health (v0.3.7).

Uvicorn workers are separate processes, so in-process counters cannot answer
"is this server saturated?" — the lease DIRECTORY is the shared source of
truth. One lease file per conversion:

- ``queued-<uuid>.lease`` is created (exclusively, locked) when a conversion
  is admitted and starts waiting for the worker's pipeline gate;
- it is atomically renamed to ``running-<uuid>.lease`` when the gate is
  acquired (the flock rides the inode, so the lock survives the rename);
- it is unlinked and closed on completion, failure, cancellation, or
  disconnect.

Crash safety is the flock itself: the kernel drops a process's locks when it
dies, so an UNLOCKED lease file is by definition a crashed worker's footprint.
``snapshot()`` prunes those instead of counting them, and ``prune_stale()``
runs at startup — no stale count can survive a crash or restart, while live
workers' leases (locks held) are never touched.

Security: directory 0700 and files 0600, owned by the service user; opens use
O_NOFOLLOW | O_CLOEXEC (and O_EXCL on create); symlinks, foreign-owned and
irregular files are ignored. Lease files are empty — nothing secret to leak.

The directory defaults to <tmpdir>/shrew-concurrency; override with
SHREW_CONCURRENCY_DIR (multiple shrew-server instances on one box should get
separate directories, or their counts merge).
"""

from __future__ import annotations

import errno
import fcntl
import logging
import os
import stat
import tempfile  # noqa: F401  (tests patch tempfile.gettempdir)
import threading
import time
import uuid

from . import scratch as _scratch

logger = logging.getLogger("shrew.concurrency")

_SUFFIX = ".lease"
_NEW_S = 60.0       # seconds: an older new-* file has no living process
_OPEN_FLAGS = os.O_NOFOLLOW | os.O_CLOEXEC
_here_lock = threading.Lock()
_mine: dict[str, str] = {}      # the documents of this process: name of the lease -> "queued" or "running"
_folder_fault = None     # why the folder for the VLM slots cannot be used; each reason is logged once


def _dir() -> str:
    return os.environ.get(
        "SHREW_CONCURRENCY_DIR",
        os.path.join(_scratch.system_tmp(), "shrew-concurrency"))


def ensure_dir() -> str:
    """Create/validate the lease directory: 0700, our uid, a real directory."""
    d = _dir()
    os.makedirs(d, mode=0o700, exist_ok=True)
    st = os.lstat(d)
    if not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode):
        raise RuntimeError(f"lease path {d} is not a directory")
    if st.st_uid != os.geteuid():
        raise RuntimeError(f"lease dir {d} is not owned by the service user")
    if stat.S_IMODE(st.st_mode) != 0o700:
        os.chmod(d, 0o700)
    return d


class Lease:
    """One conversion's liveness token. Create = queued; mark_running() after
    the pipeline gate is acquired; release() always (finally). The exclusive
    flock is held for the whole lease lifetime."""

    def __init__(self):
        d = ensure_dir()
        name = uuid.uuid4().hex
        self._path = os.path.join(d, f"queued-{name}{_SUFFIX}")
        self._name = name
        # The file gets its name for snapshot() only when it is locked: a file
        # without a lock is taken for one of a dead process and deleted.
        new_path = os.path.join(d, f"new-{name}{_SUFFIX}")
        self._fd = os.open(
            new_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | _OPEN_FLAGS, 0o600)
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.rename(new_path, self._path)
        except OSError:
            os.close(self._fd)
            os.unlink(new_path)
            raise
        self._released = False
        with _here_lock:
            _mine[self._name] = "queued"

    def mark_running(self) -> None:
        if self._released:
            return
        with _here_lock:
            _mine[self._name] = "running"
        new_path = os.path.join(_dir(), f"running-{self._name}{_SUFFIX}")
        try:
            os.rename(self._path, new_path)  # atomic; the flock rides the inode
        except OSError as e:                 # advisory: never let it stop a conversion
            logger.warning(f"lease rename failed: {e}")
            return
        self._path = new_path

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        with _here_lock:
            _mine.pop(self._name, None)
        try:
            os.unlink(self._path)
        except FileNotFoundError:
            pass
        except OSError as e:  # never let cleanup break a conversion path
            logger.warning(f"lease unlink failed: {e}")
        try:
            os.close(self._fd)  # drops the flock
        except OSError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class NullLease:
    """No-op stand-in when lease creation fails (disk full, bad perms):
    activity tracking is advisory — it must never fail a conversion."""

    def mark_running(self) -> None:
        pass

    def release(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def new_lease():
    """A Lease, or a NullLease if the lease dir is unusable (logged)."""
    try:
        return Lease()
    except Exception as e:  # noqa: BLE001 — advisory layer
        logger.warning(f"conversion lease unavailable: {e}")
        return NullLease()


def snapshot(prune: bool = True) -> dict:
    """Aggregate counts across ALL workers: {"running": n, "queued": m}.

    A lease whose flock can be taken has no living holder — pruned (when
    prune=True), never counted. Symlinks, foreign-owned and irregular files
    are ignored entirely.
    """
    counts = {"running": 0, "queued": 0}
    d = _dir()
    with _here_lock:
        mine = dict(_mine)      # before the folder is read: a document that ends now is not counted twice
    try:
        entries = os.listdir(d)
    except FileNotFoundError:
        entries = []
    # A document of this process whose file was deleted by somebody else.
    on_disk = {name.split("-", 1)[-1][:-len(_SUFFIX)] for name in entries}
    with _here_lock:
        for name, state in mine.items():
            if name not in on_disk and name in _mine:
                counts[state] += 1
    for name in entries:
        if name.startswith("queued-") and name.endswith(_SUFFIX):
            state = "queued"
        elif name.startswith("running-") and name.endswith(_SUFFIX):
            state = "running"
        elif name.startswith("new-") and name.endswith(_SUFFIX):
            state = None        # not locked yet, or its process was killed before the lock
        else:
            continue
        path = os.path.join(d, name)
        try:
            st = os.lstat(path)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid():
                continue
            if state is None and time.time() - st.st_mtime < _NEW_S:
                continue
            fd = os.open(path, os.O_RDONLY | _OPEN_FLAGS)
        except OSError:
            continue  # vanished (released/renamed mid-scan) or unopenable
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as e:
                if state and e.errno in (errno.EAGAIN, errno.EACCES):
                    counts[state] += 1  # locked -> holder alive
                continue
            # Lock acquired: the holder is dead. Prune the footprint.
            if prune:
                try:
                    os.unlink(path)
                    logger.info(f"pruned stale lease {name} (crashed worker)")
                except FileNotFoundError:
                    pass
        finally:
            os.close(fd)
    return counts


def prune_stale() -> None:
    """Startup sweep: drop crashed workers' leases, keep live ones."""
    snapshot(prune=True)


class Ticket:
    """One waiting document. ``small``: it may also take the place for small files."""

    def __init__(self, small: bool = False):
        self.small = small


class WaitingLine:
    """The documents of this worker that wait for a place, in the order of arrival.

    Only the first in line may take a place, so nobody is overtaken. The place for small
    files goes to the first small one: it takes no turn away from a document before it. A place is
    never handed to a waiting document: one that is gone cannot keep it. Who joins
    must leave in a ``finally``, else all documents behind it wait for ever."""

    def __init__(self):
        self._lock = threading.Lock()
        self._line: list[Ticket] = []

    def join(self, small: bool = False) -> Ticket:
        ticket = Ticket(small)
        with self._lock:
            self._line.append(ticket)
        return ticket

    def is_first(self, ticket: Ticket) -> bool:
        with self._lock:
            return bool(self._line) and self._line[0] is ticket

    def is_first_small(self, ticket: Ticket) -> bool:
        with self._lock:
            return next((t for t in self._line if t.small), None) is ticket

    def leave(self, ticket: Ticket) -> None:
        with self._lock:
            if ticket in self._line:
                self._line.remove(ticket)


# ── cross-process VLM slot gate ─────────────────────────────────────────────
# VLM_CONCURRENCY must bound in-flight VLM calls across ALL uvicorn workers —
# the model server has a fixed number of serving slots, and N spawned workers
# each holding their own N-sized semaphore multiply the real load by N (the
# audit-#14 bug). The gate is a row of slot files: holding slot i = holding
# an exclusive flock on slot-i.lock. Crash-safe like the leases (the kernel
# drops a dead process's flocks), no shared parent process required, and the
# same 0700/0600 + O_NOFOLLOW|O_CLOEXEC discipline.


def _slots_dir() -> str:
    d = os.path.join(ensure_dir(), "vlm-slots")
    os.makedirs(d, mode=0o700, exist_ok=True)
    return d


class VlmSlot:
    """A held VLM serving slot. release() in a finally, always."""

    def __init__(self, fd: int):
        self._fd = fd
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        try:
            os.close(self._fd)  # drops the flock; the slot file persists
        except OSError:
            pass
        _count_here(-1)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class _LocalSlot(VlmSlot):
    """A slot without a file, for a folder that cannot be used."""

    def __init__(self):
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            _count_here(-1, local=True)


_here = {"all": 0, "local": 0}      # slots that this process holds; "local": those without a file


def _count_here(change: int, local: bool = False) -> None:
    with _here_lock:
        _here["all"] += change
        if local:
            _here["local"] += change


def _local_slot(limit: int):
    with _here_lock:
        if _here["all"] >= limit:
            return None
        _here["all"] += 1
        _here["local"] += 1
    return _LocalSlot()


def _try_slot(d: str, i: int):
    """The slot, or None when somebody holds it. Raises OSError when the file cannot be used."""
    path = os.path.join(d, f"slot-{i:03d}.lock")
    fd = os.open(path, os.O_CREAT | os.O_WRONLY | _OPEN_FLAGS, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        os.close(fd)
        if e.errno in (errno.EAGAIN, errno.EACCES):
            return None
        raise
    _count_here(+1)
    return VlmSlot(fd)


def acquire_vlm_slot(limit: int, block: bool = True,
                     poll_s: float = 0.025, stopped=lambda: False) -> VlmSlot | None:
    """Take one of `limit` machine-wide VLM slots.

    limit <= 0 disables the gate (returns None — caller proceeds ungated).
    block=True waits until a slot frees (a VLM call parked here is exactly a
    call that would otherwise be queueing inside the saturated model server);
    block=False returns None when all slots are held, and so does a wait whose
    ``stopped()`` becomes true.

    The folder is looked up again in each round: a clean-up of /tmp can delete
    it. When it cannot be used at all (disk full, no rights), the limit holds
    for this process only. A call never waits for a folder.

    The calls of this process that wait stand in one line, and only the first may
    take a slot. Else the threads of a long document take each slot again at once,
    and one call of a small file waits for minutes.
    """
    if limit <= 0:
        return None
    if not block:
        return _take_slot(limit, False, poll_s, stopped)
    ticket = _slot_line.join()
    try:
        while not _slot_line.is_first(ticket):
            if stopped():
                return None
            time.sleep(poll_s)
        return _take_slot(limit, True, poll_s, stopped)
    finally:
        _slot_line.leave(ticket)


_slot_line = WaitingLine()


def _take_slot(limit: int, block: bool, poll_s: float, stopped) -> VlmSlot | None:
    global _folder_fault
    waiting_logged, gone = False, 0
    while not stopped():
        try:
            d = _slots_dir()
            for i in range(limit):
                slot = _try_slot(d, i)
                if slot is not None:
                    _folder_fault = None
                    return slot
        except (OSError, RuntimeError) as e:
            gone += 1
            if type(e) is not FileNotFoundError or gone > 3:    # just deleted: the next round makes it again
                fault = getattr(e, "strerror", None) or str(e)
                if fault != _folder_fault:
                    logger.warning(f"the folder for the VLM slots cannot be used ({fault}); "
                                   f"VLM_CONCURRENCY counts for this process only")
                    _folder_fault = fault
                slot = _local_slot(limit)
                if slot is not None:
                    return slot
        if not block:
            return None
        if not waiting_logged:
            logger.debug("VLM gate full (cross-process), waiting for a slot...")
            waiting_logged = True
        time.sleep(poll_s)
    return None


def vlm_in_flight() -> int:
    """How many VLM slots are currently held, machine-wide. Counts every
    slot file ever created (a stale higher-limit file is only counted while
    some process actually holds its lock)."""
    held = _here["local"]
    try:
        d = _slots_dir()
        names = os.listdir(d)
    except (OSError, RuntimeError):
        return held
    for name in names:
        if not (name.startswith("slot-") and name.endswith(".lock")):
            continue
        path = os.path.join(d, name)
        try:
            st = os.lstat(path)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid():
                continue
            fd = os.open(path, os.O_RDONLY | _OPEN_FLAGS)
        except OSError:
            continue
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as e:
                if e.errno in (errno.EAGAIN, errno.EACCES):
                    held += 1
        finally:
            os.close(fd)
    return held
