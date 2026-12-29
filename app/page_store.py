"""Finished pages of a document, kept in RAM for the next try.

A document with 1,000 pages takes hours. When the connection breaks, or the caller
starts again, the next request for the same file gets the finished pages from here
and asks the model only for the rest.

- What is kept: the checked answer of the model for one page, before the pages are
  joined. So tables over two pages, the title and the summary are made as always.
- The key holds all that can change the answer: the picture (or the text) that goes
  to the model, the page number, the model, the settings and the server version.
- Only in RAM, in the scratch folder of the service (0700). Nothing is kept when the
  scratch folder is on a disk.
- A page goes away when its document is delivered (but not when the answer has a page that
  the model server did not answer: the next try needs the others), after SHREW_KEEP_PAGES_HOURS
  (6; 0 turns the store off), or as the oldest above SHREW_KEEP_PAGES_MB (200, and
  at most 5 % of the scratch folder).
- Two kinds of files: "<key>.json", a finished page, and "<key>.<process>.part", a half-written
  one. ``forget``, ``sweep`` and a new start of the container delete the first; ``keep``
  itself, or ``sweep`` after 10 minutes, the second.
- Only structured_pipeline._kept_or_asked may call ``keep``, and only with the list of names
  that goes to ``forget`` after the delivery.
- The store never costs a conversion: on each error the page is asked for again.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import shutil
import threading
import time

from . import __version__
from . import scratch as _scratch

logger = logging.getLogger("shrew.page_store")

_SWEEP_S = 600
_FREE_SHARE = 0.15          # with less free room than this, the documents need it


def _number(name: str, default: float) -> float:
    try:
        return max(0.0, float(os.environ.get(name, "") or default))
    except ValueError:
        return default


def _max_age_s() -> float:
    return _number("SHREW_KEEP_PAGES_HOURS", 6) * 3600


def _root() -> str | None:
    state = _scratch.status()
    return state["dir"] if state.get("in_memory") and _scratch._configured_dir else None


def _folder() -> str | None:
    root = _root() if _max_age_s() else None
    return os.path.join(root, "pages") if root else None


def _settings(client, decode) -> list:
    """All settings of the server, without keys. One too many only means that a page is asked for again."""
    env = {k: v for k, v in os.environ.items()
           if k.startswith(("SHREW_", "VLM_")) and "KEY" not in k and not k.startswith("SHREW_KEEP_PAGES")}
    return [__version__, getattr(client, "model", None), str(getattr(client, "base_url", None)),
            dataclasses.asdict(decode) if decode is not None else None, sorted(env.items())]


def key(client, decode, page_no: int, bucket: str | None = None, files: tuple = (), text: str = "") -> str | None:
    """The name of one page in the store; None when nothing is kept."""
    if _folder() is None:
        return None
    try:
        parts = [json.dumps([page_no, bucket, _settings(client, decode)], sort_keys=True, default=str).encode(), text.encode("utf-8", "replace")]
        for path in files:
            with open(path, "rb") as f:
                parts.append(f.read())
        whole = hashlib.sha256()
        for part in parts:
            whole.update(hashlib.sha256(part).digest())
        return whole.hexdigest()
    except Exception as e:  # noqa: BLE001 - see the text above
        logger.warning("a page gets no place in the store: %s", type(e).__name__)
        return None


def find(name: str | None) -> dict | None:
    folder = _folder()
    if name is None or folder is None:
        return None
    path = os.path.join(folder, f"{name}.json")
    try:
        if time.time() - os.stat(path).st_mtime > _max_age_s():
            return None
        with open(path, encoding="utf-8") as f:
            page = json.load(f)
        return page if isinstance(page, dict) and page.get("ok") else None
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        logger.warning("a kept page cannot be read: %s", type(e).__name__)
        return None


def keep(name: str | None, page: dict) -> bool:
    """True when the page is in the store now."""
    folder = _folder()
    if name is None or folder is None or not page.get("ok") or page.get("repetition_abort"):
        return False
    part = os.path.join(folder, f"{name}.{os.getpid()}-{threading.get_ident()}.part")
    try:
        text = json.dumps(page, ensure_ascii=False)
        if json.loads(text) != page:                # it would not be the same page again
            return False
        os.makedirs(folder, mode=0o700, exist_ok=True)
        total, _, free = shutil.disk_usage(folder)
        if free < _FREE_SHARE * total:
            sweep(0)
            return False
        try:
            with open(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(part, os.path.join(folder, f"{name}.json"))
        except OSError:
            _delete(part)
            raise
        sweep(min(_number("SHREW_KEEP_PAGES_MB", 200) * 2 ** 20, 0.05 * total))
        return True
    except Exception as e:  # noqa: BLE001 - see the text above
        logger.warning("a finished page is not kept: %s", type(e).__name__)
        return False


def forget(names: list[str]) -> None:
    """The document is delivered: its pages go away."""
    folder = _folder()
    for name in names if folder else ():
        _delete(os.path.join(folder, f"{name}.json"))


def _delete(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def sweep(max_bytes: float | None = None) -> None:
    """Delete what is too old, and the oldest above the limit."""
    folder = _folder()
    if folder is None:
        return
    files = []
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                try:
                    state = entry.stat()
                except OSError:                     # another request has just deleted it
                    continue
                files.append((state.st_mtime, state.st_size, entry.path))
    except OSError:
        return
    now, size = time.time(), 0
    for changed, length, path in sorted(files, reverse=True):
        size += length
        age = now - changed
        if age > (_SWEEP_S if path.endswith(".part") else _max_age_s()) or max_bytes is not None and size > max_bytes:
            _delete(path)


def start() -> None:
    """Delete old pages also when no document comes."""
    def run():
        while True:
            sweep()
            time.sleep(_SWEEP_S)
    if _folder() is not None:
        threading.Thread(target=run, name="shrew-page-store", daemon=True).start()
