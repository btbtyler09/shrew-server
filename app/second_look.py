"""Before a document ends, its lost pages are asked for once more, when the model server is there again.

A page that breaks the model server must not do it again and again, and must not cost the other pages. Two kinds of
lost pages: when the connection was refused, or a gateway said 503 or 504, the model did not work on the page. These go
first, one alone and then the rest at once. When the connection broke, or a gateway said 502, this page or one that was
read beside it can be the cause. These go last, one at a time: the one that breaks the server again stays lost.
"""
import re
import time
from concurrent.futures import ThreadPoolExecutor

WAIT_S = 60.0       # all waiting for the model server in one document, without the reading of the pages that get an answer
LOOK_S = 2.0
PAUSE_S = 5.0       # after a gateway said that it has no model server now


def retry_after(e: BaseException) -> float | None:
    """The seconds that the answer asks us to wait."""
    said = getattr(getattr(e, "response", None), "headers", {}).get("Retry-After") or ""
    return float(said) if re.fullmatch(r"\d{1,6}(\.\d+)?", said) else None


def is_lost(pr: dict) -> bool:
    """No answer, because the connection failed. Not a page that took too long, or that the model server refuses."""
    return pr["status"] == "transport_error" and not pr.get("too_slow") and not re.search(r"Timeout| 4\d\d$", pr.get("error") or "")


def look(lost: list[dict], ask, is_there, workers: int, save, sign, wait, stopped) -> None:
    """``ask(page number)`` reads a page, ``save`` takes each new answer. ``sign(pages left)`` is called every
    LOOK_S seconds of waiting, ``wait(seconds)`` ends early when the document is ``stopped()``."""
    refused, suspects = [pr["page"] for pr in lost if pr.get("unreached")], [pr["page"] for pr in lost if not pr.get("unreached")]
    left, alone = WAIT_S, True

    def pause(seconds: float) -> None:
        nonlocal left
        while seconds > 0 and left > 0 and not stopped():
            sign(len(refused) + len(suspects))
            start = time.monotonic()
            wait(min(LOOK_S, seconds, left))
            seconds -= time.monotonic() - start
            left -= time.monotonic() - start

    now = time.monotonic()
    pause(max((pr["lost_at"] + pr["retry_after"] - now for pr in lost if pr.get("retry_after")), default=0))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        while refused or suspects:
            sign(len(refused) + len(suspects))
            start = time.monotonic()
            there = is_there()
            left -= time.monotonic() - start
            if not there and left > 0:
                pause(LOOK_S)
            if stopped() or not there and left <= 0:
                return
            if not there:
                continue
            source = refused or suspects
            group = source[:1] if alone or source is suspects else source[:]
            del source[:len(group)]
            broke, unreached, start = False, [], time.monotonic()
            for page, new in zip(group, pool.map(ask, group)):
                if stopped():
                    return
                if not is_lost(new):
                    save(new)
                    continue
                broke = True
                if new.get("unreached"):
                    refused.append(page)
                    unreached.append(max(LOOK_S, new.get("retry_after") or PAUSE_S))
                elif len(group) > 1:
                    suspects.append(page)
            alone = broke
            left -= (time.monotonic() - start) * broke
            if broke and left <= 0:         # this was the last question
                return
            pause(max(unreached, default=0))
            left -= broke and not unreached     # a page that breaks the server costs time too: this must end
