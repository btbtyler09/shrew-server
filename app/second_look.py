"""Before a document ends, its lost pages are asked for once more, when the model server is there again.

A page that breaks the model server must not do it again and again, and must not cost the other pages. Two kinds of
lost pages: when the connection was refused, the model never saw the page. These go first, one alone and then the rest
at once. When the connection broke, this page or one that was read beside it can be the cause. These go last, one at a
time: the one that breaks the server again stays lost.
"""
import re
import time
from concurrent.futures import ThreadPoolExecutor

WAIT_S = 60.0       # all waiting for the model server in one document, without the reading
LOOK_S = 2.0


def is_lost(pr: dict) -> bool:
    """No answer, because the connection failed. Not a page that took too long, or that the model server refuses."""
    return pr["status"] == "transport_error" and not re.search(r"Timeout| 4\d\d$", pr.get("error") or "")


def look(lost: list[dict], ask, is_there, workers: int, save, sign, wait, stopped) -> None:
    """``ask(page number)`` reads a page, ``save`` takes each new answer. ``sign(pages left)`` is called at least at
    each question for the server, ``wait(seconds)`` ends early when the document is ``stopped()``."""
    refused, suspects = [pr["page"] for pr in lost if pr.get("unreached")], [pr["page"] for pr in lost if not pr.get("unreached")]
    left, alone = WAIT_S, True
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        while refused or suspects:
            while True:
                sign(len(refused) + len(suspects))
                start = time.monotonic()
                there = is_there()
                if not there and not stopped():
                    wait(min(LOOK_S, max(0.0, left)))
                if stopped():
                    return
                if there:
                    break
                left -= time.monotonic() - start
                if left <= 0:
                    return
            source = refused or suspects
            group = source[:1] if alone or source is suspects else source[:]
            del source[:len(group)]
            broke = False
            for page, new in zip(group, pool.map(ask, group)):
                if stopped():
                    return
                if not is_lost(new):
                    save(new)
                    continue
                broke = True
                if new.get("unreached"):
                    refused.append(page)
                elif len(group) > 1:
                    suspects.append(page)
            alone = broke
            left -= broke           # a server that says it is there and gives no answer: this must end too
            if left <= 0:
                return
