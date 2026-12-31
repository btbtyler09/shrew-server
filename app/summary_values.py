"""Does each value of a summary stand in the document? The model writes the summary of a page, and now and then a number
in it is wrong ("94%" for "94 million tons"). Such a page is asked again, only to the end of its summary. No sentence is
thrown away, because an alarm can be wrong: a value can stand only in a picture of the page."""
import logging
import os

from .doc_summary import _SummaryCapture
from .generation import get_generation_params
from .structured_page import (STREAM_GUARD_ENABLED, RepetitionGuard, _sampling, build_image_messages, build_text_messages, is_degenerate,
                              page_input_key)
from .values_in_document import NO, check_summary

logger = logging.getLogger(__name__)

TRIES = 2
MOST_TOKENS = 2000                  # the summary stands near the start of an answer
MOST_SECONDS = 30                   # for the first sign of an answer, and for all of it
MOST_CHARS = 3_000_000              # of a document that is searched: about ten seconds
_FIRST_TURN = 10                    # the seeds after it were not used for this page before


def _missing(summary: str, text: str) -> list:
    return [f for f in check_summary(summary, text.replace("~", " ")) if f.answer == NO]


def not_found(summary: str | None, page_text: str, document) -> list[str]:
    """The values that stand neither in the text of the page nor in the document (a function: most pages do not need it)."""
    try:
        missing = _missing(summary, page_text) if summary else []
        if not missing or len(text := document()) > MOST_CHARS:
            return []
        elsewhere = _missing(summary, text)
        return list(dict.fromkeys(f.text for f in missing if any(f.start < e.end and e.start < f.end for e in elsewhere)))
    except Exception:  # noqa: BLE001 - the check is an extra, and the document is complete without it
        logger.exception("the values of a summary could not be checked")
        return []


def new_summary(page_result: dict, model_png: str, client, decode, turn: int) -> str | None:
    """One more answer of the model for this page, only to the end of its summary. A cut answer has no end: None."""
    if not STREAM_GUARD_ENABLED or not hasattr(client, "chat_completion_stream") or page_result["source"] != "model" or page_result.get("fallback"):
        return None
    if page_result.get("block"):
        messages = build_text_messages(page_result["block"], decode.contract)
    elif os.path.exists(model_png):
        messages = build_image_messages(model_png, decode.contract)
    else:
        return None
    params = get_generation_params(client.model, decode.stage)
    temperature, extra = _sampling(params["temperature"], params["extra_params"], decode.try2_temp or 0.4, decode,
                                   page_input_key(messages), _FIRST_TURN + turn)
    capture = _SummaryCapture(RepetitionGuard(attempt="new summary", page_no=page_result["page"]))
    client.chat_completion_stream(messages, max_tokens=MOST_TOKENS, temperature=temperature, extra_params=extra, timeout=MOST_SECONDS,
                                  on_delta=capture, wall_clock_s=MOST_SECONDS)
    value = (capture.value or "").strip()
    return value if value and not is_degenerate(value) else None


def apply(doc: dict, compose, ask, page_text, document, stopped=lambda: False) -> dict:
    """``compose()`` writes doc["doc_summary"] and returns its report. ``ask(page, turn)`` gives a new summary of the page or None."""
    pages = {p["page"]: p for p in doc.get("pages") or [] if p.get("ok")}
    looked, asked = set(), []
    while True:
        report = compose()
        single = report.get("status") == "single_page"
        used = list(pages) if single else report.get("pages_used", []) if report.get("mode_used") == "deterministic" else []
        if not (new := [n for n in used if n not in looked]):
            break
        for n in new:           # another page can come in when a new summary is shorter
            looked.add(n)
            if not not_found(pages[n]["page_summary"], page_text(n), document):
                continue
            for turn in range(TRIES):
                if ask is None or stopped():
                    break
                try:
                    other = ask(n, turn)
                except Exception as e:  # noqa: BLE001 - the model server is away: the summary that is there stays
                    logger.warning("no new summary for page %d: %s", n, type(e).__name__)
                    ask = None
                    break
                asked += [n] * (n not in asked)
                if other and not not_found(other, page_text(n), document):
                    pages[n]["page_summary"] = other
                    if single:
                        doc["doc_summary"] = other
                    break
    if asked:
        report["pages_asked_again"] = asked
    if missing := not_found(doc.get("doc_summary"), "\n".join(map(page_text, used)), document):
        report["values_not_found"] = missing
        logger.info("%d value(s) of the summary do not stand in the text of the document", len(missing))
    return report
