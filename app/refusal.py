"""What a caller reads when a document is refused, or when a part of it fails."""
import errno
import logging
from contextlib import contextmanager

logger = logging.getLogger("shrew.refusal")

UNEXPECTED = "The document was not converted because of an error in the server. The log of the server has the cause."


# The word for the caller, and its HTTP code. The list is closed: the clients know these words.
# 4xx: the same file with the same settings fails again. 5xx: a new try can help.
# 413 is only for the number of bytes that are sent (`code`), because a proxy gives it too.
CODES = {
    "file_too_large": 422, "memory_limit": 422, "time_limit": 422, "not_readable": 422, "password": 422,
    "rights_protected": 422, "certificate": 422, "wrong_pages": 422, "no_text": 422, "model_empty_answers": 422,
    "timed_out": 500, "crashed": 500, "model_backend_unavailable": 503, "not_ready": 503, "scratch_full": 507,
}


class Refusal(RuntimeError, ValueError):
    """Its text is written for the caller: no path, no name of a file, no text of another program.
    The text of any other exception is for the log only."""
    reason: str | None = None

    def __init__(self, text: str, reason: str | None = None, code: int | None = None):
        super().__init__(text)
        self.reason = reason or self.reason
        self.code = code or (CODES[self.reason] if self.reason else 500)


PASSWORD = "The file has a password, so it was not converted. Remove the password, then send the file again."
RIGHTS_PROTECTED = ("The file is locked for certain people by its organization. "
                    "Ask its owner for a copy without this protection.")
CERTIFICATE = ("The file is locked for named people with a digital certificate. "
               "Ask one of them for a copy without this protection.")


def body(text: str, reason: str | None = None) -> dict:
    """The answer for a refusal. Some callers read `error` and others `detail`."""
    return {"error": text, "detail": text, **({"reason": reason} if reason else {})}


def check_page_range(page_range: tuple[int, int] | None, pages: int) -> None:
    """A range that ends after the last page is good: agents send 1 to their limit for each file."""
    if page_range and pages and not page_range[0] <= min(page_range[1], pages):
        raise Refusal(f"Page range {page_range[0]}-{page_range[1]} is outside the document, which has {pages} pages. "
                      "Enter pages that the document has.", "wrong_pages")


@contextmanager
def the_file_is_the_cause(text: str):
    """For a step that only takes the bytes of a file apart: a damaged file can raise any error there. An error of the
    machine has a number, or is a MemoryError. Number 22: a damaged table names a place that no file has."""
    try:
        yield
    except (Refusal, MemoryError):
        raise
    except Exception as e:
        if getattr(e, "errno", None) not in (None, 0, errno.EINVAL):
            raise
        raise Refusal(text, "not_readable") from e


def sentence(e: BaseException) -> str:
    return str(e) if isinstance(e, Refusal) else UNEXPECTED


def cause(e: BaseException) -> str:
    """The kind of an error, for an answer that goes on without this part. Its text can have addresses and paths."""
    code = getattr(getattr(e, "response", None), "status_code", None)
    logger.warning("%s: %s", type(e).__name__, e)
    return f"{type(e).__name__} {code}" if code else type(e).__name__
