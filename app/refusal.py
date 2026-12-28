"""What a caller reads when a document is refused, or when a part of it fails."""
import logging

logger = logging.getLogger("shrew.refusal")

UNEXPECTED = "The document was not converted because of an error in the server. The log of the server has the cause."


class Refusal(RuntimeError, ValueError):
    """Its text is written for the caller: no path, no name of a file, no text of another program.
    The text of any other exception is for the log only."""


def sentence(e: BaseException) -> str:
    return str(e) if isinstance(e, Refusal) else UNEXPECTED


def cause(e: BaseException) -> str:
    """The kind of an error, for an answer that goes on without this part. Its text can have addresses and paths."""
    code = getattr(getattr(e, "response", None), "status_code", None)
    logger.warning("%s: %s", type(e).__name__, e)
    return f"{type(e).__name__} {code}" if code else type(e).__name__
