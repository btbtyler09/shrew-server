"""Titles that stand in the document, and titles that the model made up.

The model gives each chunk a title. It stands as a heading in the markdown, also
when the page has no such line, and a reader takes it as text of the document.
"""

from __future__ import annotations

import unicodedata

from .fidelity import edit_distance
from .lookalike import tokens

DOCUMENT, MODEL, NOT_CHECKED, ADDED = "document", "model", "not_checked", "added"


def _words(text: str) -> list[str]:
    return [t.casefold() for t, _, _ in tokens(unicodedata.normalize("NFKC", text or ""))]


def _same(read: list[str], true: list[str]) -> bool:
    """The same words; in a title of three or more, one can have a reading error."""
    wrong = [(a, b) for a, b in zip(read, true) if a != b]
    return not wrong or (len(read) >= 3 and len(wrong) == 1 and len(wrong[0][0]) >= 4
                         and edit_distance(*wrong[0]) <= 1 and wrong[0][0].isalpha())


def _stands(words: list[str], page_words: list[str]) -> bool:
    size = len(words)
    return any(_same(words, page_words[i:i + size]) for i in range(len(page_words) - size + 1))


def source_of(title: str, page_words: list[str]) -> str:
    words = _words(title)
    if _stands(words, page_words):
        return DOCUMENT
    # The page can have other spaces than the model: "S ummary".
    return DOCUMENT if len("".join(words)) >= 8 and "".join(words) in "".join(page_words) else MODEL


def mark(data: dict, lines: list[dict], complete: bool) -> None:
    """Set ``title_source`` for each chunk of a page. ``lines``: the text of the page in
    the file. ``complete``: it is all of the text. When a picture covers the page, a title
    can be in the picture, and nobody can say that the model made it."""
    page_words = [w for line in lines or [] if line["kind"] not in ("hidden", "white") for w in _words(line["text"])]
    for chunk in data.get("semantic_chunks") or []:
        if (chunk.get("title") or "").strip():
            source = source_of(chunk["title"], page_words)
            chunk["title_source"] = NOT_CHECKED if source == MODEL and not (complete and page_words) else source
            # Its text begins directly below it in the file, so it is the heading of this text.
            begin = _words(chunk.get("content") or "")[:5]
            chunk["title_above"] = source == DOCUMENT and bool(begin) and _stands(_words(chunk["title"]) + begin, page_words)


def report(chunks: list[dict]) -> dict:
    """What a reader of the markdown needs: there, all titles are headings."""
    return {"not_in_document": [{"page": c["page"], "title": c["title"]} for c in chunks if c.get("title_source") == MODEL],
            "not_checked_pages": sorted({c["page"] for c in chunks if c.get("title_source") == NOT_CHECKED})}
