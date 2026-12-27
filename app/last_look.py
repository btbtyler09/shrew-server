"""A last look before the answer: is all text of the pages in the finished document?

The file's own text is compared with each page before the pages are joined. The steps
after that (tables and paragraphs over a page break, headings, LaTeX marks) must not
lose a word. Here the words of the page results are counted against the document, so
this look also works for a scan, which has no text of its own.
"""
from __future__ import annotations

import html
import re
from collections import Counter

from .assembly import cut_word
from .coverage import page_text, words

_ROW = re.compile(r"<tr\b.*?</tr\s*>", re.I | re.S)
_CELL_END = re.compile(r"</t[dh]\s*>", re.I)
_TAG = re.compile(r"</?[A-Za-z][^<>]{0,1000}>")
# A caption that stands there again has only these words more.
_AGAIN = frozenset({"continued", "cont", "d", "concluded", "table", "sheet", "page", "of"})


def _row_text(row: str) -> str:
    cells = (" ".join(html.unescape(_TAG.sub(" ", cell)).split()) for cell in _CELL_END.split(row))
    return " | ".join(cell for cell in cells if cell)


def _rows(table: dict) -> list[str]:
    source = table.get("html") or ""
    return [_row_text(row) for row in _ROW.findall(source)] or [_row_text(source)]


def _is_a_line(chunk: dict) -> bool:
    title = words(chunk.get("title") or "")
    return any(words(line) == title for line in (chunk.get("content") or "").splitlines())


def _without_own_titles(data: dict) -> dict:
    """The model gives a title to a part that has none: such a title is no text of the document.
    A title that the text of its part has as a line too counts once."""
    chunks = [chunk if chunk.get("title_source") == "document" and not _is_a_line(chunk) else {**chunk, "title": None}
              for chunk in data.get("semantic_chunks") or []]
    return {**data, "semantic_chunks": chunks}


def _pieces(data: dict):
    """The text of a page or of the document in pieces: paragraphs, table rows, captions."""
    for chunk in data.get("semantic_chunks") or []:
        yield from (chunk.get("title") or "").splitlines()
        yield from (chunk.get("content") or "").splitlines()
    for table in data.get("tables") or []:
        yield table.get("caption") or ""
        yield from _rows(table)
    for figure in data.get("figures") or []:
        yield figure.get("caption") or ""


def _repeated(data: dict, page: int, joined: dict[int, dict]) -> Counter:
    """The head and the caption that a joined table has only once, on purpose."""
    whole, tables = joined.get(page), data.get("tables") or []
    allowed: Counter = Counter()
    if whole is None or not tables:
        return allowed
    for mine, first in zip(_rows(tables[0]), _rows(whole)):
        if words(mine) != words(first):
            break
        allowed[tuple(words(mine))] += 1
    caption = words(tables[0].get("caption") or "")
    if set(caption) <= _AGAIN | set(words(whole.get("caption") or "")):
        allowed[tuple(caption)] += 1
    return allowed


def _open_titles(page_results: list[dict], doc: dict) -> list[dict]:
    """The titles of a scan ("not_checked") that the document does not have on their page.
    Nobody knows if such a title is on the page or made up by the model: "sure" is False."""
    found = []
    for pr in page_results:
        titles = [c["title"] for c in ((pr.get("data") or {}).get("semantic_chunks") or [] if pr.get("ok") else [])
                  if c.get("title") and c.get("title_source") == "not_checked"]
        if not titles:
            continue
        here = [c for c in doc["chunks"] if pr["page"] in (c.get("pages") or [c.get("page")])]
        text = f" {' '.join(words(page_text({'semantic_chunks': here, 'tables': doc['tables'], 'figures': doc['figures']})))} "
        heads = [set(words(c.get("title") or "")) for c in here]
        for title in titles:
            key = words(title)
            rest = set(key) - _AGAIN
            if key and f" {' '.join(key)} " not in text and not any(rest and rest <= head for head in heads):
                found.append({"page": pr["page"], "text": title.strip(), "sure": False})
    return found


def lost(page_results: list[dict], doc: dict, dropped=()) -> list[dict]:
    """[{"page", "text"}] for each piece of a page that the document does not have.
    ``dropped``: captions of figures that a step took out and named in its own report.
    "sure": False stands on a title of a scan, which is named only."""
    return _lost_text(page_results, doc, dropped) + _open_titles(page_results, doc)


def _whole_words(pages: list[tuple[int, dict]], chunks: list[dict], have: Counter) -> None:
    """In place: "compo-" at the end of a page and "nent" on the next one are one word,
    when the two pages are joined there and the joined text has it as one word."""
    joined = {pair: chunk.get("content") or "" for chunk in chunks
              for pair in zip(chunk.get("pages") or [], (chunk.get("pages") or [])[1:])}
    for (n, first), (m, second) in zip(pages, pages[1:]):
        if (n, m) not in joined or not first["semantic_chunks"] or not second["semantic_chunks"]:
            continue
        end, start = first["semantic_chunks"][-1], second["semantic_chunks"][0]
        before, after = (end.get("content") or "").rstrip(), (start.get("content") or "").lstrip()
        halves = cut_word(before, after)
        if halves and "-".join(halves) not in joined[n, m] and have[words("".join(halves))[0]] > 0:
            first["semantic_chunks"][-1] = {**end, "content": before[:-1] + halves[1]}
            second["semantic_chunks"][0] = {**start, "content": after[len(halves[1]):]}


def _lost_text(page_results: list[dict], doc: dict, dropped) -> list[dict]:
    finished = _without_own_titles({"semantic_chunks": doc["chunks"], "tables": doc["tables"], "figures": doc["figures"]})
    pages = [(pr["page"], _without_own_titles(pr["data"])) for pr in page_results if pr.get("ok") and pr.get("data")]
    have = Counter(words(page_text(finished)))
    have.update(word for caption in dropped for word in words(caption or ""))
    _whole_words(pages, doc["chunks"], have)
    need: Counter = Counter()
    for _, data in pages:
        need.update(words(page_text(data)))
    if not need - have:
        return []

    joined = {n: table for table in doc["tables"] for n in table.get("pages", [])[1:]}
    whole = Counter(tuple(words(piece)) for piece in _pieces(finished))
    open_pieces = []
    for page, data in pages:
        allowed = _repeated(data, page, joined)
        for piece in _pieces(data):
            key = tuple(words(piece))
            if not key:
                continue
            if allowed[key] > 0:                    # first of all: it must not take the place of another head
                allowed[key] -= 1
            elif whole[key] > 0:
                whole[key] -= 1
                have.subtract(key)
            else:
                open_pieces.append((page, piece, key))
    found = []
    for page, piece, key in open_pieces:   # joined over a page break, or lost
        count = Counter(key)
        if all(have[word] >= n for word, n in count.items()):
            have.subtract(count)
        else:
            found.append({"page": page, "text": piece.strip()})
    return found
