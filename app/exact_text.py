"""The text of a text file comes from the file, letter for letter.

The model reads a text, an HTML page or a mail well, but it writes the text again: a tag
such as <tool_call> is a sign of its own tokenizer and is gone, a line of JSON comes
back as four. So its answer only says where a part begins, and gives the title, the
keywords and the kind of the part. The text of all parts is cut from the file.
"""

from __future__ import annotations

import re
from bisect import bisect_right

from .cell_pages import text_page

_WORD = re.compile(r"[^\W_]+")
_HEADING = re.compile(r"\s{0,3}#{1,6}\s")
_UNDERLINE = re.compile(r"\s{0,3}(?:=+|-+)\s*$")
_FENCE = re.compile(r"\s{0,3}(?:```|~~~)")
_GRAM = 6                   # words in a row that show the place
_TRIES = 40                 # words of a part from which the search starts, one after the other


def _words(text: str) -> list[str]:
    return _WORD.findall((text or "").casefold())


def _line_starts(block: str) -> tuple[list[int], list[bool]]:
    """(where each line starts, is the line inside a block of code)."""
    starts, inside, code = [], [], False
    at = 0
    for line in block.split("\n"):
        starts.append(at)
        inside.append(code)
        code ^= bool(_FENCE.match(line))
        at += len(line) + 1
    return starts, inside


def _part_starts(chunks: list[dict], block: str) -> list[int | None]:
    """The line of the block where each part of the answer begins; None if not found."""
    places, starts = [], []
    lines, inside = _line_starts(block)
    pieces, at = [" "], 1
    for number, line in enumerate(block.split("\n")):
        for word in _words(line):
            starts.append(at)
            places.append(number)
            pieces.append(word + " ")
            at += len(word) + 1
    text = "".join(pieces)                      # the words of the block with one blank between them
    rows = block.split("\n")
    found, cursor, last = [], 0, -1
    for chunk in chunks:
        words = _words(f"{chunk.get('title') or ''}\n{chunk.get('content') or ''}")
        line = None
        for k in range(min(len(words), _TRIES)):
            place = text.find(" " + " ".join(words[k:k + _GRAM]) + " ", cursor)
            if place >= 0:
                word = bisect_right(starts, place + 1) - 1
                line = places[word]
                # The next part begins behind this one. The answer can be a little longer.
                end = min(word + max(1, len(words) * 3 // 4), len(starts)) - 1
                cursor = starts[end] - 1 if starts else 0
                break
        while line and line > last + 1 and (_UNDERLINE.match(rows[line - 1]) or _HEADING.match(rows[line - 1]) or not rows[line - 1].strip()):
            line -= 1
        if line is not None and (line <= last or inside[line]):
            line = None
        found.append(line)
        last = line if line is not None else last
    return found


def _without_title(rows: list[str], title: str) -> tuple[str | None, list[str]]:
    """(title, the lines without the heading). A title that the file does not have as a
    heading stays a title, and no line is taken away."""
    first = next((i for i, row in enumerate(rows) if row.strip()), None)
    if first is None or not _words(title) or _words(rows[first]) != _words(title) or _FENCE.match(rows[first]):
        return title, rows
    rest = rows[first + 1:]
    if rest and rest[0].strip() and _UNDERLINE.match(rest[0]):
        rest = rest[1:]
    if not any(row.strip() for row in rest):
        return None, rows
    return re.sub(r"^\s*#{1,6}\s+|\s+#+\s*$", "", rows[first]).strip(), rest


def from_file(data: dict, block: str) -> dict:
    """The page with the text of the file. All lines of the block are in it, in order."""
    chunks = [c for c in data.get("semantic_chunks") or [] if _words(c.get("content")) or _words(c.get("title"))]
    rows, out = block.split("\n"), []
    parts = [(chunk, line) for chunk, line in zip(chunks, _part_starts(chunks, block)) if line is not None]
    if parts and not _words(parts[0][0].get("title")):
        parts[0] = parts[0][0], 0
    before = "\n".join(rows[:parts[0][1]] if parts else rows).strip("\n")
    if before.strip():                      # the model named no part that begins here
        out += text_page(before)["semantic_chunks"]
    headings = {tuple(_words(row)) for row in rows} - {()}
    for n, (chunk, line) in enumerate(parts):
        own = rows[line:parts[n + 1][1] if n + 1 < len(parts) else len(rows)]
        size = len(own)
        title, own = _without_title(own, chunk.get("title"))
        if len(own) == size and tuple(_words(title)) in headings:
            title = None                    # the heading of another place in this block
        out.append({**chunk, "title": title, "content": "\n".join(own).strip("\n")})
    return {**data, "semantic_chunks": out or text_page(block)["semantic_chunks"], "figures": []}
