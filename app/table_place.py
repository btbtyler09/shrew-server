"""Where a table stands in the text of its page.

The model gives the tables of a page apart from the text, each with its box. The
file's own lines have a place too. So the line above and the line below the table
are known. Only when these two stand next to each other in the answer, once, the
table is put between them. Else it stays at the end of the page: no guess.
"""
from __future__ import annotations

import re

from .coverage import words

_NEAR = 3           # the box of the model is not exact: thousandths of the page
_EDGE = 40          # so near to the box a line can still be a row of the table


def _box(item: dict) -> tuple[float, float, float, float] | None:
    try:
        xs, ys = zip(*item["bbox"])
        return min(xs), min(ys), max(xs), max(ys)
    except (KeyError, TypeError, ValueError):
        return None


def mark(data: dict, lines: list[dict]) -> None:
    """Give each table of the page ``between``: the words of the line above (None: there is no
    line above) and of the line below it. ``lines``: the file's own lines (see rasterizer)."""
    tables = [t for t in data.get("tables") or [] if t.get("html")]
    for table in tables:
        table.pop("between", None)      # it never comes from the model
    if not tables:
        return
    items = [*tables, *(data.get("figures") or [])]
    boxes = [box for item in items if (box := _box(item))]
    captions = [w for item in items if (w := words(item.get("caption") or ""))]
    written = {tuple(words(line)) for chunk in data.get("semantic_chunks") or []
               for text in (chunk.get("title"), chunk.get("content")) for line in (text or "").split("\n")}
    seen = [(line["at"], w, line.get("kind")) for line in lines
            if line.get("at") and line.get("kind") != "hidden" and (w := words(line["text"]))]

    for table in tables:
        box = _box(table)
        if not box:
            continue
        cells, above, below, unsure = set(words(table["html"])), [], [], []
        for at, w, kind in seen:
            if min(at[0], at[2]) >= box[2] or max(at[0], at[2]) <= box[0]:
                continue                                    # in another column
            x, y = (at[0] + at[2]) / 2, (at[1] + at[3]) / 2
            is_text = tuple(w) in written
            if box[1] - _NEAR <= y <= box[3] + _NEAR:
                if is_text:                                 # a heading inside of a box that is too large
                    unsure.append(y)
            elif kind == "white" or kind == "margin":
                # White letters on a coloured band can be the heading of the table. A running
                # header is not, unless the answer has it as text.
                if kind == "white" or is_text:
                    unsure.append(y)
            elif not is_text and (w in captions or cells.issuperset(w) and min(abs(y - box[1]), abs(y - box[3])) < _EDGE
                                  or any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in boxes)):
                continue                                    # a caption, a row of the table, a word in a figure
            else:
                (above if y < box[1] else below).append((y, w))
        if not below:
            continue
        last, first = max(above, default=(0, None), key=lambda x: x[0]), min(below, key=lambda x: x[0])
        if not any(last[0] < y < first[0] for y in unsure):
            table["between"] = (last[1], first[1])


def put(parts: list[tuple[str, bool]], tables: list[tuple[str, tuple | None]]) -> list[str]:
    """The parts of the page with the tables in them. ``parts``: (text, True when it is text of
    the page, False for a title of a chunk or a picture). ``tables``: (text of the table, between)."""
    pieces: list[list] = []         # [text, words or None, what stands before it when it is put together]
    for text, is_text in parts:
        if not is_text:
            pieces.append([text, None, "\n\n"])
            continue
        gap = "\n\n"
        for piece in re.split(r"(\n+)", text):
            if piece.strip("\n"):
                pieces.append([piece, words(piece), gap])
            elif piece:
                gap = piece
    code = any(is_text and "```" in text for text, is_text in parts)
    said = [i for i, piece in enumerate(pieces) if piece[1] is not None]
    formula, inside, dollars = set(), False, False      # the pieces after which a formula is still open
    for i in said:
        text = pieces[i][0]
        inside = text.rfind("\\[") > text.rfind("\\]") or inside and "\\]" not in text
        if text.count("$$") % 2:
            dollars = not dollars
        if inside or dollars:
            formula.add(i)
    after: dict[int, list[str]] = {}
    last: list[str] = []
    for text, between in tables:
        spots = []
        if between and not code:
            above, below = between
            for i, j in zip([None, *said], said):
                before = [] if i is None else pieces[i][1]
                if i not in formula and pieces[j][1][:len(below)] == below and (before[-len(above):] == above if above else i is None):
                    spots.append(-1 if i is None else i)
        if len(spots) == 1:
            after.setdefault(spots[0], []).append(text)
        else:
            last.append(text)
    if not after:
        return [*(text for text, _ in parts), *last]
    out = "\n\n".join(after.get(-1, []))
    for i, (text, _, gap) in enumerate(pieces):
        if out:
            out += "\n\n" if i - 1 in after or i == 0 else gap
        out += text
        for table in after.get(i, []):
            out += f"\n\n{table}"
    return [t for t in [out, *last] if t]
