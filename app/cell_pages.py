"""Pages of the structured answer, built straight from cells.

A workbook or a CSV is already exact text. Asking the model to write it again
can only lose something: on a wide number table the model repeats itself, the
page fails, and its cells are gone. So the tables are built here, without a
model call. One page is a block of whole rows of one sheet.

The result has the shape of the model's per-page output, so assembly, markdown
and structured.json treat these pages like any other.
"""
from __future__ import annotations

import html
import re

from .spreadsheet_extract import Sheet, cut_text, hidden_text, markdown_table

# Characters of cell text on one page. Rows are never split: a single row over
# this size is a page of its own.
PAGE_MAX_CHARS = 11000
MAX_HEADING_ROWS = 3
_COLUMN_NAMES_MAX_CHARS = 1000
_CAPTION_MAX_CHARS = 300        # on each page of a table; the full name stands once in the text

# The extract that the model reads for the summary and the metadata.
DIGEST_MAX_CHARS = 6000
_DIGEST_ROWS, _DIGEST_COLS, _DIGEST_CELL_CHARS = 8, 10, 60

_EMPTY_METADATA = {"title": None, "authors": [], "organization": None, "year": None, "doc_type": None}


def sheet_label(sheet: Sheet) -> str | None:
    if sheet.name is None:
        return None
    return f"Sheet: {sheet.name}" + (" (hidden)" if sheet.hidden else "")


def heading_rows(rows: list[list[str]]) -> int:
    """How many rows at the top are the heading: the title rows above the first
    row with two different values, and that row."""
    for i, row in enumerate(rows[:MAX_HEADING_ROWS]):
        if len({c for c in row if c}) > 1:
            return i + 1
    return 1


def table_html(rows: list[list[str]], heading: int, caption: str | None) -> str:
    out = ["<table>"]
    if caption:
        out.append(f"<caption>{html.escape(caption, quote=False)}</caption>")
    for i, row in enumerate(rows):
        tag = "th" if i < heading else "td"
        out.append("<tr>" + "".join(f"<{tag}>{html.escape(c.strip(), quote=False)}</{tag}>" for c in row) + "</tr>")
    out.append("</table>")
    return "".join(out)


def _size(row: list[str]) -> int:
    return sum(len(c) + 3 for c in row)


def _row_blocks(rows: list[list[str]], heading: int) -> list[tuple[int, list[list[str]]]]:
    """Cut the rows into blocks of page size: (index of the first row, rows).
    The heading rows are not in the blocks after the first one."""
    room = PAGE_MAX_CHARS - min(sum(map(_size, rows[:heading])), PAGE_MAX_CHARS // 2)
    blocks, start, used = [], 0, 0
    for i, row in enumerate(rows):
        limit = PAGE_MAX_CHARS if start == 0 else room
        if i > start and used + _size(row) > limit:
            blocks.append((start, rows[start:i]))
            start, used = i, 0
        used += _size(row)
    return blocks + [(start, rows[start:])]


def _table_pages(rows, caption, group) -> list[dict]:
    """One page for each block of rows, each with one table. The heading is
    repeated on every page, unless it would take half of the page."""
    if caption and len(caption) > _CAPTION_MAX_CHARS:
        caption = caption[:_CAPTION_MAX_CHARS] + "…"
    heading = heading_rows(rows)
    top = rows[:heading]
    repeat = sum(map(_size, top)) <= PAGE_MAX_CHARS // 2
    pages = []
    for start, block in _row_blocks(rows, heading):
        shown = block if start == 0 else (top + block if repeat else block)
        heads = heading if start == 0 or repeat else 0
        pages.append(_page(tables=[{
            "bbox": None, "caption": caption, "description": None,
            "html": table_html(shown, min(heads, len(shown)), caption), "group": group,
        }], summary=f"{caption or 'Table'}, rows {start + 1} to {start + len(block)} of {len(rows)}."))
    return pages


def _page(chunks=(), tables=(), summary=None) -> dict:
    return {"metadata": dict(_EMPTY_METADATA), "summary": summary,
            "semantic_chunks": list(chunks), "figures": [], "tables": list(tables)}


def _chunk(title, content, section_type="table_text") -> dict:
    return {"title": title, "title_source": "added", "content": content, "keywords": [], "section_type": section_type}


def text_page(text: str) -> dict:
    """A page that is the text of the file itself, unchanged."""
    return _page(chunks=[_chunk(None, text, "other")])


def _overview(sheet: Sheet) -> str:
    """What the sheet holds, in one short text for the search."""
    label = sheet_label(sheet) or "Table"
    if not sheet.rows:
        return f"{label}. " + ("Only charts." if sheet.charts else "No cell has a value.")
    text = f"{label}. {len(sheet.rows)} rows and {len(sheet.rows[0])} columns with a value."
    names = list(dict.fromkeys(c.strip() for c in sheet.rows[heading_rows(sheet.rows) - 1] if c.strip()))
    shown, used = [], 0
    for name in names:
        used += len(name) + 2
        if used > _COLUMN_NAMES_MAX_CHARS:
            break
        shown.append(name)
    if shown:
        more = f" and {len(names) - len(shown)} more" if len(shown) < len(names) else ""
        text += f" Columns: {', '.join(shown)}{more}."
    hidden = hidden_text(sheet)
    return f"{text} {hidden}" if hidden else text


_TABLE_LINE = re.compile(r"^\|.*\|$")


def _chart_pages(chart: str, group: str) -> list[dict]:
    """Pages of one chart: its heading and notes as text, its data as tables."""
    lines = chart.split("\n")
    title = lines[0].lstrip("# ").strip()
    text, tables, rows = [], [], []
    for line in lines[1:] + [""]:
        if _TABLE_LINE.match(line):
            rows.append([c.replace("\\|", "|").strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]])
            continue
        if rows:
            tables.append([rows[0], *rows[2:]])       # without the line of dashes
            rows = []
        if line.strip():
            text.append(line.strip())
    pages = [p for i, t in enumerate(tables) for p in _table_pages(t, title, f"{group}_{i}")] or [_page(summary=title)]
    pages[0]["semantic_chunks"].append(_chunk(title, "\n".join([f"{title}.", *text]), "stat_box"))
    return pages


def build_pages(sheets: list[Sheet]) -> tuple[list[dict], list[dict]]:
    """(page data in page order, one report record for each sheet)."""
    pages: list[dict] = []
    report = []
    for n, sheet in enumerate(sheets):
        label = sheet_label(sheet)
        own = _table_pages(sheet.rows, label, f"s{n}") if sheet.rows else [_page(summary=_overview(sheet))]
        own[0]["semantic_chunks"].append(_chunk(label, _overview(sheet)))
        for text in cut_text(sheet):        # before the table: who reads only the start must know it
            own[0]["semantic_chunks"].append(_chunk(None, text))
        if sheet.notes:
            own[-1]["semantic_chunks"].append(_chunk(
                f"Cell notes of {label}" if label else "Cell notes", "\n".join(f"- {t}" for t in sheet.notes)))
        if sheet.texts:
            own[-1]["semantic_chunks"].append(_chunk(
                f"Text boxes of {label}" if label else "Text boxes", "\n\n".join(sheet.texts)))
        for i, chart in enumerate(sheet.charts):
            own += _chart_pages(chart, f"s{n}_c{i}")
        report.append({
            "name": sheet.name, "hidden": sheet.hidden, "rows": len(sheet.rows),
            "columns": len(sheet.rows[0]) if sheet.rows else 0,
            "hidden_rows": sheet.hidden_rows, "hidden_columns": sheet.hidden_columns,
            "pages": [len(pages) + 1, len(pages) + len(own)],
        })
        pages += own
    return pages, report


def content_cut(sheets: list[Sheet]) -> list[dict]:
    return [{"sheet": s.name, **c} for s in sheets for c in s.cut]


def digest(sheets: list[Sheet]) -> str:
    """A short extract of all sheets: names, sizes and the first rows."""
    parts, left = [], DIGEST_MAX_CHARS
    for i, sheet in enumerate(sheets):
        share = left // (len(sheets) - i)
        head = f"## {sheet_label(sheet) or 'Table'} ({len(sheet.rows)} rows)"
        rows = [[c.strip()[:_DIGEST_CELL_CHARS] for c in row[:_DIGEST_COLS]] for row in sheet.rows[:_DIGEST_ROWS]]
        while rows and len(head) + 2 + len(markdown_table(rows)) > share:
            rows.pop()
        part = f"{head}\n\n{markdown_table(rows)}".strip()
        if len(part) > left:
            break
        parts.append(part)
        left -= len(part) + 2
    return "\n\n".join(parts)


def sheet_list(sheets: list[Sheet]) -> str:
    """The text in place of a summary when the model gave none. It says so."""
    if len(sheets) == 1 and sheets[0].name is None:
        return f"No summary was made. {_overview(sheets[0])}"
    names = [f"{s.name}{' (hidden)' if s.hidden else ''}: {len(s.rows)} rows" for s in sheets]
    return f"No summary was made. List of the sheets: {'; '.join(names)}."
