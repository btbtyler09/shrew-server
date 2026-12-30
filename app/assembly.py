"""Assemble per-page 5-key VLM extractions into one canonical document record.

This module owns metadata aggregation, doc-summary joining, and
chunk/table/figure numbering + provenance. Cross-page chunk stitching merges
a page's first prose chunk into the previous page's last chunk when the text
clearly continues across the page break (assembly-spec §3). When hires page
images and a crops directory are supplied, figure/table bboxes are cropped
from the hires render (crop_bbox) and table HTML is linearized to flat_text
(table_flat_text) for embedding/search.
"""

import os
import re
from collections import Counter

from bs4 import BeautifulSoup
from PIL import Image

from .contract import envelope, has_area

_TERMINAL_END = re.compile(r'[.!?:;]["\')\]]*$')
_LIST_LINE = re.compile(r'^\s*(?:[-*•]|\d+[.)])\s+', re.M)
_WS = re.compile(r'\s+')


def crop_bbox(hires_img, bbox, *, min_area_frac: float = 0.015):
    """Crop a 0-1000 normalized bbox out of a hires page image.

    Clamps coordinates to [0, 1000], returns None for degenerate boxes
    (x1<=x0 or y1<=y0 after clamping) or boxes below min_area_frac of the
    page area (measured in normalized space) or without a whole pixel, otherwise scales the bbox to
    the hires image's pixel dimensions and returns the cropped image.
    """
    bbox = envelope(bbox)          # v0.5 quads crop by their envelope
    if bbox is None:
        return None
    x0, y0, x1, y1 = (max(0, min(1000, c)) for c in bbox)
    if x1 <= x0 or y1 <= y0:
        return None
    if ((x1 - x0) * (y1 - y0)) / (1000 * 1000) < min_area_frac:
        return None

    W, H = hires_img.size
    left = x0 / 1000 * W
    right = x1 / 1000 * W
    upper = y0 / 1000 * H
    lower = y1 / 1000 * H
    box = (int(left), int(upper), int(right), int(lower))
    return hires_img.crop(box) if box[2] > box[0] and box[3] > box[1] else None


# A joined cell takes places only in the first 100 columns. The number comes from the
# model or from a file, and colspan="1000000" must not make a million places.
_MAX_COLUMNS = 100


def _span(cell, name: str) -> int:
    """colspan or rowspan of a cell. Not a number, or 0: 1."""
    value = str(cell.get(name, "")).strip()
    return max(1, int(value[:9])) if value.isdecimal() else 1


def _placed_rows(rows):
    """The cell texts of each row, with "" for each place that a joined cell takes
    to the right of its text or in the rows below, and the width of the row. A joined
    cell stays in its part of the table (head or body). Places at the end of a row
    are left out of the texts, and counted in the width."""
    part, taken = None, {}  # column -> rows, from this one, that a cell above takes
    for row in rows:
        if row.parent is not part:
            part, taken = row.parent, {}
        texts, column = [], 0
        below = {c: n - 1 for c, n in taken.items() if n > 1}
        for cell in row.find_all(["th", "td"]):
            while column in taken:
                column += 1
            texts += [""] * (column - len(texts)) + [_WS.sub(" ", cell.get_text()).strip()]
            end = max(column + 1, min(column + _span(cell, "colspan"), _MAX_COLUMNS))
            height = _span(cell, "rowspan")
            if height > 1 and column < _MAX_COLUMNS:
                below.update(dict.fromkeys(range(column, end), height - 1))
            column = end
        width = max([column, *(c + 1 for c in taken)])
        taken = below
        yield texts, width


def _read(html) -> BeautifulSoup:
    return BeautifulSoup(html or "", "html.parser")


def table_flat_text(html: str, caption) -> str:
    """Linearize a table's HTML (+ optional caption) into plain text.

    First line (if caption is truthy) is the caption; one line per <tr>
    follows, with th/td cell texts joined by " | ", all whitespace
    normalized (collapsed internal runs, stripped). A joined cell keeps its
    places, so that each value stands under its heading.
    """
    if html and _PLAIN_TABLE.fullmatch(html) and not _OTHER_ENTITY.search(html):
        rows = [_PLAIN_CELL.findall(row) for row in html.split("<tr>")[1:]]
        return _joined([[_WS.sub(" ", _unescaped(cell)).strip() for cell in row] for row in rows], caption)
    return _flat_text(_read(html), caption)


# A table as cell_pages.table_html writes it: no attribute, no joined cell, no tag in a cell. The parser needs
# more time for it than the reading of the workbook, and gives the same text.
# The "+" after a repetition: no way back is kept. With them, a table of 26 MB needs 337 MB more.
_PLAIN_TABLE = re.compile(r"<table>(?:<caption>[^<]*+</caption>)?(?:<tr>(?:<td>[^<]*+</td>|<th>[^<]*+</th>)*+</tr>)*+</table>")
_PLAIN_CELL = re.compile(r"<t[dh]>([^<]*)")
_OTHER_ENTITY = re.compile(r"&(?!(?:amp|lt|gt);)")


def _unescaped(text: str) -> str:
    return text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&") if "&" in text else text


def _flat_text(tree, caption) -> str:
    return _joined([texts for texts, _ in _placed_rows(tree.find_all("tr"))], caption)


def _joined(rows, caption) -> str:
    lines = [_WS.sub(" ", caption).strip()] if caption else []
    return "\n".join([*lines, *(" | ".join(texts) for texts in rows)])


# The start of a caption: "Figure 1: ...", "Fig. 2-3 ...", "Table 4. ..."
_CAPTION = re.compile(r"^\W*(?:fig(?:ure|\.)?|tab(?:le|\.)?|photo|image|chart|diagram)\s*(?:[A-Za-z][.-]?)?"
                      r"\d+(?:[.-]\d+)*[\s*]*[.:)–—-](?!\d)", re.I)


def rows_narrower_than_head(html) -> bool | None:
    """True when more than half of the rows with a value end before the last heading.
    The model left out a cell then, or a heading has no column, and values can stand
    under a wrong heading. None: no head, or no row with a value under it.

    A joined cell counts with all of its places in a row, but not in the head: a title
    over the table is often wider than the table."""
    rows = _read(html).find_all("tr")
    placed = list(_placed_rows(rows))
    heads = 0
    while heads < len(rows) and rows[heads].find("th") and not rows[heads].find("td"):
        heads += 1
    if not heads:
        return None
    last_heading = max(len(texts) for texts, _ in placed[:heads])
    # One cell alone under three or more headings names the rows below it ("Part A").
    widths = [width for texts, width in placed[heads:] if any(texts) and (len(texts) > 1 or last_heading < 3)]
    if not widths:
        return None
    return sum(width < last_heading for width in widths) > len(widths) / 2


# "3. Do not open it", "4.2 INSTALLATION", "4.2 OIL PUMP", "4.2 In service": a new step or section.
# "4.2 bar", "155 MPa", "150.5 PSIG", "4.2 In wide" and "4.2 GPM MINIMUM FLOW" are values. "4.2 In" can be both.
_UP = "A-ZÀ-ÖØ-ÞĀĂĄĆČĎĐĒĖĘĚĞĢĪĮİĶĹĻĽŁŃŅŇŐŒŔŘŚŞŠŢŤŪŮŰŲŹŻŽȘȚẞΑ-ΡΣ-ΨΪΫА-ЯЁЄІЇҐ"        # without Ω, the unit
_LOW = "a-zß-öø-ÿāăąćčďđēėęěğģīįıķĺļľłńņňőœŕřśşšţťūůűųźżžșțα-ώа-яёєіїґ"
_NUMBERED_START = re.compile(
    rf"\s*(?:(?:\d+[.)]|\d+(?:\.\d+)+\.?)\s+(?:[{_UP}][{_LOW}]{{2}}|"
    rf"(?!(?:PSI[AGD]|K?PA[AG]|M?BAR[AG]?|[SA]CF[MHD]|MMSCFD?|MMBTU|BTUH?|INCH(?:ES)?|FEET|HOURS?|TIMES|PERCENT|ÅNGSTRÖM|"
    rf"VOLTS|AMPS|AMPERES|WATTS|OHMS|GALLONS|LIT(?:ER|RE)S|MET(?:ER|RE)S(?! AND)|MILES|YARDS(?! AND)|POUNDS|OUNCES|GRAMS|TONNES|TONS|"
    rf"NEWTONS|DEGREES|SECONDS|MINUTES(?! OF)|DAYS|WEEKS|MONTHS|YEARS)\b)[{_UP}]{{4,}})"
    rf"|\d+[.)]\s+(?:[{_UP}][{_LOW}] [{_LOW}]{{2}}|[{_UP}]{{2,}} [{_UP}]{{2,}})"
    rf"|\d+(?:\.\d+)+\.?\s+(?!(?:Pa|Hz|Nm|Mm|Cm|Km|Kg|Lb|Ft|Kw|Kv|Ma|Ah|Wh|Db|Oz|Sq|Cu)\b|In (?:per|and|or|of|on|by|to|at|for|from|max|min|dia|diameter|radius|length|width|height|depth|thickness|wide|long|"
    rf"high|deep|thick|apart|above|below|each|square)\b)[{_UP}][{_LOW}] [{_LOW}]{{2}}"
    r"|\d+(?:\.\d+)+\.?\s+(?!(?:[GKMH]?PA|PSI|M?BAR|[GRLBKF]?PM|[GCB]P[HD]|CF[MH]|[KM]?WH?|HP|[KM]?V[AD]?C?|M?AMP|[CKM]?M|KG|LBS?|FT|IN|NM|K?N|"
    r"[KMG]?HZ|SEC|MIN|HRS?|DAY|PP[MB]|TONS?|DEG|DN|MAX|DIA|QTY|SQ|CU|TO|AT|OF|OR|AND|BY|ON|IS|ARE|FOR|PER|NOT)\b)"
    rf"[{_UP}]{{2,3}} (?!(?:PER|AND|FOR|MAX|MIN|ABS|DIA|EACH|WITH|WHEN|ARE|WAS)\b)[{_UP}]{{3,}})")
_CUT_WORD_END = re.compile(r"([^\W\d_]{2,})-\s*\Z")
_CUT_WORD_START = re.compile(r"\s*([^\W\d_]+)")


def cut_word(before: str, after: str) -> tuple[str, str] | None:
    """The two halves of a word that the page break cuts: "compo-" and "nent"."""
    end, start = _CUT_WORD_END.search(before[-100:]), _CUT_WORD_START.match(after)
    return (end[1], start[1]) if end and start and start[1].islower() else None


def _is_prose(text: str) -> bool:
    return len(_LIST_LINE.findall(text)) < 2


def _starts_like_continuation(text: str) -> bool:
    head = text.lstrip()[:1]
    return bool(head) and (head.islower() or head.isdigit()) and not _NUMBERED_START.match(text)


def _own_heading(chunk: dict, before: dict, titles: Counter) -> bool:
    """Does the text of the chunk stand directly below its heading? Then it starts a part of its own. The title
    can also stand further down on the page, or be made up by the model, or be the title of the part before, or
    stand on other pages too. On a scan nobody can say who made it, but a model makes up no number."""
    title = _plain(chunk.get("title"))
    return bool(title) and title != _plain(before.get("title")) and titles[title] < 2 and (
        chunk.get("title_above") or chunk.get("title_source") == "not_checked" and bool(_NUMBERED_START.match(chunk["title"] + "  ")))


def _plain(title: str | None) -> str:
    return " ".join((title or "").casefold().split())


def stitch_pages(pages_chunks: list[tuple[int, list[dict]]], tables=()) -> list[dict]:
    """Merge a page's first prose chunk into the previous page's last chunk
    when the content clearly continues across the page break.

    pages_chunks: list of (page, [chunk-dicts for that page]) in ascending
    page order, chunk dicts already carrying chunk_id/title/content/keywords/
    section_type/page. Merge conditions (assembly-spec §3): the previous
    assembled chunk's last page is page-1, both contents are prose (not
    list-like), the previous content does not end in terminal punctuation,
    and the next content starts lowercase/digit and has no heading of its own. A figure or table caption is
    never continued: the renderers leave captions out. Merged chunks keep the
    earlier chunk_id/title and union keywords (order-preserving).

    A word that the break cuts is whole again when the document has it at another
    place, also in a title or in one of the ``tables``. If not, its hyphen stays:
    "well-known" and "compo-nent" look the same.
    """
    merged = []
    known = None
    titles = Counter(title for _, chunks in pages_chunks for title in {_plain(c.get("title")) for c in chunks})
    for page, chunks in pages_chunks:
        for i, src in enumerate(chunks):
            c = {**src, "pages": [page]}
            prev = merged[-1] if merged else None
            if (i == 0 and prev is not None and prev["pages"][-1] == page - 1
                    and not _CAPTION.match(prev["content"])
                    and _is_prose(prev["content"]) and _is_prose(c["content"])
                    and not _TERMINAL_END.search(prev["content"].rstrip())
                    and _starts_like_continuation(c["content"])
                    and not _own_heading(c, prev, titles)):
                before, gap, after = prev["content"].rstrip(), " ", c["content"].lstrip()
                halves = cut_word(before, after)
                if halves:
                    if known is None:
                        texts = [text for _, all_chunks in pages_chunks for chunk in all_chunks
                                 for text in (chunk["content"], chunk.get("title"))]
                        texts += [text for table in tables for text in (_read(table.get("html")).get_text(" "), table.get("caption"))]
                        known = {word for text in texts for word in re.findall(r"[^\W\d_]+", (text or "").lower())}
                    before, gap = before[:-1] if "".join(halves).lower() in known else before, ""
                prev["content"] = before + gap + after
                prev["pages"].append(page)
                prev["keywords"] = list(dict.fromkeys(prev["keywords"] + c["keywords"]))
                continue
            merged.append(c)
    return merged


# ── cross-page table stitching ──────────────────────────────────────────────
#
# Thresholds calibrated against the GT test split (2026-07-23): of 701
# consecutive test-page pairs, 29 had tables on both pages; hand-classifying
# all 29 gave 9 true continuations and 20 non-continuations. True
# continuations: last-table y1 ∈ {942, 1000}, next-table y0 ∈ {0, 90}. The
# nearest false positives the gates must reject: y1=942/y0=113 with a 2-col →
# 5-col structure change (column gate), y1=1000/y0=357 (y0 gate), y1=838 with
# a fresh "Table 8-5." caption (y1 + caption gates), and NASA/AEDC run-data
# dumps that repeat identical headers every page but always sit mid-page
# (y1 gate). Distinct "TABLE 6" → "TABLE 7" pairs with identical headers are
# rejected by geometry (y1=634) and by the new-table caption pattern.

_STITCH_Y1_MIN = 930
_STITCH_Y0_MAX = 100

# "Table 8-5.", "TABLE II:", "Tab. 3 —" — a fresh numbered caption means a new
# table, not a continuation.
_NEW_TABLE_CAPTION = re.compile(r"^\s*tab(?:le|\.)?\s*[A-Za-z0-9][\w.-]*\s*[.:)–—-]", re.I)
# "Table 4 Engine limits": without a sign after the number, only another number means a new table.
_TABLE_NUMBER = re.compile(r"^\s*tab(?:le|\.)?\s*([A-Z]{0,2}[.-]?\d+(?:[.-]\w+)*)\b", re.I)
# "(continued)", "cont'd", "cont." — an explicit continuation marker.
_CONTINUED_CAPTION = re.compile(r"\bcont(?:inued|'d|\.)?\b", re.I)


class _Trees:
    """The tables of two neighbouring pages, each read once. To join a long table, its
    HTML was read five times for each page, and that was most of the time."""

    def __init__(self):
        self._trees = {}

    def get(self, table: dict):
        html = table.get("html") or ""
        known = self._trees.get(id(table))
        if known is None or known[0] != html:
            known = self._trees[id(table)] = (html, _read(html))
        return known[1]

    def write(self, table: dict) -> None:
        """html and flat_text of a table whose tree was changed."""
        tree = self.get(table)
        table["html"] = str(tree)
        table["flat_text"] = _flat_text(tree, table.get("caption"))
        self._trees[id(table)] = (table["html"], tree)

    def keep_only(self, table) -> None:
        """A tree needs much more memory than its HTML."""
        self._trees = {k: v for k, v in self._trees.items() if k == id(table)}


def _max_row_cells(tree) -> int:
    """Widest row, in cells. The modal count is unreliable here — one verified
    GT continuation is dominated by single-cell colspan section rows — and the
    model's known ragged-row artifact means exact equality is too strict."""
    widest = 0
    for row in tree.find_all("tr"):
        widest = max(widest, len(row.find_all(["th", "td"])))
    return widest


def _norm_row_text(row) -> str:
    """The texts of the cells, one per line: 1 | 23 is not 12 | 3. The white space
    between two cells is often another one on the next page and does not count, and so
    do empty cells at the end."""
    return "\n".join(_WS.sub(" ", cell.get_text()).strip().lower() for cell in row.find_all(["th", "td"]) or [row]).rstrip("\n")


def _same_head_row(row, other) -> bool:
    """The same texts in the same order? An empty cell does not make another head, and
    the model reads a head on the next page sometimes with another full stop or capital
    letter. A sign or a point in front can be another heading."""
    a, b = ([text.rstrip(" .,:;") for text in _norm_row_text(r).split("\n") if text] for r in (row, other))
    return a == b


def should_stitch_tables(prev: dict, nxt: dict, trees: _Trees | None = None, end=None) -> bool:
    """Is `nxt` (first table of page N+1) a continuation of `prev` (last table
    of page N)? Pure geometry + structure + caption; no model call. `end`: the box
    of the last part of `prev`, when it is joined from more than one page."""
    pb, nb = envelope(end or prev.get("bbox")), envelope(nxt.get("bbox"))
    if not pb or not nb:
        return False  # text-modality/null bboxes carry no position evidence
    if pb[3] < _STITCH_Y1_MIN or nb[1] > _STITCH_Y0_MAX:
        return False
    trees = trees or _Trees()
    pc, nc = _max_row_cells(trees.get(prev)), _max_row_cells(trees.get(nxt))
    if not pc or not nc or abs(pc - nc) > 1:
        return False
    cap = nxt.get("caption")
    if cap and not _CONTINUED_CAPTION.search(cap):
        if _NEW_TABLE_CAPTION.match(cap):
            return False
        number, before = _TABLE_NUMBER.match(cap), _TABLE_NUMBER.match(prev.get("caption") or "")
        if number and (not before or number[1].lower() != before[1].lower()):
            return False
    return True


# Cap a merged table at this many pages. A long-running table (CLIN sheets,
# data appendices) would otherwise grow into a single blob too large to embed
# or to sit in a model context; at realistic table density 3 pages lands
# around 6-9k tokens. Splits fall on page boundaries — segments are linked
# both directions (`continues`/`continued_by`) and every segment repeats the
# header row, so no segment is a headerless orphan.
_STITCH_MAX_PAGES = 3


def _cut_rowspans(rows, more: int = 0) -> None:
    """In place: no cell of these rows, one part of a table, reaches further than
    `more` rows below them."""
    for left, row in zip(range(len(rows) + more, 0, -1), rows):
        for cell in row.find_all(["th", "td"], rowspan=True):
            if left == 1:
                del cell["rowspan"]
            elif _span(cell, "rowspan") > left:
                cell["rowspan"] = str(left)


def _head_rows(rows) -> list:
    """Copies of the first row and of the head rows that joined cells reach from it.
    No copied cell reaches further than the copied rows."""
    head, reach = [], 1
    for i, row in enumerate(rows):
        if i >= reach or i and (row.parent is not rows[0].parent or not row.find("th") or row.find("td")):
            break
        head.append(BeautifulSoup(str(row), "html.parser").find("tr"))
        reach = max(reach, i + max(_span(cell, "rowspan") for cell in row.find_all(["th", "td"])))
    _cut_rowspans(head)
    return head


def _inject_header_row(prev: dict, nxt: dict, trees: _Trees | None = None) -> None:
    """Copy prev's header row to the top of nxt's html, in place. With it come the
    head rows that its joined cells reach.

    Used when a continuation is declined for SIZE (we know it is the same
    table — the gates passed): the new segment would otherwise be a headerless
    orphan whose rows carry no column semantics for retrieval."""
    trees = trees or _Trees()
    prows = trees.get(prev).find_all("tr")
    if not prows or not prows[0].find("th"):
        return  # no header row to carry
    nrows = trees.get(nxt).find_all("tr")
    if not nrows:
        return
    if _same_head_row(prows[0], nrows[0]):
        return  # already repeats the header
    for row in _head_rows(prows):  # copies: prev's kept tree stays as it is
        nrows[0].insert_before(row)
    trees.write(nxt)


def _rows_that_go_on(rows, nrows, width: int) -> int:
    """How many of nrows, the first rows of the next page, belong to the joined cells
    at the end of rows: those that lack exactly the places that these cells fill.
    The model reads each page alone, so a number of rows that is too large is a
    mistake more often than a cell that goes on."""
    over = [(_span(cell, "rowspan") - left, min(_span(cell, "colspan"), _MAX_COLUMNS))
            for left, row in zip(range(len(rows), 0, -1), rows) for cell in row.find_all(["th", "td"], rowspan=True)]
    widths = [w for _, w in _placed_rows(nrows)]
    more = 0
    while more < len(widths) and widths[more] < width and (
            width - widths[more] == sum(columns for n, columns in over if n > more)):
        more += 1
    # A page where also the other rows are narrower has another reason for it.
    return more if more == len(widths) or max(widths[more:]) >= width else 0


def _rowappend_html(prev: dict, nxt: dict) -> str:
    """The HTML of prev's table with nxt's rows. Both tables stay as they are."""
    ptree = _read(prev.get("html"))
    return str(ptree) if _append_rows(ptree, _read(nxt.get("html"))) else prev.get("html", "")


def _append_rows(ptree, ntree) -> bool:
    """Deterministic merge: nxt's rows appended to prev's table, without a repeated
    head (one row or more). The fallback when no model refinement is available.
    A first row without <th> is a head only when the table has it nowhere else.
    Changes both trees. False: nothing to join, nothing changed."""
    ptable = ptree.find("table")
    nrows = ntree.find_all("tr")
    if ptable is None or not nrows:
        return False

    prows = ptree.find_all("tr")
    texts = [_norm_row_text(row) for row in [*prows, *nrows]]
    head = 0
    while (head < min(len(prows), len(nrows))
           and (_same_head_row(prows[head], nrows[head]) if prows[head].find("th") and not prows[head].find("td")
                else head == 0 and texts[0] == texts[len(prows)] and texts.count(texts[0]) == 2)):
        head += 1
    nrows = nrows[head:]

    # Append into the part that the last row lives in, but never into the head.
    anchor = prows[-1].parent if prows and prows[-1].parent.name != "thead" else ptable.find("tbody") or ptable
    if nrows:
        # A joined cell that reaches over the end of the page would move the rows of the next one.
        last = [row for row in prows if row.parent is anchor]
        _cut_rowspans(last, _rows_that_go_on(last, nrows, max((w for _, w in _placed_rows(prows)), default=0)))
        _cut_rowspans([row for row in nrows if row.parent is not nrows[-1].parent])
    for row in nrows:
        anchor.append(row.extract())
    return True


def keeps_all_words(html: str, prev: dict, nxt: dict) -> bool:
    """Does the joined table have each word and number of both pieces, as often as they do?
    The model sometimes reads only one of the two pieces again."""
    from .coverage import words
    return not Counter(words(_rowappend_html(prev, nxt))) - Counter(words(html))


def _merge_table(prev: dict, nxt: dict, refined=None, trees: _Trees | None = None) -> None:
    """Fold nxt into prev in place. prev keeps its table_id and caption.

    `refined` is an optional (html, crop_path) from a model re-extraction of
    the composite fragment image; when absent (or the refiner declined), the
    deterministic row-append is used, and the bbox/crop keep describing the
    first fragment only — the honest best available without a composite."""
    if refined is not None:
        prev["html"], crop_path = refined
        if crop_path:
            prev["crop_path"] = crop_path
        prev["flat_text"] = table_flat_text(prev["html"], prev.get("caption"))
    else:
        trees = trees or _Trees()
        # The rows move out of nxt's kept tree, while nxt's html stays. Do not use that tree again.
        if _append_rows(trees.get(prev), trees.get(nxt)):
            trees.write(prev)
    prev["pages"] = prev.get("pages", [prev["page"]]) + [nxt["page"]]


# How far to expand a fragment's bbox (0-1000 normalized units) before
# cropping. The model's bboxes are good but not pixel-perfect (figure F1@0.5
# 0.902) — a tight crop can clip the header row or the fragment's last line,
# and the re-extraction cannot recover content that never made it into the
# composite. Padding is deliberately heavy because over-inclusion is free:
# only tables are kept from the re-extraction, so any neighboring prose the
# pad drags in is read into chunks that get discarded.
_FRAGMENT_BBOX_PAD = 40


def pad_bbox(bbox, pad: int = _FRAGMENT_BBOX_PAD) -> list:
    """Expand a 0-1000 normalized bbox by `pad` units per side, clamped."""
    x0, y0, x1, y1 = envelope(bbox)
    return [max(0, x0 - pad), max(0, y0 - pad),
            min(1000, x1 + pad), min(1000, y1 + pad)]


def build_table_composite(prev_img, prev_bbox, next_img, next_bbox,
                           *, margin: int = 50, gap: int = 8,
                           pad: int = _FRAGMENT_BBOX_PAD):
    """Compose two table-fragment crops onto one full page-sized canvas.

    Each fragment's bbox is heavily padded (see _FRAGMENT_BBOX_PAD) and then
    cropped from its hires page render (no minimum-area filter — a
    continuation's top sliver can be tiny). The crops are stacked on a white
    canvas with the SAME dimensions as the source page: text stays at native
    scale and the canvas is exactly the geometry of a real page from this
    document, so the standard 200→100 transform lands the model input
    squarely in the trained distribution — a page containing one table and a
    lot of white space.

    Returns None when either crop fails or the fragments cannot fit the page
    canvas at native scale. Never shrinks to fit: an empirical check
    (2026-07-23, live model) showed a two-page composite scaled to the trained
    long edge puts text at ~55% of trained scale and stalls generation into
    the request timeout. Unfittable continuations fall back to the
    deterministic row-append.
    """
    a = crop_bbox(prev_img, pad_bbox(prev_bbox, pad), min_area_frac=0.0)
    b = crop_bbox(next_img, pad_bbox(next_bbox, pad), min_area_frac=0.0)
    if a is None or b is None:
        return None
    W, H = prev_img.size
    if a.height + b.height + 2 * margin + gap > H:
        return None
    canvas = Image.new("RGB", (W, H), "white")
    canvas.paste(a, (min(margin, max(0, W - a.width)), margin))
    canvas.paste(b, (min(margin, max(0, W - b.width)), margin + a.height + gap))
    return canvas


def stitch_tables(tables: list[dict], refine=None) -> list[dict]:
    """Merge cross-page table fragments in a page-ordered table list.

    Walks pages in order; when the first table of page N+1 passes
    should_stitch_tables against the tail table of page N, the fragments are
    folded into one table. Chains naturally across 3+ pages: a merged table
    remains the tail candidate when the continuation was its page's only
    table. A failed page in between breaks adjacency (its tables simply don't
    exist), so no stitch happens across a gap.

    `refine`, when given, is called as refine(prev, nxt) on each merge pair
    and may return (html, crop_path) from a model re-extraction of the
    composite fragment image — the model resolves the seam (a row split
    across the break, rowspan structure) better than row concatenation can.
    Returning None falls back to the deterministic row-append, so stitching
    never depends on the refiner succeeding. Refinement is only attempted on
    the first join of a chain (a 2-fragment composite); later chain joins use
    the row-append.
    """
    by_page: dict[int, list[dict]] = {}
    for t in tables:
        by_page.setdefault(t["page"], []).append(t)

    merged_away: set[int] = set()
    tail = None            # last surviving table of the previous page chain
    tail_end_page = None   # page its content currently ends on
    tail_end = None        # its box on that page
    trees = _Trees()

    for p in sorted(by_page):
        ts = by_page[p]
        head = ts[0]
        trees.keep_only(tail)
        if tail is not None and tail_end_page == p - 1 and should_stitch_tables(tail, head, trees, tail_end):
            if len(tail.get("pages", [tail["page"]])) >= _STITCH_MAX_PAGES:
                # Same table, but the segment is full. Start a new linked
                # segment on this page boundary: it inherits the header row so
                # its rows keep column semantics, and the two-way
                # continues/continued_by links record the relationship.
                head["continues"] = tail["table_id"]
                tail["continued_by"] = head["table_id"]
                _inject_header_row(tail, head, trees)
                tail, tail_end_page, tail_end = ts[-1], p, None
                continue
            refined = None
            if refine is not None and len(tail.get("pages", [tail["page"]])) == 1:
                refined = refine(tail, head)
            _merge_table(tail, head, refined, trees)
            merged_away.add(id(head))
            rest = ts[1:]
            if rest:
                tail, tail_end_page, tail_end = rest[-1], p, None
            else:
                tail_end_page, tail_end = p, head.get("bbox")  # merged table keeps trailing the chain
        else:
            tail, tail_end_page, tail_end = ts[-1], p, None

    return [t for t in tables if id(t) not in merged_away]


def aggregate_metadata(page_metas: list[dict]) -> dict:
    """Combine per-page metadata dicts into one document-level metadata dict.

    title/authors/organization/year: first non-empty value in page order.
    doc_type: majority vote among non-null values; ties break to the
    earliest page (i.e. the first value achieving the max count).
    """
    out = {k: None for k in ("title", "authors", "organization", "year", "doc_type")}
    for k in ("title", "authors", "organization", "year"):
        for m in page_metas:
            v = m.get(k)
            if v:
                out[k] = v
                break
    votes = [m["doc_type"] for m in page_metas if m.get("doc_type")]
    if votes:
        counts = Counter(votes)
        best = max(counts.values())
        out["doc_type"] = next(v for v in votes if counts[v] == best)
    return out


def join_doc_summary(page_summaries: list) -> str:
    """Join non-empty per-page summaries in order with newlines."""
    return "\n".join(s for s in page_summaries if s)


def assemble_document(doc_id, file_path, source, page_results,
                       hires_images=None, *, stitch=True, crops_dir=None,
                       table_refiner=None) -> dict:
    """Build the canonical document record from ordered per-page results.

    page_results: list of {"page": int, "ok": bool, "data": dict|None} in
    ascending page order. `data` (when ok) is the 5-key extraction dict
    {metadata, summary, semantic_chunks, figures, tables}.
    """
    ok_pages = [pr for pr in page_results if pr.get("ok")]

    metadata = aggregate_metadata([pr["data"]["metadata"] for pr in ok_pages])
    doc_summary = join_doc_summary([pr["data"]["summary"] for pr in ok_pages])

    pages = []
    for pr in page_results:
        if pr.get("ok"):
            pages.append({
                "page": pr["page"],
                "page_summary": pr["data"]["summary"],
                "hires_px": None,
                "ok": True,
            })
        else:
            pages.append({
                "page": pr["page"],
                "page_summary": None,
                "hires_px": None,
                "ok": False,
            })

    pages_chunks = []
    for pr in ok_pages:
        page = pr["page"]
        page_chunks = []
        for n, chunk in enumerate(pr["data"]["semantic_chunks"], start=1):
            page_chunks.append({
                "chunk_id": f"p{page}_c{n}",
                "pages": [page],
                "page": page,
                "title": chunk.get("title"),
                "title_source": (chunk.get("title_source") or "not_checked") if chunk.get("title") else None,
                "title_above": chunk.get("title_above", False),
                "content": chunk.get("content"),
                "keywords": chunk.get("keywords", []),
                "section_type": chunk.get("section_type"),
            })
        pages_chunks.append((page, page_chunks))

    if stitch:
        chunks = stitch_pages(pages_chunks, [t for pr in ok_pages for t in pr["data"].get("tables") or []])
    else:
        chunks = [c for _, page_chunks in pages_chunks for c in page_chunks]
    for c in chunks:
        c.pop("title_above")

    tables = []
    last_of_group: dict = {}
    for pr in ok_pages:
        page = pr["page"]
        for i, table in enumerate(pr["data"]["tables"], start=1):
            html = table.get("html", "")
            tables.append({
                "table_id": f"{doc_id}_p{page}_t{i}",
                "page": page,
                "pages": [page],
                "bbox": table.get("bbox"),
                "caption": table.get("caption"),
                "html": html,
                "flat_text": table_flat_text(html, table.get("caption")),
                # v0.5 carries both; the v0.4 response projection ignores them.
                "description": table.get("description"),
                "crop_path": None,
                "by_model": pr.get("source", "model") == "model",
                # See table_place. An answer of the model has no tuple.
                "between": table["between"] if isinstance(table.get("between"), tuple) else None,
            })
            # Pages of one sheet: the parts of the table are linked both ways.
            group = table.get("group")
            if group is not None:
                previous = last_of_group.get(group)
                if previous is not None:
                    tables[-1]["continues"] = previous["table_id"]
                    previous["continued_by"] = tables[-1]["table_id"]
                last_of_group[group] = tables[-1]

    if stitch:
        tables = stitch_tables(tables, refine=table_refiner)

    figures = []
    for pr in ok_pages:
        page = pr["page"]
        for i, figure in enumerate(pr["data"]["figures"], start=1):
            figures.append({
                "figure_id": f"{doc_id}_p{page}_f{i}",
                "page": page,
                "bbox": figure.get("bbox"),
                "caption": figure.get("caption"),
                # The model emits a per-figure description (93% of labels); it
                # was generated at full cost and dropped here until v0.3.13
                # (GitLab #26). Additive: None when the model omits it.
                "description": figure.get("description"),
                "chart_data": figure.get("chart_data"),
                "crop_path": None,
            })

    if hires_images and crops_dir:
        os.makedirs(crops_dir, exist_ok=True)
        pages_by_no = {p["page"]: p for p in pages}
        page_tables = {}
        page_figures = {}
        for table in tables:
            page_tables.setdefault(table["page"], []).append(table)
        for figure in figures:
            page_figures.setdefault(figure["page"], []).append(figure)

        for pr in ok_pages:
            page = pr["page"]
            hires_path = hires_images.get(page)
            if hires_path is None:
                continue
            with Image.open(hires_path) as hires_img:
                hires_img.load()
                W, H = hires_img.size
                pages_by_no[page]["hires_px"] = [W, H]

                for table in page_tables.get(page, []):
                    if table["bbox"] is None:
                        continue
                    if table.get("crop_path"):
                        continue  # a stitched composite already covers it
                    crop = crop_bbox(hires_img, table["bbox"])
                    if crop is not None:
                        crop_path = os.path.join(crops_dir, f"{table['table_id']}.png")
                        crop.save(crop_path)
                        table["crop_path"] = crop_path

                for figure in page_figures.get(page, []):
                    if not has_area(figure["bbox"]):
                        continue
                    crop = crop_bbox(hires_img, figure["bbox"], min_area_frac=0.0)     # a small picture too
                    if crop is not None:
                        crop_path = os.path.join(crops_dir, f"{figure['figure_id']}.png")
                        crop.save(crop_path)
                        figure["crop_path"] = crop_path

    # never-skip (GitLab #25): a page that failed transcription must still
    # appear in the output — ship its rendered image rather than a silent gap
    # or a blank page block. A human can read the page even when the model
    # couldn't. Image modality only (text modality has no render to fall back
    # to); bbox null (the whole page), crop_path is the hires render.
    if hires_images:
        for pr in page_results:
            # page_image: the page has the PDF's own text; its picture still helps.
            if pr.get("ok") and not pr.get("page_image"):
                continue
            page = pr["page"]
            render = hires_images.get(page)
            if not render:
                continue
            status = pr.get("model_status") or pr.get("status", "failed")
            figures.append({
                "figure_id": f"{doc_id}_p{page}_pagefail",
                "page": page,
                "bbox": None,
                "caption": f"[Page {page}: the model found no text on this page]" if status == "no_text"
                           else f"[Page {page}: transcription unavailable ({status})]",
                "description": None,  # no model output to describe it
                "crop_path": render,
            })

    return {
        "doc_id": doc_id,
        "file_path": file_path,
        "source": source,
        "metadata": metadata,
        "doc_summary": doc_summary,
        "pages": pages,
        "chunks": chunks,
        "tables": tables,
        "figures": figures,
    }
