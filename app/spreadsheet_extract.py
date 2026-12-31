"""Spreadsheet (xlsx/xlsm/xls/ods) extraction.

Reads workbooks deterministically via openpyxl, emitting per-sheet markdown:
- Data sheets become GFM tables (merged cells flattened by value-repetition).
- Chart sheets become text blocks describing title, type, axis labels, and series.
- Mixed sheets emit both.

.xlsx and .xlsm load directly (same OOXML container); legacy .xls and .ods
are converted to .xlsx via LibreOffice first.
"""

import bisect
import functools
import html
import itertools
import logging
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import Any, NamedTuple

from openpyxl.cell.rich_text import CellRichText
from openpyxl.styles.numbers import is_date_format, is_timedelta_format
from openpyxl.utils import column_index_from_string
from openpyxl.utils.datetime import CALENDAR_MAC_1904, WINDOWS_EPOCH, from_excel

from . import number_format, sent_name, symbols
from .password import has_password
from .protected_files import check_file
from .refusal import PASSWORD, Refusal, the_file_is_the_cause

logger = logging.getLogger("shrew.spreadsheet_extract")

# Limits of one sheet, counted in rows and columns that hold a value. What is
# over a limit is cut, and Sheet.cut says so: the caller must see each cut.
SPREADSHEET_MAX_ROWS = int(os.environ.get("SPREADSHEET_MAX_ROWS", "10000"))
SPREADSHEET_MAX_COLS = int(os.environ.get("SPREADSHEET_MAX_COLS", "256"))
# Reject workbooks whose zip members DECLARE more than this uncompressed —
# a zip-bomb sheet XML otherwise inflates inside load_workbook itself.
SPREADSHEET_MAX_UNCOMPRESSED_MB = float(
    os.environ.get("SPREADSHEET_MAX_UNCOMPRESSED_MB", "512"))
# openpyxl needs up to 20 times the size of this part. Excel allows 65,490 cell formats
# (about 14 MB), so with as many named styles a real workbook stays below the limit.
WORKBOOK_MAX_STYLES_MB = 40
# Merged areas and charts of a workbook repeat the text of cells. A few
# KB can ask for that without end, so each has room for this many characters.
_REPEAT_MAX_CHARS = 50_000_000
_TITLE_AGAIN_CHARS = 300
_CHART_NOT_READ = "This chart was not read. Open the file to see it."
_CHART_DATA_TOO_LARGE = "The data of this chart is too large to repeat. It is in the source of the chart."
_XML_TARGET = re.compile(rb"\sTarget\s*=\s*[\"']([^\"'<>]*\.xml)[\"']")


_STRICT = b"http://purl.oclc.org/ooxml/"
_STRICT_NAME = re.compile(rb"""((?:xmlns(?::[\w.-]+)?|Type|uri)\s*=\s*["'])http://purl\.oclc\.org/ooxml/(\w+)/""")


def _usual_names(path: str):
    """The path, or for a workbook in the "Strict Open XML" format a copy in
    memory with the usual XML names. openpyxl knows only those: it finds no sheet
    in a strict file, and says nothing. The text of the cells is not changed."""
    import io
    import zipfile
    try:
        with zipfile.ZipFile(path) as z:
            if "xl/workbook.xml" not in z.namelist() or _STRICT not in z.read("xl/workbook.xml"):
                return path
            copy = io.BytesIO()
            with zipfile.ZipFile(copy, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as out:
                for item in z.infolist():
                    data = z.read(item)
                    if item.filename.endswith((".xml", ".rels", ".vml")):
                        data = _STRICT_NAME.sub(rb"\1http://schemas.openxmlformats.org/\2/2006/", data)
                    out.writestr(item.filename, data)
    except (zipfile.BadZipFile, OSError):
        return path                     # the loader has its own error for this
    copy.seek(0)
    return copy


# Rows after the row limit whose cells are kept, for a chart that begins below a title.
ROWS_AFTER_THE_CUT = 1000
# So many cells without a text, one after the other: a tail of the sheet that has only a format. Its cells are not kept.
EMPTY_CELLS_IN_A_ROW = 100_000


class _LateRow(NamedTuple):
    """What is known of a row after the last kept one: the columns with a cell, with a value, with a text, and the marked ones."""
    cells: tuple[int, ...]
    values: tuple[int, ...]
    texts: tuple[int, ...]
    marked: tuple[int, ...]             # see the two functions for load_book


class _Cells(dict):
    """The cells of one sheet, {(row, column): cell}. A cell needs 400 bytes and more. When enough rows for the limit
    are read, the rows after them give a _LateRow only. ``wanted``: cells after them that a chart needs."""

    def __init__(self, mark, last: int | None = None, wanted: set[tuple[int, int]] = frozenset()):
        self.mark, self.last, self.wanted = mark, last, wanted
        self._late: dict[int, _LateRow] = {}
        self.missing: set[tuple[int, int]] = set()
        self.made: set[tuple[int, int]] = set()     # cells that are not in the file, for a link or a note
        self.strange = False            # rows or cells twice, or not in their order: the sheet must be read as a whole
        self._rows: set[int] = set()
        self._empty = self._highest = 0
        self._same: dict[_LateRow, _LateRow] = {}
        self._row, self._parts = 0, ([], [], [], [])

    def __setitem__(self, place, cell):
        """Only the reader of the file comes here, cell after cell. All others use ``put``."""
        r, c = place
        if self.last is None and r not in self._rows:
            self._highest = max(self._highest, r)
            if self.mark(place, cell) or _cell_text(cell).strip():
                self._rows.add(r)
                self._empty = 0
                if len(self._rows) >= SPREADSHEET_MAX_ROWS:
                    self.last = self._highest + ROWS_AFTER_THE_CUT
            else:
                self._empty += 1
                if self._empty >= EMPTY_CELLS_IN_A_ROW:
                    self.last = self._highest
        if self.last is None or r <= self.last:
            self.strange |= self._row > 0
            return self.put(place, cell)
        if place in self.wanted:
            self.put(place, cell)
        if r != self._row:
            self._close()
            self.strange |= r < self._row
            self._row = r
        cells, values, texts, marked = self._parts
        self.strange |= bool(cells) and c <= cells[-1]
        cells.append(c)
        if cell.value is not None:
            values.append(c)
            if _cell_text(cell).strip():
                texts.append(c)
        if self.mark(place, cell):
            marked.append(c)

    def put(self, place, cell):
        super().__setitem__(place, cell)

    def _close(self):
        """The row that is being read has ended. Most rows have the same columns, so they share one record."""
        if self._parts[0]:
            self.strange |= self._row in self._late
            row = _LateRow(*map(tuple, self._parts))
            self._late[self._row] = self._same.setdefault(row, row)
            self._parts = ([], [], [], [])

    @property
    def late(self) -> dict[int, _LateRow]:
        self._close()
        return self._late

    def without(self, r: int, columns: list[int]):
        row = self._late[r]
        self._late[r] = _LateRow(row.cells, *(tuple(c for c in part if c not in columns) for part in row[1:]))


class _NoCells(dict):
    """For the pictures of a workbook: they need no cell."""

    def __setitem__(self, place, cell):
        pass

    put, last = dict.__setitem__, 0


@functools.cache
def _sparse_worksheet():
    """openpyxl's Worksheet, but a merged area or a link over a range makes no new
    cells. openpyxl makes one for each place in it: 17 billion for a whole sheet."""
    from openpyxl.cell.cell import MergedCell
    from openpyxl.utils.bound_dictionary import BoundDictionary
    from openpyxl.worksheet.worksheet import Worksheet

    class Sparse(Worksheet):
        _places = None                  # {row: its columns with a cell}
        _steps = 10_000_000             # areas that lie over each other end here

        def use(self, cells):
            """These cells instead of a plain dictionary, and no height or style of a row after the last kept one."""
            class Rows(BoundDictionary):
                def __setitem__(self, r, row):
                    if cells.last is None or r <= cells.last:
                        super().__setitem__(r, row)
            self._cells, self.row_dimensions = cells, Rows("index", self.row_dimensions.default_factory)

        def _add_cell(self, cell):
            self._current_row = max(cell.row, self._current_row)
            self._put((cell.row, cell.column), cell)
            if hasattr(self._cells, "made"):
                self._cells.made.add((cell.row, cell.column))

        def _put(self, place, cell):
            getattr(self._cells, "put", self._cells.__setitem__)(place, cell)

        def _clean_merge_range(self, area):
            """Only the first cell of a merged area is shown, so the others lose their value."""
            if self._places is None:
                self._places, late = defaultdict(list), getattr(self._cells, "late", {})
                for r, c in sorted(self._cells):
                    if r not in late:
                        self._places[r].append(c)
                self._places.update((r, row.cells) for r, row in late.items())
                self._rows = sorted(self._places)
            for r in _between(self._rows, area.min_row, area.max_row):
                inside = _between(self._places[r], area.min_col, area.max_col)
                self._steps -= 1 + len(inside)
                if self._steps < 0:
                    return
                inside = [c for c in inside if (r, c) != (area.min_row, area.min_col)]
                for c in inside:
                    self._put((r, c), MergedCell(self, r, c))
                if inside and r in getattr(self._cells, "late", ()):
                    self._cells.without(r, inside)

        def __getitem__(self, key):
            return () if isinstance(key, str) and ":" in key else super().__getitem__(key)
    return Sparse


def _between(numbers: list[int], first: int, last: int) -> list[int]:
    """The numbers of a sorted list from first to last."""
    return numbers[bisect.bisect_left(numbers, first):bisect.bisect_right(numbers, last)]


def load_book(path: str, data_only: bool = False, cells=None):
    """openpyxl's load_workbook without the pivot caches.

    A pivot cache is a hidden copy of the source rows of a pivot table. The server
    reads cells only, and in a budget workbook the caches took three quarters of
    the load time. The pivot table itself stands in the cells and is read.
    ``cells``: a function that gives the store for the cells of the sheet with this name.
    """
    from openpyxl.reader.excel import ExcelReader
    from openpyxl.reader.workbook import WorkbookParser

    class Parser(WorkbookParser):
        pivot_caches = defaultdict(lambda: None)

        def find_sheets(self):
            seen = set()                # a part that is there as two sheets is read once
            for sheet, rel in super().find_sheets():
                if rel.target not in seen:
                    seen.add(rel.target)
                    yield sheet, rel

    class Reader(ExcelReader):
        def read_workbook(self):
            super().read_workbook()
            self.parser.__class__ = Parser
            new_sheet = self.wb.create_sheet

            def create_sheet(*args):
                sheet = new_sheet(*args)
                sheet.__class__ = _sparse_worksheet()
                if cells:
                    sheet.use(cells(sheet.title))
                return sheet
            self.wb.create_sheet = create_sheet

    reader = Reader(_usual_names(path), data_only=data_only, rich_text=data_only)
    reader.read()
    return reader.wb


NOT_OPENED = "The workbook was not opened, so it was not converted. Open it in Excel, save it again, then convert the new file."


def check_workbook_zip_size(path: str) -> None:
    """Reject zip-container workbooks that declare an absurd uncompressed size.

    Cheap (central directory and links only). Non-zip inputs pass — the loader
    produces its own error for those. Links that cannot be unpacked are left out:
    the loader cannot follow them either.
    """
    import posixpath
    import zipfile
    try:
        z = zipfile.ZipFile(path)
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001 - the loader opens it in the same way
        return
    with z:
        sizes = {i.filename: i.file_size for i in z.infolist()}
        total = sum(i.file_size for i in z.infolist())
        if total <= SPREADSHEET_MAX_UNCOMPRESSED_MB * 1024 * 1024:
            # A part is read again for each link that leads to it.
            linked: Counter[str] = Counter()
            for name in sizes:
                if name.endswith(".rels"):
                    try:
                        with the_file_is_the_cause(NOT_OPENED):
                            links = z.read(name)
                    except Refusal:
                        continue
                    folder = posixpath.dirname(posixpath.dirname(name))
                    for target in _XML_TARGET.findall(links):
                        linked[posixpath.normpath(posixpath.join("/" + folder, target.decode("utf-8", "replace")))[1:]] += 1
            total += sum((n - 1) * sizes.get(part, 0) for part, n in linked.items())
    _check_unpacked(total)
    styles = max((size for name, size in sizes.items() if name.lower() == "xl/styles.xml"), default=0)
    if styles > WORKBOOK_MAX_STYLES_MB * 1024 * 1024:
        raise Refusal(
            f"The list of cell formats in the workbook is {styles / 1e6:.0f} MB when unpacked, and the limit is "
            f"{WORKBOOK_MAX_STYLES_MB:.0f} MB. The workbook was not converted. Copy the cells into a new workbook, "
            "then convert the new file.", "file_too_large")


def _check_unpacked(total: int) -> None:
    if total > SPREADSHEET_MAX_UNCOMPRESSED_MB * 1024 * 1024:
        raise Refusal(
            f"The workbook is {total / 1e6:.0f} MB when unpacked, and the limit is "
            f"{SPREADSHEET_MAX_UNCOMPRESSED_MB:.0f} MB (zip-bomb protection). The workbook was not converted. "
            "For a real workbook, increase SPREADSHEET_MAX_UNCOMPRESSED_MB.", "file_too_large")

_RANGE_RE = re.compile(
    r"""
    (?:
        '(?P<quoted_sheet>(?:[^']|'')+)'
        |
        (?P<sheet>[A-Za-z_][A-Za-z0-9_.]*)
    )
    !
    \$?(?P<col1>[A-Z]+)\$?(?P<row1>\d+)
    (?: : \$?(?P<col2>[A-Z]+)\$?(?P<row2>\d+) )?
    """,
    re.VERBOSE,
)

_CHART_TYPE_MAP = {
    "BarChart": "bar",
    "BarChart3D": "bar",
    "LineChart": "line",
    "LineChart3D": "line",
    "ScatterChart": "scatter",
    "PieChart": "pie",
    "PieChart3D": "pie",
    "DoughnutChart": "doughnut",
    "AreaChart": "area",
    "AreaChart3D": "area",
    "RadarChart": "radar",
    "BubbleChart": "bubble",
    "SurfaceChart": "surface",
    "SurfaceChart3D": "surface",
    "StockChart": "stock",
}


def _convert_to_xlsx(src_path: str, output_dir: str) -> str:
    """Convert .xls / .ods to .xlsx via LibreOffice headless."""
    from .rasterizer import run_libreoffice

    basename = os.path.basename(src_path)
    logger.info(f"Converting {basename} to xlsx via LibreOffice")
    run_libreoffice("xlsx", src_path, output_dir)
    stem = os.path.splitext(basename)[0]
    xlsx_path = os.path.join(output_dir, f"{stem}.xlsx")
    if not os.path.exists(xlsx_path):
        raise Refusal(
            "The LibreOffice conversion gave no xlsx file. The workbook was not converted. Make sure that the "
            "workbook opens, then convert it again.", "crashed"
        )
    return xlsx_path


def _esc(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ").strip()


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, datetime) and value.time() == time(0):
        value = value.date()        # a date cell; the clock time was never entered
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, timedelta):    # all hours, as in the sheet: 40:00:00, not "1 day, 16:00:00"
        minutes, seconds = divmod(abs(value), timedelta(minutes=1))
        return f"{'-' if value < timedelta(0) else ''}{minutes // 60}:{minutes % 60:02}:{str(seconds)[5:]}"
    if isinstance(value, CellRichText):
        return _parts_text(value, None)
    if isinstance(value, float):
        # Excel holds 15 significant digits: 0.30000000000000004 is 0.3.
        text = format(value, ".15g")
        return format(Decimal(text), "f") if "e" in text else text
    return str(value)


_UP = dict(zip("0123456789+-\u2212=()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾"))
_DOWN = dict(zip("0123456789+-\u2212=()", "₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎"))
_ORDINAL = {"st", "nd", "rd", "th"}


def _raised(text: str, before: str) -> str:
    """A superscript: 10⁶, not 106. Letters after a word stay: they change no number."""
    core = text.strip()
    if not core or not before[-1:].isdigit() and not any(c.isdigit() for c in core) or core.lower() in _ORDINAL \
            or core[0] in "[*":                                 # a footnote, and it reads as one
        return text
    return text.replace(core, "".join(map(_UP.get, core)) if all(c in _UP for c in core) else f"^{{{core}}}")


def _lowered(text: str, before: str, after: str) -> str:
    """A subscript. It stays as it is (H2S), unless a digit stands beside it: log₁₀5."""
    if text and all(c in _DOWN for c in text) and (before[-1:].isdigit() or after[:1].isdigit()):
        return "".join(map(_DOWN.get, text))
    return text


def _struck(text: str) -> str:
    core = text.strip()
    return text.replace(core, f"~~{core}~~") if core else text


def _parts_text(value, font) -> str:
    """The text of a cell with parts in different fonts. ``font``: the font of the cell."""
    parts = [(p, font) if isinstance(p, str) else (p.text or "", p.font) for p in value]
    out, struck, before = [], [], ""        # before: the last piece with a text
    for n, (text, own) in enumerate(parts):
        text = symbols.text(getattr(own, "rFont", None) or getattr(font, "name", None), text)
        if own is not None and own.vertAlign == "superscript":
            text = _raised(text, before)
        elif own is not None and own.vertAlign == "subscript":
            text = _lowered(text, before, parts[n + 1][0] if n + 1 < len(parts) else "")
        before = text or before
        if own is not None and own.strike:
            struck.append(text)
            continue
        if struck:
            out.append(_struck("".join(struck)))
            struck = []
        out.append(text)
    return "".join(out) + _struck("".join(struck))


def _cell_text(cell) -> str:
    """The text of a cell as the reader of the sheet sees it, see number_format."""
    value = cell.value
    if value is None:
        return ""
    font = cell.font if cell.has_style else None
    if isinstance(value, CellRichText):
        return number_format.words(_parts_text(value, font), cell.number_format or "")
    if isinstance(value, str):
        text = value
        if font is not None:
            text = number_format.words(symbols.text(font.name, value), cell.number_format or "")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        text = _stringify(value)
        if cell.has_style and cell.number_format not in (None, "", "General"):
            text = number_format.number(value, _stringify(abs(value)), cell.number_format)
    elif isinstance(value, (date, time)):           # a datetime is a date
        text = number_format.moment(value, cell.number_format or "", cell.parent.parent.epoch == CALENDAR_MAC_1904)
    else:
        text = _stringify(value)
    return _struck(text) if font is not None and font.strike else text


def _col_to_idx(col: str) -> int:
    idx = 0
    for c in col.upper():
        idx = idx * 26 + (ord(c) - ord("A") + 1)
    return idx


def _walk_title(title_obj: Any) -> str | None:
    """Defensively extract title text from openpyxl Title rich-text structure."""
    if title_obj is None:
        return None
    try:
        tx = getattr(title_obj, "tx", None)
        if tx is None:
            return None
        rich = getattr(tx, "rich", None)
        if rich is None:
            return None
        parts = []
        paragraphs = getattr(rich, "paragraphs", None) or getattr(rich, "p", None) or []
        for p in paragraphs:
            runs = getattr(p, "r", None) or []
            for r in runs:
                t = getattr(r, "t", None)
                if t:
                    parts.append(t)
        text = "".join(parts).strip()
        return text or None
    except AttributeError:
        return None


@dataclass
class Sheet:
    """One sheet as read from the file: the rows and columns that hold a value,
    in the order of the file."""
    name: str | None                                   # None: a CSV has no sheet name
    hidden: bool = False
    rows: list[list[str]] = field(default_factory=list)
    charts: list[str] = field(default_factory=list)    # markdown, see _render_chart
    notes: list[str] = field(default_factory=list)     # "B2: text of the cell note"
    texts: list[str] = field(default_factory=list)     # the text of text boxes and shapes
    cut: list[dict] = field(default_factory=list)      # {"what", "kept", "total"}
    hidden_rows: int = 0                               # kept in ``rows``, counted here
    hidden_columns: int = 0


def cut_grid(rows: list[int], cols: list[int]) -> tuple[list[int], list[int], list[dict]]:
    """Apply the row and column limits. Returns the kept rows, the kept columns
    and one record for each cut."""
    cut = []
    for what, have, limit in (("rows", rows, SPREADSHEET_MAX_ROWS),
                              ("columns", cols, SPREADSHEET_MAX_COLS)):
        if len(have) > limit:
            cut.append({"what": what, "kept": limit, "total": len(have)})
    return rows[:SPREADSHEET_MAX_ROWS], cols[:SPREADSHEET_MAX_COLS], cut


def _hidden_columns(ws) -> set[int]:
    """Numbers of the hidden columns. One entry of the file can cover a range."""
    out: set[int] = set()
    for dim in (getattr(ws, "column_dimensions", None) or {}).values():
        if dim.hidden:
            first = dim.min or _col_to_idx(dim.index)
            out.update(range(first, min(dim.max or first, 16384) + 1))
    return out


@dataclass
class Counts:
    """What all sheets of a workbook have used together."""
    size: int = 0                       # characters of cells and notes
    merged_room: int = field(default_factory=lambda: _REPEAT_MAX_CHARS)
    chart_room: int = field(default_factory=lambda: _REPEAT_MAX_CHARS)
    chart_points: int = 0               # of the longest chart of a sheet
    last_rows: dict = field(default_factory=dict)       # see _points


def read_cells(ws, formulas: dict[tuple[int, int], str] | None = None, counts: Counts | None = None) -> Sheet:
    """Read the cells of a worksheet.

    Only cells that are in the file are visited (``ws._cells`` is sparse), so a
    sheet that DECLARES 17 billion cells costs nothing and no scan limit is
    needed. ``formulas`` holds the formula text of cells whose result is not
    stored in the file: the cell gets a visible mark, and the marks are counted.
    Nothing is calculated here.
    """
    formulas, counts = formulas or {}, counts or Counts()
    no_value = 0
    sheet = Sheet(ws.title, hidden=getattr(ws, "sheet_state", "visible") != "visible")
    cells: dict[int, dict[int, str]] = defaultdict(dict)
    store = getattr(ws, "_cells", {})
    late, wanted, made = getattr(store, "late", {}), getattr(store, "wanted", ()), getattr(store, "made", ())
    late_notes, new_notes = [], []
    for (r, c), cell in store.items():
        row = late.get(r)
        left_out = row is not None and c in row.cells and (r, c) not in wanted      # this cell was made for a link or a note
        text = "" if left_out and c in row.values else _cell_text(cell)
        if not text.strip() and not left_out and (r, c) in formulas and cell.data_type != "str":     # "str": the result is an empty text
            text = f"[no stored value: {formulas[r, c]}]"
            no_value += 1
        if text.strip():
            cells[r][c] = text
        if getattr(cell, "comment", None) is not None and (cell.comment.text or "").strip():
            note = f"{cell.coordinate}: {cell.comment.text.strip()}"
            counts.size += len(note)
            if row is not None and c in row.cells:
                late_notes.append((r, c, note))
            else:
                (new_notes if (r, c) in made else sheet.notes).append(note)
        counts.size += len(text)
        _check_unpacked(counts.size)           # the file can hold a text once and use it in many cells

    have_text, columns = set(cells), {c for row in cells.values() for c in row}
    for r, row in late.items():
        marked = [c for c in row.marked if (r, c) not in store or store[r, c].value is None]
        no_value += len(marked)
        if row.texts or marked:
            have_text.add(r)
            columns.update(row.texts, marked)
    sheet.notes += [note for *_, note in sorted(late_notes)] + new_notes        # the order of the cells in the file
    rows, cols, sheet.cut = cut_grid(sorted(have_text), sorted(columns))
    if late and rows and rows[-1] > store.last:         # merged areas have emptied rows before it
        store.strange = True
        return sheet
    for cut in sheet.cut:
        logger.warning("a sheet has %d %s with a value; the first %d are kept",
                       cut["total"], cut["what"], cut["kept"])

    if no_value:
        sheet.cut.append({"what": "formula_values", "kept": 0, "total": no_value})

    hidden = _hidden_columns(ws)
    sheet.hidden_columns = sum(1 for c in cols if c in hidden)
    sheet.hidden_rows = sum(1 for r in rows if r in ws.row_dimensions and ws.row_dimensions[r].hidden)

    # A merged cell gives its value to each kept row and column that it covers.
    merged = getattr(getattr(ws, "merged_cells", None), "ranges", None) or []
    skipped = 0
    for area in merged:
        value = cells.get(area.min_row, {}).get(area.min_col)
        if value is None:
            continue
        inside = _between(cols, area.min_col, area.max_col)
        covered = _between(rows, area.min_row, area.max_row)
        cost = len(inside) * len(covered) * (len(value) + 8)
        if cost > counts.merged_room:
            skipped += 1                # its text stays in its first cell
            continue
        counts.merged_room -= cost
        for r in covered:
            for c in inside:
                cells[r].setdefault(c, value)
    if skipped:
        logger.warning("the text of %d merged areas is only in their first cell: they are too large", skipped)

    sheet.rows = [[cells[r].get(c, "") for c in cols] for r in rows]
    return sheet


def markdown_table(rows: list[list[str]]) -> str:
    """Rows as a GFM table; the first row is the heading."""
    if not rows:
        return ""
    lines = ["| " + " | ".join(_esc(c) for c in row) + " |" for row in rows]
    lines.insert(1, "| " + " | ".join(["---"] * len(rows[0])) + " |")
    return "\n".join(lines)


_XML_CELL, _XML_CELL_END = re.compile(rb"<(?:\w+:)?c(?:\s([^<>]*))?(?<!/)>"), re.compile(rb"</(?:\w+:)?c>")
_XML_FORMULA = re.compile(rb"<(?:\w+:)?f[\s/>]")
_XML_SHARED = re.compile(rb"<(?:\w+:)?f\s([^<>]*)>([^<]*)")
_XML_SHARED_NUMBER = re.compile(rb"""\bsi\s*=\s*["'](\d+)""")
_XML_VALUE = re.compile(rb"<(?:\w+:)?v(?:\s[^<>]*)?>[^<]")


def _has_formula_without_value(path: str) -> bool:
    """True when a sheet has a formula whose result is not stored in the file
    (a workbook written by a program and never opened in Excel).

    A stored empty text (t="str") is a result. Reading the raw XML is cheap;
    it saves a second load of every workbook.
    """
    import zipfile
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not re.fullmatch(r"xl/worksheets/[^/]+\.xml", name):
                continue
            data, end = z.read(name), None
            for m in _XML_CELL.finditer(data):
                if end is not None and m.start() < end.start():
                    continue                # inside the cell before it
                end = _XML_CELL_END.search(data, m.end())
                if end is None:
                    break
                cell = data[m.end():end.start()]
                if _XML_FORMULA.search(cell) and not _XML_VALUE.search(cell) and b't="str"' not in (m[1] or b""):
                    return True
    return False


def _shared_formula_size(path: str) -> int:
    """The number of characters when each cell with a shared formula has its own
    copy. The file holds the text once, and the loader writes it for each cell."""
    import zipfile
    total = 0
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name.startswith("xl/worksheets/") and name.endswith(".xml"):
                length, uses = {}, Counter()
                for m in _XML_SHARED.finditer(z.read(name)):
                    number = _XML_SHARED_NUMBER.search(m[1])
                    if number:
                        uses[number[1]] += 1
                        length.setdefault(number[1], len(m[2]))
                total += sum(n * length[number] for number, n in uses.items())
    return total


class _Formulas(dict):
    """{(row, column): formula text} of one sheet. Of the rows after ``last`` only the places are known."""
    late: dict[int, _LateRow] = {}
    last: int | None = None
    strange = False

    def __contains__(self, place):
        return super().__contains__(place) or place[0] in self.late and place[1] in self.late[place[0]].marked


def _formula_texts(path: str, whole: bool = True) -> dict[str, dict[tuple[int, int], str]]:
    """{sheet: {(row, column): formula text}} for all formulas of a workbook."""
    _check_unpacked(_shared_formula_size(path))
    out: dict[str, dict[tuple[int, int], str]] = {}
    wb = load_book(path, cells=None if whole else lambda title: _Cells(lambda place, cell: cell.data_type == "f"))
    try:
        for ws in wb.worksheets:
            found = out.setdefault(ws.title, _Formulas())
            if not whole:
                found.late, found.last, found.strange = ws._cells.late, ws._cells.last, ws._cells.strange
            for key, cell in ws._cells.items():
                if cell.data_type == "f":
                    v = cell.value
                    found[key] = v if isinstance(v, str) else f"={getattr(v, 'text', None) or ''}".replace("==", "=")
    finally:
        wb.close()
    return out


def _chart_type(chart) -> str:
    cls = type(chart).__name__
    if cls in _CHART_TYPE_MAP:
        return _CHART_TYPE_MAP[cls]
    stripped = cls.removesuffix("Chart").removesuffix("3D")
    return stripped.lower() or cls.lower()


def _parse_range(ref: str) -> tuple[str, int, int, int, int] | None:
    if not ref or "[" in ref:
        return None
    m = _RANGE_RE.match(ref)
    if not m:
        return None
    sheet = m.group("quoted_sheet")
    if sheet is not None:
        sheet = sheet.replace("''", "'")
    else:
        sheet = m.group("sheet")
    col1 = _col_to_idx(m.group("col1"))
    row1 = int(m.group("row1"))
    col2 = _col_to_idx(m.group("col2")) if m.group("col2") else col1
    row2 = int(m.group("row2")) if m.group("row2") else row1
    return (sheet, row1, col1, row2, col2)


def _chart_cell(cell, epoch, code=None):
    """A cell value as a chart shows it."""
    if cell is None:
        return None
    value = cell.value
    own = cell.number_format or ""
    code = code if code and is_date_format(code) else own
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if isinstance(value, (date, time)) or number and code and is_date_format(code):
        return _shown_date(value, code, epoch)
    return value


def _resolve_values(wb, ref: str, code: str | None = None) -> list[Any] | None:
    parsed = _parse_range(ref)
    if parsed is None:
        return None
    sheet_name, r1, c1, r2, c2 = parsed
    if sheet_name not in wb.sheetnames:
        return None
    cells = getattr(wb[sheet_name], "_cells", {})
    # A reference can name a whole column or sheet; the limit is that of a data sheet.
    places = list(itertools.islice(((r, c) for r in range(r1, r2 + 1) for c in range(c1, c2 + 1)), SPREADSHEET_MAX_ROWS))
    late = getattr(cells, "late", None)
    if late:
        cells.missing.update((r, c) for r, c in places if r in late and c in late[r].values and (r, c) not in cells.wanted)
    return [_chart_cell(cells.get(place), wb.epoch, code) for place in places]


def _places_with_value(ws):
    """(row, column) of each cell with a value."""
    cells = getattr(ws, "_cells", {})
    yield from (place for place, cell in cells.items() if cell.value is not None)
    yield from ((r, c) for r, row in getattr(cells, "late", {}).items() for c in row.values)


def _points(wb, source, last_rows: dict[str, dict[int, int]]) -> int:
    """The number of points of one source of a series, to the last one with a value.
    ``last_rows``: the last row with a value in each column of a sheet, kept from chart to chart."""
    ref = getattr(source, "numRef", None) or getattr(source, "strRef", None)
    parsed = _parse_range(ref.f) if ref is not None and ref.f else None
    if parsed is not None and parsed[0] in wb.sheetnames:
        name, r1, c1, r2, c2 = parsed
        if (r2 - r1 + 1) * (c2 - c1 + 1) <= SPREADSHEET_MAX_ROWS:
            return 0
        if name not in last_rows:
            last = last_rows[name] = {}
            for r, c in _places_with_value(wb[name]):
                if r > last.get(c, 0):
                    last[c] = r
        last = {c: r for c, r in last_rows[name].items() if c1 <= c <= c2}
        below = {c for c, r in last.items() if r > r2}
        if below:                       # a value below the chart: find the last one inside
            last |= dict.fromkeys(below, 0)
            for r, c in _places_with_value(wb[name]):
                if c in below and last[c] < r <= r2:
                    last[c] = r
        points = max(((r - r1) * (c2 - c1 + 1) + c - c1 + 1 for c, r in last.items() if r >= r1), default=0)
        if points:
            return points               # else the copy in the chart counts
    stored = [getattr(ref, "numCache", None) or getattr(ref, "strCache", None), getattr(source, "numLit", None),
              getattr(source, "strLit", None)]
    levels = getattr(getattr(source, "multiLvlStrRef", None), "multiLvlStrCache", None)
    stored += getattr(levels, "lvl", None) or []
    return max((p.idx + 1 for data in stored for p in getattr(data, "pt", None) or []), default=0)


def _series_name(wb, series, default: str) -> str:
    try:
        tx = getattr(series, "tx", None)
        if tx is None:
            return default
        str_ref = getattr(tx, "strRef", None)
        if str_ref is not None and getattr(str_ref, "f", None):
            vals = _resolve_values(wb, str_ref.f)
            if vals is None or not _has_values(vals):
                vals = _with_cache(vals, _stored_copy(str_ref.strCache))
            if vals and vals[0] is not None:
                return _stringify(vals[0])
        v = getattr(tx, "v", None)
        if v:
            return v
    except AttributeError:
        pass
    return default


def _stored_copy(data, number=lambda v: v) -> list[Any] | None:
    """The values that the chart itself holds. The file gives a place to each one."""
    points = {p.idx: p.v for p in getattr(data, "pt", None) or [] if 0 <= p.idx < SPREADSHEET_MAX_ROWS}
    if not points:
        return None
    size = min(max(getattr(data, "ptCount", None) or 0, max(points) + 1), SPREADSHEET_MAX_ROWS)
    return [number(points[i]) if i in points else None for i in range(size)]


def _has_values(values) -> bool:
    return any(_stringify(value).strip() for value in values or ())


def _with_cache(values, cached):
    """Use the chart copy for missing or empty cells, never over real cell values."""
    if values is None or not _has_values(values) and _has_values(cached):
        return cached
    return values


def _date(value, epoch=WINDOWS_EPOCH, hours=False):
    try:
        return from_excel(value, epoch, timedelta=hours) if isinstance(value, (int, float)) and not isinstance(value, bool) else value
    except (ValueError, OverflowError):         # no date that anybody can write
        return value


def _shown_date(value, code, epoch):
    value = _date(value, epoch, is_timedelta_format(code))
    if isinstance(value, (date, time)):
        return number_format.moment(value, code or "", epoch == CALENDAR_MAC_1904)
    return value


def _numbers(data, epoch, code=None) -> list[Any] | None:
    own = getattr(data, "formatCode", None)
    code = code if code and is_date_format(code) else own
    if code and is_date_format(code):
        return _stored_copy(data, lambda v: _shown_date(v, code, epoch))
    return _stored_copy(data)


class _TooLarge(Exception):
    """The data of a chart is more than the charts of a workbook can still repeat."""


def _length(value) -> int:
    """How long a value is in the text of a chart, never too low."""
    if isinstance(value, str):
        return len(value) + 8
    if isinstance(value, CellRichText):
        return 2 * len(str(value)) + 8          # with the marks of struck-out text
    if isinstance(value, int):
        return 16 + value.bit_length() // 3
    return 16 if not isinstance(value, float) or not value or 1e-9 < abs(value) < 1e12 else 340     # 1e300 is written out


def _names_of_levels(cache, room: int) -> list[str] | None:
    """Names with more than one level, "2026 / Jan". The name of a group stands at its
    first place only. Its length counts for each place before anything is joined."""
    levels = [{p.idx: p.v or "" for p in level.pt or [] if 0 <= p.idx < SPREADSHEET_MAX_ROWS} for level in cache.lvl or []]
    size = min(max([getattr(cache, "ptCount", None) or 0, *(max(level) + 1 for level in levels if level)]), SPREADSHEET_MAX_ROWS)
    for n, level in enumerate(levels):
        places = [*sorted(level), size]
        room -= 16 * (size + 60 if level else 0) + sum(len(level[at]) * (end - at if n else 1) for at, end in zip(places, places[1:]))
        if room < 0:
            raise _TooLarge
    columns = []
    for n, level in enumerate(levels):
        if not level:
            continue
        column = [level.get(i) for i in range(size)]
        for i in range(1, size if n else 0):    # the first level has a name for each place
            column[i] = column[i - 1] if column[i] is None else column[i]
        columns.append(column)
    return [" / ".join(filter(None, names)) for names in zip(*reversed(columns))] or None


def _source_values(wb, source, room: int, code: str | None = None) -> tuple[list[Any] | None, str | None]:
    """(values, reference) of one source of a series: the cells, else the copy in
    the chart. The cells can be in another file or deleted. Only ``_names_of_levels``
    makes new texts, so only it needs ``room``."""
    if source is None:
        return None, None
    for name, copy in (("numRef", "numCache"), ("strRef", "strCache")):
        ref = getattr(source, name, None)
        if ref is not None:
            values = _resolve_values(wb, ref.f, code) if ref.f else None
            stored = getattr(ref, copy, None)
            if values is None or not _has_values(values):
                cached = _numbers(stored, wb.epoch, code) if name == "numRef" else _stored_copy(stored)
                values = _with_cache(values, cached)
            return values, ref.f
    levels = getattr(source, "multiLvlStrRef", None)
    if levels is not None and levels.multiLvlStrCache is not None:
        return _names_of_levels(levels.multiLvlStrCache, room), levels.f
    return _numbers(getattr(source, "numLit", None), wb.epoch, code) or _stored_copy(getattr(source, "strLit", None)), None


def _series_data(wb, series, room: int, axis_code: str | None = None) -> tuple[list[Any] | None, list[Any] | None, bool]:
    """Return (values, categories, is_external)."""
    # Bar/line/pie series have `val` and `cat`; scatter/bubble series `yVal` and `xVal`.
    values, ref = _source_values(wb, getattr(series, "val", None) or getattr(series, "yVal", None), room)
    categories, _ = _source_values(wb, getattr(series, "cat", None), room, axis_code)
    if categories is None:
        categories, _ = _source_values(wb, getattr(series, "xVal", None), room, axis_code)
    return values, categories, values is None and "[" in (ref or "")


def _series_source_ref(series) -> str | None:
    """The cell range a series' values come from, for the chart caption."""
    try:
        val = getattr(series, "val", None) or getattr(series, "yVal", None)
        if val is not None:
            num_ref = getattr(val, "numRef", None)
            if num_ref is not None and getattr(num_ref, "f", None):
                return num_ref.f
    except AttributeError:
        pass
    return None


def _axis_label(chart, axis_attr: str) -> str | None:
    axis = getattr(chart, axis_attr, None)
    if axis is None:
        return None
    return _walk_title(getattr(axis, "title", None))


def _unit_header(name: str, unit: str | None) -> str:
    """Column header for a value column: series name with the axis title as a
    unit suffix — 'Revenue (USD millions)'. Skipped when the name already
    carries it or there is no axis title."""
    if not unit or unit.lower() in name.lower():
        return name
    return f"{name} ({unit})"


def _axis_date_format(chart, whole=None):
    for source in (chart, whole):
        fmt = getattr(getattr(source, "x_axis", None), "numFmt", None)
        if fmt is not None:
            code = getattr(fmt, "formatCode", None)
            if not getattr(fmt, "sourceLinked", False) and code and is_date_format(code):
                return code
            return None
    return None


def _render_charts(wb, chart, counts: Counts) -> list[str]:
    """One text for each kind in a chart: bars and a line are two charts in one frame,
    each with its own series and often its own axis. A strange chart must not cost the cells."""
    texts = []
    for kind in getattr(chart, "_charts", None) or [chart]:
        if kind is chart or getattr(kind, "series", None):
            try:
                texts.append(_render_chart(wb, kind, counts, whole=chart, again=bool(texts)))
            except Exception as e:  # noqa: BLE001
                logger.warning("a chart cannot be read: %s", type(e).__name__)
                texts.append(f"### Chart\n\n{_CHART_NOT_READ}")
    return texts


def _short(text: str | None) -> str | None:
    """A title that stands in full at the first kind of its chart."""
    return text[:_TITLE_AGAIN_CHARS] + "…" if text and len(text) > _TITLE_AGAIN_CHARS else text


def _render_chart(wb, chart, counts: Counts | None = None, whole=None, again: bool = False) -> str:
    """Tabularize a chart: the chart IS a view of a table, so emit the table.

    Presentation intent (type, title, source range) survives in the heading
    line — 'the author showed this as a line chart' is semantic content.
    Axis titles become column-header units; legend entries become column
    titles for multi-series charts sharing categories.

    ``counts.chart_room`` is the number of characters that the charts of a workbook can
    still repeat from its cells. A chart that needs more names its source only.
    """
    counts = counts or Counts()
    title = _walk_title(getattr(whole or chart, "title", None)) or "(untitled)"
    ctype = _chart_type(chart)
    axis_code = _axis_date_format(chart, whole)

    x_label: str | None = None
    y_label: str | None = None
    if ctype not in {"pie", "doughnut"}:
        x_label = _axis_label(chart, "x_axis") or whole and _axis_label(whole, "x_axis")
        y_label = _axis_label(chart, "y_axis")
    if again:
        title, x_label = _short(title), _short(x_label)

    series_list = list(getattr(chart, "series", None) or [])
    src = next((r for r in (_series_source_ref(s) for s in series_list) if r), None)
    heading = f"### Chart ({ctype}): {title}" + (f" — source: {src}" if src else "")
    lines = [heading]

    if not series_list:
        lines.append("")
        lines.append("_(no series)_")
        return "\n".join(lines)

    trends = [t.name for s in series_list if (t := getattr(s, "trendline", None)) and t.name]
    records = []  # (name, values, categories, is_external)
    for i, s in enumerate(series_list, 1):
        name = _series_name(wb, s, f"Series {i}")
        try:
            values, categories, is_external = _series_data(wb, s, counts.chart_room, axis_code)
        except _TooLarge:
            cost = counts.chart_room + 1
        else:
            records.append((name, values, categories, is_external))
            cost = len(name) + len(x_label or "") + len(y_label or "") + sum(
                map(_length, itertools.chain(values or (), categories or ())))
        if cost > counts.chart_room:
            logger.warning("the data of a chart is not repeated: it is too large")
            lines += ["", _CHART_DATA_TOO_LARGE]
            return "\n".join(lines)
        counts.chart_room -= cost
        counts.chart_points = max(counts.chart_points, *(_points(wb, getattr(s, part, None), counts.last_rows)
                                                         for part in ("val", "yVal", "cat", "xVal")))

    cat_keys = [tuple(_stringify(x) for x in (cs or [])) for _, _, cs, _ in records]
    all_have_data = all(v is not None for _, v, _, _ in records)
    all_have_cats = all(cs is not None and len(cs) > 0 for _, _, cs, _ in records)
    cats_equal = all_have_cats and len(set(cat_keys)) == 1
    can_fold = all_have_data and cats_equal and len(records) > 0

    lines.append("")
    if can_fold:
        cats = records[0][2] or []
        cat_header = x_label or "Category"
        header = [cat_header] + [_unit_header(name, y_label)
                                 for name, _, _, _ in records]
        lines.append("| " + " | ".join(_esc(h) for h in header) + " |")
        lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        # Excel also draws the values that have no name.
        size = max([len(cats), *(i + 1 for _, vals, _, _ in records for i in range(len(cats), len(vals)) if vals[i] is not None)])
        for i in range(size):
            row = [_stringify(cats[i]) if i < len(cats) else ""]
            for _, vals, _, _ in records:
                row.append(_stringify(vals[i]) if vals is not None and i < len(vals) else "")
            lines.append("| " + " | ".join(_esc(c) for c in row) + " |")
    else:
        for name, values, categories, is_external in records:
            if values is None:
                lines.append(f"**Series: {name}** " +
                             ("_(external reference)_" if is_external else "_(no data)_"))
                lines.append("")
                continue
            if categories:
                header = [x_label or "Category", _unit_header(name, y_label)]
                lines.append("| " + " | ".join(_esc(h) for h in header) + " |")
                lines.append("| --- | --- |")
                size = max([len(categories), *(i + 1 for i in range(len(categories), len(values)) if values[i] is not None)])
                for i in range(size):       # as above: also the values that have no name
                    cat, val = (part[i] if i < len(part) else None for part in (categories, values))
                    lines.append(f"| {_esc(_stringify(cat))} | {_esc(_stringify(val))} |")
            else:
                lines.append(f"| {_esc(_unit_header(name, y_label))} |")
                lines.append("| --- |")
                for val in values:
                    lines.append(f"| {_esc(_stringify(val))} |")
            lines.append("")
    if trends:
        lines += ["", f"Trend lines: {', '.join(trends)}"]

    return "\n".join(lines).rstrip()


def _as_xlsx(path: str, output_dir: str) -> str:
    """The file, or for .xls and .ods the copy that LibreOffice made of it."""
    if os.path.splitext(path)[1].lower() in {".xlsx", ".xlsm"}:
        return path
    converted = os.path.join(output_dir, os.path.splitext(os.path.basename(path))[0] + ".xlsx")
    return converted if os.path.exists(converted) else _convert_to_xlsx(path, output_dir)


def _picture_count(path: str) -> int:
    import zipfile
    with zipfile.ZipFile(path) as z:
        return sum("/media/" in name for name in z.namelist())


def extract_spreadsheet_media(path: str, output_dir: str,
                              max_images: int = 20, cuts: list | None = None) -> list[dict]:
    """Extract embedded pictures (xl/media) from a workbook.

    Charts are deliberately NOT handled here — they are vector XML backed by
    cell data and get tabularized by extract_spreadsheet. Pictures (pasted
    photos, logos, diagrams) are the only genuinely visual objects in a
    workbook; they come out of the container at native resolution, no
    rendering involved.

    Returns [{"path", "sheet", "index"}]; files land in output_dir/figures/.
    ``cuts`` receives one record when the workbook has more than ``max_images``.
    """
    path, in_file = _as_xlsx(path, output_dir), 0
    try:
        check_workbook_zip_size(path)
        in_file = _picture_count(path)
        if not in_file:
            return []               # saves a second load, which is slow for a big workbook
        out, cut = _in_its_place(path, "_read_media", path, output_dir, max_images, in_file)
    except Exception as e:
        logger.warning(f"media extraction: could not load workbook: {e}")
        out, cut = [], [{"sheet": None, "what": "images", "kept": 0, "total": in_file}] if in_file else []
    if cuts is not None:
        cuts += cut
    return out


def _read_media(path: str, output_dir: str, max_images: int, in_file: int) -> tuple[list[dict], list[dict]]:
    """(pictures, cuts) of extract_spreadsheet_media."""
    wb, cuts = load_book(path, cells=lambda title: _NoCells()), []
    fig_dir = os.path.join(output_dir, "figures")
    out: list[dict] = []
    try:
        for ws in wb.worksheets:
            for img in (getattr(ws, "_images", None) or []):
                if len(out) >= max_images:
                    logger.warning(
                        f"workbook carries more than {max_images} embedded images; "
                        f"extracting the first {max_images} only")
                    cuts.append({"sheet": None, "what": "images", "kept": max_images,
                                 "total": max(in_file, sum(len(getattr(w, "_images", None) or [])
                                                           for w in wb.worksheets))})
                    return out, cuts
                try:
                    data = img._data()
                except Exception as e:
                    logger.warning(f"unreadable embedded image on '{ws.title}': {e}")
                    continue
                # Normalise to a real PNG (GitLab #23). openpyxl hands back
                # the ORIGINAL bytes for gif/jpeg/png (it only converts other
                # formats), yet build_structured_json labels every figure
                # ``format: "png"`` — so a pasted JPEG shipped as mislabelled
                # JPEG bytes. Every crop_path this pipeline emits is a PNG we
                # wrote ourselves; hold embedded pictures to the same rule.
                try:
                    import io
                    from PIL import Image as _PILImage
                    with _PILImage.open(io.BytesIO(data)) as pic:
                        pic.load()
                        norm = pic.convert("RGBA") if pic.mode in ("P", "LA", "RGBA") \
                            else pic.convert("RGB")
                except Exception as e:
                    # Not decodable → it could be neither captioned nor
                    # shipped meaningfully; skip rather than emit a bad image.
                    logger.warning(f"undecodable embedded image on '{ws.title}': {e}")
                    continue
                os.makedirs(fig_dir, exist_ok=True)
                fname = f"sheet_{ws.title.replace('/', '_')}_img{len(out)}.png"
                fpath = os.path.join(fig_dir, fname)
                norm.save(fpath, "PNG")
                out.append({"path": fpath, "sheet": ws.title, "index": len(out)})
        # Pictures that openpyxl does not give: a format such as EMF, or a picture
        # in a page header. (One picture file can stand on more than one sheet.)
        if len(out) < in_file:
            cuts.append({"sheet": None, "what": "images", "kept": len(out), "total": in_file})
        return out, cuts
    finally:
        wb.close()


def read_workbook(path: str, output_dir: str) -> list[Sheet]:
    """Read every sheet of a workbook (.xlsx/.xlsm/.xls/.ods) in file order."""
    check_file(path)
    ext = os.path.splitext(path)[1].lower()
    work_path = path
    # .xlsm is the same OOXML container as .xlsx (plus a VBA macro part that
    # openpyxl ignores on read), so both load directly. Only legacy .xls and
    # .ods need a LibreOffice round-trip.
    if ext not in {".xlsx", ".xlsm"}:
        work_path = _convert_to_xlsx(path, output_dir)

    check_workbook_zip_size(work_path)
    sheets = _in_its_place(work_path, "_read_sheets", work_path, os.path.basename(path))
    if work_path != path:               # LibreOffice wrote our name for the file: a text gets it as the name of its sheet
        with open(path, "rb") as f:
            old_office = f.read(8) == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
        if old_office and any(sent_name.is_ours(sheet.name, path) for sheet in sheets):
            raise Refusal(NOT_OPENED, "not_readable")       # a damaged workbook, and its bytes were read as a text
        for sheet in sheets:
            sheet.name = sent_name.put_back(sheet.name, path)
            sheet.rows = [[sent_name.put_back(cell, path) for cell in row] for row in sheet.rows]
    return sheets


# A workbook with more XML than this is read in a process of its own: 29 MB of memory for each MB, and 0.4 s. A new process needs 0.1 s.
OWN_PROCESS_MB = 5


def _in_its_place(path: str, function: str, *args):
    """The result of the function, for a large workbook from a process of its own."""
    import zipfile
    try:
        with zipfile.ZipFile(path) as z:
            size = sum(i.file_size for i in z.infolist() if i.filename.endswith((".xml", ".vml")))
    except Exception:  # noqa: BLE001 - the function has its own error for this
        size = 0
    if size <= OWN_PROCESS_MB * 2 ** 20:
        return globals()[function](*args)
    from .rasterizer import read_large_workbook
    return read_large_workbook(function, *args)


def _read_sheets(work_path: str, name: str, whole: bool = False) -> list[Sheet]:
    """``whole``: with a cell object for each cell of the file. Else the rows after the limit are only counted, which gives
    the same sheets with less memory. When a sheet needs more of them, it is read once more with these cells, or whole."""
    if not whole:
        try:
            formulas, wanted = _formulas_without_value(work_path, whole=False), defaultdict(set)
        except Exception:  # noqa: BLE001 - the whole reading has the right error for it
            whole = True
    for _ in range(0 if whole else 4):
        sheets, stores = _read_once(work_path, name, formulas, wanted)
        if any(f.strange for f in formulas.values()) or any(cells.strange for cells in stores.values()):
            break
        missing = {title: cells.missing for title, cells in stores.items() if cells.missing}
        if not missing:
            return sheets
        for title, places in missing.items():
            wanted[title] |= places
    return _read_once(work_path, name)[0]


def _formulas_without_value(work_path: str, whole: bool) -> dict[str, dict[tuple[int, int], str]]:
    return _formula_texts(work_path, whole) if _has_formula_without_value(work_path) else {}


def _read_once(work_path: str, name: str, formulas: dict | None = None, wanted: dict | None = None) -> tuple[list[Sheet], dict[str, _Cells]]:
    """(the sheets, the cells of each). ``wanted``: {sheet: cells after the last kept row that are necessary}, None: all."""
    stores: dict[str, _Cells] = {}

    def cells(title):
        known = formulas.get(title)
        mark = ((lambda place, cell: cell.data_type != "str" and place in known and not _cell_text(cell).strip()) if known is not None
                else lambda place, cell: False)
        stores[title] = _Cells(mark, getattr(known, "last", None), wanted.get(title, frozenset()))
        return stores[title]

    try:
        with the_file_is_the_cause(NOT_OPENED):
            wb = load_book(work_path, data_only=True, cells=None if wanted is None else cells)
    except Refusal as e:
        logger.exception("the workbook %s was not opened", name)
        if has_password(work_path):
            raise Refusal(PASSWORD, "password") from e
        raise
    if not wb.sheetnames:               # an empty answer would look like an empty file
        raise Refusal("The workbook was not converted: no sheet could be read. "
                      "Open it in Excel, save it again, then convert the new file.", "not_readable")
    if formulas is None:
        formulas = _formulas_without_value(work_path, whole=True)

    try:
        pictures = _pictures_in_cells(work_path)
    except Exception as e:  # noqa: BLE001 - the cells keep the value of the file
        logger.warning("the pictures in cells cannot be read: %s", type(e).__name__)
        pictures = {}

    sheets: list[Sheet] = []
    counts = Counts()
    try:
        # wb.worksheets leaves out chart sheets; the names cover both kinds.
        for ws in (wb[name] for name in wb.sheetnames):
            for place, mark in pictures.get(ws.title, {}).items():
                where = _ONE_CELL.fullmatch(place)
                cell = getattr(ws, "_cells", {}).get((int(where[2]), column_index_from_string(where[1]))) if where else None
                if cell is not None and cell.value == "#VALUE!":
                    cell.value = mark
            sheet = read_cells(ws, formulas.get(ws.title), counts)
            sheet.charts = [text for chart in (getattr(ws, "_charts", None) or []) for text in _render_charts(wb, chart, counts)]
            total = len(sheet.charts)
            unreadable = sum(text.endswith(f"### Chart\n\n{_CHART_NOT_READ}") for text in sheet.charts)
            if unreadable:
                sheet.cut.append({"what": "charts", "kept": total - unreadable, "total": total})
            too_large = sum(text.endswith(f"\n{_CHART_DATA_TOO_LARGE}") for text in sheet.charts)
            if too_large:
                sheet.cut.append({"what": "chart_data", "kept": total - too_large, "total": total})
            if counts.chart_points > SPREADSHEET_MAX_ROWS:
                logger.warning("a chart has %d points; the first %d are kept", counts.chart_points, SPREADSHEET_MAX_ROWS)
                sheet.cut.append({"what": "chart_points", "kept": SPREADSHEET_MAX_ROWS, "total": counts.chart_points})
            counts.chart_points = 0
            sheets.append(sheet)
    finally:
        wb.close()
    try:
        for name, texts in _text_boxes(work_path).items():
            next(s for s in sheets if s.name == name).texts = texts
    except Exception as e:  # noqa: BLE001 - a strange drawing must not cost the cells
        logger.warning("the text boxes of the workbook cannot be read: %s", type(e).__name__)
        sheets[0].cut.append({"sheet": None, "what": "text_boxes", "kept": 0, "total": 1})
    pivots = _pivot_data_without_source(work_path, [s.name for s in sheets])
    if pivots:
        sheets[-1].cut.append({"sheet": None, "what": "pivot_data", "kept": 0, "total": pivots})
    return sheets, stores


def _pivot_data_without_source(path: str, sheet_names: list[str]) -> int:
    """How many hidden copies of pivot data have a source that is not a sheet of
    this workbook. Their rows are in no cell, so they are not in the text."""
    import zipfile
    count = 0
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        tables = {m for n in names if re.fullmatch(r"xl/tables/[^/]+\.xml", n)
                  for m in re.findall(r'(?:displayName|name)="([^"]*)"', z.read(n).decode("utf-8", "replace"))}
        tables |= set(re.findall(r'<definedName [^<>]*?name="([^"]*)"',
                                 z.read("xl/workbook.xml").decode("utf-8", "replace")
                                 if "xl/workbook.xml" in names else ""))
        for n in names:
            m = re.fullmatch(r"xl/pivotCache/pivotCacheDefinition(\d+)\.xml", n)
            if not m or f"xl/pivotCache/pivotCacheRecords{m[1]}.xml" not in names:
                continue
            source = re.search(r"<(?:\w+:)?worksheetSource\b[^<>]*>", z.read(n).decode("utf-8", "replace"))
            tag = source[0] if source else ""
            sheet, name = (re.search(rf'\s{key}="([^"]*)"', tag) for key in ("sheet", "name"))
            here = (sheet and html.unescape(sheet[1]) in sheet_names) or (name and html.unescape(name[1]) in tables)
            if not here or "r:id=" in tag:
                count += 1
    return count


_NO_DESCRIPTION = re.compile(r"\s*|.*\.(png|jpe?g|gif|bmp|emf|wmf|tiff?|svg|webp)|(picture|image|graphic|chart|shape)\s*\d*", re.I | re.S)


def _is_description(text: str) -> bool:
    """Programs write the name of the file, or "Picture 5", where nobody wrote a description."""
    return not _NO_DESCRIPTION.fullmatch(text)


_ONE_CELL = re.compile(r"([A-Z]{1,3})([1-9][0-9]{0,6})")


def _rich_cells(xml: bytes) -> list[tuple[str, int]]:
    """(cell, number of its rich value) for the cells of a sheet that have one."""
    found = []
    for tag in re.finditer(rb"<(?:\w+:)?c\s([^<>]*)>", xml):
        if b"vm=" in tag[1]:
            now = dict(re.findall(r"(?:^|\s)(\w+)=[\"']([^\"']*)", tag[1].decode("utf-8", "replace")))
            if now.get("r") and now.get("vm", "").isdecimal():
                found.append((now["r"], int(now["vm"])))
    return found


def _pictures_in_cells(path: str) -> dict[str, dict[str, str]]:
    """{sheet name: {cell: mark}}. Excel stores the error #VALUE! in a cell with a
    picture, for programs that do not know pictures in cells. The way to the kind of
    the value: number of the cell, metadata, rich value, its structure."""
    import zipfile

    from . import ooxml
    folder, found = "xl/richData/rdrichvalue", {}
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        if not {f"{folder}.xml", f"{folder}structure.xml", "xl/metadata.xml"} <= names:
            return {}
        kinds = [(s.get("t") or "", [k.get("n") for k in ooxml.named(s, "k")])
                 for s in ooxml.named(ooxml.read_part(z, f"{folder}structure.xml"), "s")]
        marks = []
        for value in ooxml.named(ooxml.read_part(z, f"{folder}.xml"), "rv"):
            kind, keys = kinds[int(value.get("s"))]
            text = dict(zip(keys, (v.text or "" for v in ooxml.named(value, "v")))).get("Text", "")
            marks.append(None if kind.lower() not in ("_localimage", "_webimage") else
                         f"[picture: {text.strip()}]" if _is_description(text) else "[picture]")
        metadata = ooxml.read_part(z, "xl/metadata.xml")
        types = [t.get("name") for t in ooxml.named(metadata, "metadataType")]
        future = {f.get("name"): [next((int(r.get("i")) for r in ooxml.named(bk, "rvb")), None) for bk in ooxml.named(f, "bk")]
                  for f in ooxml.named(metadata, "futureMetadata")}
        of_cell = []
        for block in ooxml.named(next(ooxml.named(metadata, "valueMetadata")), "bk"):
            rc = next(ooxml.named(block, "rc"))
            number = future.get(types[int(rc.get("t")) - 1], [])[int(rc.get("v"))]
            of_cell.append(marks[number] if number is not None else None)
        parts = ooxml.links(z, "xl/workbook.xml")
        for sheet in ooxml.named(ooxml.read_part(z, "xl/workbook.xml"), "sheet"):
            _, part = parts.get(ooxml.relation_id(sheet), ("", ""))
            for place, number in _rich_cells(z.read(part)) if part in names else ():
                if of_cell[number - 1]:
                    found.setdefault(sheet.get("name"), {})[place] = of_cell[number - 1]
    return found


def _text_boxes(path: str) -> dict[str, list[str]]:
    """{sheet name: the text of each text box or shape on it, and the description of
    each picture}. openpyxl does not read them."""
    import zipfile

    from . import ooxml
    found: dict[str, list[str]] = {}
    done = set()                        # a drawing belongs to one sheet
    with zipfile.ZipFile(path) as z:
        names, start = set(z.namelist()), "xl/workbook.xml"
        if not any(n.startswith("xl/drawings/") and n.endswith(".xml") for n in names):
            return {}
        sheets = ooxml.links(z, start)
        for sheet in ooxml.named(ooxml.read_part(z, start), "sheet"):
            _, part = sheets.get(ooxml.relation_id(sheet), ("", ""))
            for kind, drawing in ooxml.links(z, part).values():
                if not kind.endswith("/drawing") or drawing not in names or drawing in done:
                    continue
                done.add(drawing)
                for element in ooxml.each(ooxml.read_part(z, drawing)):
                    name = element.tag.rsplit("}", 1)[-1]
                    if name == "txBody":
                        text = ooxml.shape_text(element)
                    elif name == "cNvPr" and _is_description(element.get("descr") or ""):
                        text = f"Description of a picture: {element.get('descr').strip()}"
                    else:
                        continue
                    if text:
                        found.setdefault(sheet.get("name"), []).append(text)
    return found


def cut_text(sheet: Sheet) -> list[str]:
    """One sentence for each cut of a sheet, for the reader of the text."""
    where = f"Sheet {sheet.name}: " if sheet.name else ""
    out = []
    for c in sheet.cut:
        if c["what"] in {"charts", "chart_data"}:
            continue       # the chart text already carries its own sentence
        if c["what"] == "pivot_data":
            out.append(f"{c['total']} pivot tables of this workbook have a hidden copy of data that is in no sheet. "
                       "That data is not in this text.")
        elif c["what"] == "text_boxes":
            out.append("The text boxes of this workbook cannot be read. Their text is not in this text.")
        elif c["what"] == "formula_values":
            out.append(f"{where}{c['total']} formulas have no stored value in the file. "
                       f"The cells are marked with \"no stored value\".")
        else:
            out.append(f"{where}only the first {c['kept']} of {c['total']} {c['what'].replace('_', ' ')} are in this text.")
    return out


def hidden_text(sheet: Sheet) -> str | None:
    """One sentence when hidden rows or columns are part of the text."""
    if not (sheet.hidden_rows or sheet.hidden_columns):
        return None
    return (f"Sheet {sheet.name}: this text includes {sheet.hidden_rows} hidden rows "
            f"and {sheet.hidden_columns} hidden columns.")


def extract_spreadsheet(path: str, output_dir: str, cuts: list | None = None) -> str:
    """Extract a spreadsheet (.xlsx/.xlsm/.xls/.ods) to per-sheet markdown."""
    sections: list[str] = []
    sheets = read_workbook(path, output_dir)
    if cuts is not None:
        cuts.extend({"sheet": s.name, **c} for s in sheets for c in s.cut)
    pictures = _picture_count(_as_xlsx(path, output_dir))
    if pictures:
        sections.append(f"This workbook has {pictures} pictures. Their text is not in this text.")
    for sheet in sheets:
        sections.append(f"## Sheet: {sheet.name}" + (" (hidden)" if sheet.hidden else ""))
        if not sheet.rows and not sheet.charts:
            sections.append("_(empty sheet)_")
        sections += [t for t in (hidden_text(sheet), *cut_text(sheet)) if t]
        if sheet.rows:
            sections.append(markdown_table(sheet.rows))
        sections += sheet.charts
        if sheet.notes:
            sections.append("Cell notes:\n" + "\n".join(f"- {_esc(n)}" for n in sheet.notes))
        if sheet.texts:
            sections.append("Text boxes:\n" + "\n".join(f"- {_esc(t)}" for t in sheet.texts))
    return "\n\n".join(sections)
