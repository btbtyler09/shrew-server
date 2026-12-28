"""The limited reader and the whole-workbook reader must agree."""
import random
import re
import zipfile
from datetime import date

import openpyxl
import pytest
from openpyxl.chart import BarChart, Reference
from openpyxl.cell.rich_text import CellRichText
from openpyxl.comments import Comment
from openpyxl.drawing.image import Image
from PIL import Image as Picture

from app import spreadsheet_extract as se


def _book(columns=1, numeric=False):
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Pump"
    for n in range(1, 41):
        sheet.cell(n, 1, n if numeric else f"Pump {n}")
        for c in range(2, columns + 1):
            sheet.cell(n, c, n * 10 + c)
    return book, sheet


def _save(book, tmp_path, change=None, part="xl/worksheets/sheet1.xml"):
    path = tmp_path / "a.xlsx"
    book.save(path)
    if change is not None:
        with zipfile.ZipFile(path) as z:
            parts = {n: z.read(n) for n in z.namelist()}
        parts[part] = change(parts[part])
        with zipfile.ZipFile(path, "w") as z:
            for name, data in parts.items():
                z.writestr(name, data)
    return str(path)


def _cut(sheet, what):
    return next(item for item in sheet.cut if item["what"] == what)


def _rows(xml):
    return re.findall(rb"<row\b.*?</row>", xml, re.S)


def _row_number(row):
    return int(re.search(rb'\br="(\d+)"', row)[1])


def _replace_rows(xml, rows):
    start = xml.index(b"<sheetData>") + len(b"<sheetData>")
    end = xml.index(b"</sheetData>")
    return xml[:start] + b"".join(rows) + xml[end:]


def _swap_order():
    order = list(range(1, 41))
    order[1], order[34] = order[34], order[1]
    return order


def _swap_rows(xml):
    rows = {_row_number(row): row for row in _rows(xml)}
    return _replace_rows(xml, [rows[n] for n in _swap_order()])


def _add_xml_cell(xml, row_number, cell):
    pattern = rb'(<row\b[^>]*\br="' + str(row_number).encode() + rb'"[^>]*>)(.*?)(</row>)'
    return re.sub(pattern, lambda m: m[1] + m[2] + cell + m[3], xml, count=1, flags=re.S)


def _add_chart(data, first, last, anchor=None):
    chart = BarChart()
    chart.title = "Pump flow"
    chart.add_data(Reference(data, min_col=1, min_row=first, max_row=last))
    (anchor or data).add_chart(chart, "C2")


def _plain_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "rows") == {"what": "rows", "kept": 10, "total": 40}
    assert sheet.rows == [[f"Pump {n}"] for n in range(1, 11)]


def _plain(tmp_path):
    book, _ = _book()
    return _save(book, tmp_path)


def _below_column(tmp_path):
    book, sheet = _book()
    sheet["B35"] = "Valve 35"
    return _save(book, tmp_path)


def _below_column_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "rows")["total"] == 40
    assert sheet.rows == [[f"Pump {n}", ""] for n in range(1, 11)]


def _empty_rows(tmp_path):
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Pump"
    for n in range(1, 41):
        sheet.cell(2 * n - 1, 1, f"Pump {n}")
    return _save(book, tmp_path)


def _hidden(tmp_path):
    book, sheet = _book(columns=3)
    for n in (2, 9, 12, 35):
        sheet.row_dimensions[n].hidden = True
    for col in ("B", "C"):
        sheet.column_dimensions[col].hidden = True
    return _save(book, tmp_path)


def _hidden_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "rows")["total"] == 40
    assert sheet.hidden_rows == 2
    assert sheet.hidden_columns == 2


def _merge_crossing_cut(tmp_path):
    book, sheet = _book(columns=2)
    sheet.merge_cells("A8:A20")
    return _save(book, tmp_path)


def _merge_crossing_cut_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "rows")["total"] == 40
    assert sheet.rows[7] == ["Pump 8", "82"]
    assert sheet.rows[8] == ["Pump 8", "92"]
    assert sheet.rows[9] == ["Pump 8", "102"]


def _merge_below(tmp_path):
    book, sheet = _book(columns=3)
    sheet.merge_cells("A20:B25")

    def change(xml):
        xml = _add_xml_cell(xml, 20, b'<c r="B20" t="inlineStr"><is><t>Valve XML</t></is></c>')
        return _add_xml_cell(xml, 21, b'<c r="A21" t="inlineStr"><is><t>Valve XML 21</t></is></c>')
    return _save(book, tmp_path, change)


def _merge_below_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "rows")["total"] == 40
    assert sheet.rows[0] == ["Pump 1", "12", "13"]
    with zipfile.ZipFile(path) as z:
        xml = z.read("xl/worksheets/sheet1.xml")
    assert b"Valve XML" in xml and b"Valve XML 21" in xml
    book = se.load_book(path)
    try:
        assert book["Pump"]["B20"].value is None
        assert book["Pump"]["A21"].value is None
    finally:
        book.close()


def _merges_empty_rows(tmp_path):
    book, sheet = _book()
    for n in range(41, 45):
        sheet.cell(n, 1, f"Pump {n}")
    sheet.merged_cells.add("A1:A3")         # merge_cells would remove the values below
    sheet.merged_cells.add("A5:A7")
    return _save(book, tmp_path)


def _merges_empty_rows_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "rows") == {"what": "rows", "kept": 10, "total": 40}
    assert sheet.rows[-1] == ["Pump 14"]


def _notes(tmp_path):
    book, sheet = _book()
    for place, text in (("A35", "Below pump"), ("A2", "Above valve"), ("A40", "Last pump"),
                        ("A10", "Edge valve"), ("B30", "Blank note")):
        sheet[place].comment = Comment(text, "Tester")
    return _save(book, tmp_path, _swap_rows)


def _notes_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "rows")["total"] == 40
    assert sheet.notes == ["A35: Below pump", "A10: Edge valve", "B30: Blank note", "A2: Above valve", "A40: Last pump"]


def _links(tmp_path):
    book, sheet = _book(columns=3)
    for place in ("D2", "D35", "D26"):
        sheet[place].hyperlink = f"https://example.invalid/{place}"
        sheet[place].value = CellRichText()
    sheet.merge_cells("A20:B25")

    def change(xml):
        assert xml.count(b'ref="D26"') == 1
        xml = xml.replace(b'ref="D26"', b'ref="B22"', 1)
        return _add_xml_cell(xml, 22, b'<c r="B22" t="inlineStr"><is /></c>')
    return _save(book, tmp_path, change)


def _links_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "rows")["total"] == 40
    with zipfile.ZipFile(path) as z:
        assert b'ref="B22"' in z.read("xl/worksheets/sheet1.xml")
    book = se.load_book(path)
    try:
        ws = book["Pump"]
        assert ws["D2"].hyperlink.target == "https://example.invalid/D2"
        assert ws["D35"].hyperlink.target == "https://example.invalid/D35"
        assert ws["A20"].hyperlink.target == "https://example.invalid/D26"
        assert ws["D2"].value == "" and ws["D35"].value == ""
    finally:
        book.close()


def _chart_all_rows(tmp_path):
    book, sheet = _book(numeric=True)
    _add_chart(sheet, 1, 40)
    return _save(book, tmp_path)


def _chart_all_rows_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "rows")["total"] == 40
    assert _cut(sheet, "chart_points") == {"what": "chart_points", "kept": 10, "total": 40}
    assert "| 10 |" in sheet.charts[0] and "| 11 |" not in sheet.charts[0]


def _chart_below_rows(tmp_path):
    book, sheet = _book(numeric=True)
    _add_chart(sheet, 20, 30)
    return _save(book, tmp_path)


def _chart_below_rows_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "chart_points") == {"what": "chart_points", "kept": 10, "total": 11}
    assert "| 20 |" in sheet.charts[0] and "| 29 |" in sheet.charts[0] and "| 30 |" not in sheet.charts[0]


def _chart_other_sheet(tmp_path):
    book, data = _book(numeric=True)
    other = book.create_sheet("Valve")
    _add_chart(data, 20, 30, other)
    return _save(book, tmp_path)


def _chart_other_sheet_check(sheets, path):
    data, other = sheets
    assert _cut(data, "rows")["total"] == 40
    assert _cut(other, "chart_points")["total"] == 11
    assert "| 20 |" in other.charts[0] and "| 29 |" in other.charts[0]


def _chart_whole_column(tmp_path):
    book, sheet = _book(numeric=True)
    _add_chart(sheet, 1, 40)

    def change(xml):
        assert xml.count(b"$A$40") == 1
        return xml.replace(b"$A$40", b"$A$1048576", 1)
    return _save(book, tmp_path, change, "xl/charts/chart1.xml")


def _chart_whole_column_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "chart_points") == {"what": "chart_points", "kept": 10, "total": 40}
    assert "| 10 |" in sheet.charts[0] and "| 11 |" not in sheet.charts[0]
    assert "$A$1048576" in sheet.charts[0]


def _formulas_above_and_below(tmp_path):
    book, sheet = _book()
    sheet["A2"] = "=1+1"
    sheet["A35"] = "=35+1"
    return _save(book, tmp_path)


def _formulas_above_and_below_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "rows")["total"] == 40
    assert _cut(sheet, "formula_values") == {"what": "formula_values", "kept": 0, "total": 2}
    assert sheet.rows[1] == ["[no stored value: =1+1]"]


def _only_formulas(tmp_path):
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Pump"
    for n in range(1, 41):
        sheet.cell(n, 1, f"={n}+1")
    return _save(book, tmp_path)


def _only_formulas_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "rows")["total"] == 40
    assert _cut(sheet, "formula_values")["total"] == 40
    assert sheet.rows[0] == ["[no stored value: =1+1]"]


def _formula_below_only(tmp_path):
    book, sheet = _book()
    sheet["A40"] = "=40+1"
    return _save(book, tmp_path)


def _formula_below_only_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "rows")["total"] == 40
    assert _cut(sheet, "formula_values")["total"] == 1
    assert sheet.rows[-1] == ["Pump 10"]


def _picture(tmp_path):
    book, sheet = _book()
    picture = tmp_path / "pixel.png"
    Picture.new("RGB", (24, 24), (20, 40, 60)).save(picture)
    sheet.add_image(Image(str(picture)), "D35")
    return _save(book, tmp_path)


def _picture_check(sheets, path):
    sheet, = sheets
    assert [p["sheet"] for p in se.extract_spreadsheet_media(path, path + ".out")] == ["Pump"]
    assert _cut(sheet, "rows")["total"] == 40
    book = se.load_book(path)
    try:
        assert book["Pump"]._images[0].anchor._from.row == 34
    finally:
        book.close()


def _blank_below(tmp_path):
    book, sheet = _book()
    sheet["B35"] = 12345
    sheet["B35"].number_format = ";;;"
    sheet["B36"] = 67890
    sheet["B36"].number_format = ";;;"
    sheet["B37"] = "   "
    sheet["B38"] = "\t"
    return _save(book, tmp_path)


def _blank_below_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "rows")["total"] == 40
    assert sheet.rows == [[f"Pump {n}", ""] for n in range(1, 11)]
    book = se.load_book(path)
    try:
        assert book["Pump"]["B35"].number_format == ";;;"
        assert book["Pump"]["B37"].value == "   "
        assert book["Pump"]["B38"].value == "\t"
    finally:
        book.close()


def _hidden_second_sheet(tmp_path):
    book, sheet = _book()
    other = book.create_sheet("Valve")
    for n in range(1, 41):
        other.cell(n, 1, f"Valve {n}")
    other.sheet_state = "hidden"
    return _save(book, tmp_path)


def _hidden_second_sheet_check(sheets, path):
    first, second = sheets
    assert [s.name for s in sheets] == ["Pump", "Valve"]
    assert [s.hidden for s in sheets] == [False, True]
    assert _cut(first, "rows")["total"] == 40
    assert _cut(second, "rows")["total"] == 40
    assert second.rows == [[f"Valve {n}"] for n in range(1, 11)]


def _unordered_duplicate_rows(tmp_path):
    book, _ = _book()

    def change(xml):
        rows = {_row_number(row): row for row in _rows(xml)}
        duplicate = re.sub(rb'<c r="A20".*?</c>', b'<c r="B20" t="inlineStr"><is><t>Valve twin</t></is></c>',
                           rows[20], count=1, flags=re.S)
        return _replace_rows(xml, [rows[n] for n in _swap_order()] + [duplicate])
    return _save(book, tmp_path, change)


def _unordered_duplicate_rows_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "rows")["total"] == 40
    assert sheet.rows[0] == ["Pump 1", ""]
    book = se.load_book(path)
    try:
        assert book["Pump"]["B20"].value == "Valve twin"
    finally:
        book.close()


def _without_places(tmp_path):
    book, _ = _book(columns=2)

    def change(xml):
        return re.sub(rb'(<(?:row|c)\b[^>]*?)\s+r="[A-Z]*\d+"', rb"\1", xml)
    return _save(book, tmp_path, change)


def _without_places_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "rows")["total"] == 40
    assert sheet.rows[0] == ["Pump 1", "12"]
    assert sheet.rows[-1] == ["Pump 10", "102"]


def _dates_and_percents(tmp_path):
    book, sheet = _book(columns=2)
    sheet["A35"] = date(2031, 2, 3)
    sheet["A35"].number_format = "yyyy-mm-dd"
    sheet["B35"] = 0.125
    sheet["B35"].number_format = "0.0%"
    sheet["A36"] = date(2032, 3, 4)
    sheet["A36"].number_format = "yyyy-mm-dd"
    sheet["B36"] = 0.5
    sheet["B36"].number_format = "0.0%"
    return _save(book, tmp_path)


def _dates_and_percents_check(sheets, path):
    sheet, = sheets
    assert _cut(sheet, "rows")["total"] == 40
    book = se.load_book(path)
    try:
        ws = book["Pump"]
        assert se._cell_text(ws["A35"]) == "2031-02-03"
        assert se._cell_text(ws["B35"]) == "12.5%"
        assert se._cell_text(ws["A36"]) == "2032-03-04"
        assert se._cell_text(ws["B36"]) == "50.0%"
    finally:
        book.close()


CASES = [
    (_plain, _plain_check),
    (_below_column, _below_column_check),
    (_empty_rows, _plain_check),
    (_hidden, _hidden_check),
    (_merge_crossing_cut, _merge_crossing_cut_check),
    (_merge_below, _merge_below_check),
    (_merges_empty_rows, _merges_empty_rows_check),
    (_notes, _notes_check),
    (_links, _links_check),
    (_chart_all_rows, _chart_all_rows_check),
    (_chart_below_rows, _chart_below_rows_check),
    (_chart_other_sheet, _chart_other_sheet_check),
    (_chart_whole_column, _chart_whole_column_check),
    (_formulas_above_and_below, _formulas_above_and_below_check),
    (_only_formulas, _only_formulas_check),
    (_formula_below_only, _formula_below_only_check),
    (_picture, _picture_check),
    (_blank_below, _blank_below_check),
    (_hidden_second_sheet, _hidden_second_sheet_check),
    (_unordered_duplicate_rows, _unordered_duplicate_rows_check),
    (_without_places, _without_places_check),
    (_dates_and_percents, _dates_and_percents_check),
]


@pytest.mark.parametrize("make,check", CASES, ids=[make.__name__[1:] for make, _ in CASES])
def test_rows_after_the_cut(make, check, tmp_path, monkeypatch):
    monkeypatch.setattr(se, "SPREADSHEET_MAX_ROWS", 10)
    monkeypatch.setattr(se, "ROWS_AFTER_THE_CUT", 0)
    path = make(tmp_path)
    limited = se._read_sheets(path, "a.xlsx")
    whole = se._read_sheets(path, "a.xlsx", whole=True)
    assert limited == whole
    check(limited, path)


def _ways(monkeypatch):
    """What the reading did: the number of cells after row 10 that it kept, one entry for each time. None: the whole file."""
    ways, once = [], se._read_once

    def read(path, name, formulas=None, wanted=None):
        sheets, stores = once(path, name, formulas, wanted)
        ways.append(None if wanted is None else sum(r > 10 for store in stores.values() for r, _ in store))
        return sheets, stores
    monkeypatch.setattr(se, "SPREADSHEET_MAX_ROWS", 10)
    monkeypatch.setattr(se, "ROWS_AFTER_THE_CUT", 0)
    monkeypatch.setattr(se, "_read_once", read)
    return ways


@pytest.mark.parametrize("make, expected", [
    (_plain, [0]), (_below_column, [0]), (_only_formulas, [0]), (_formulas_above_and_below, [0]), (_picture, [0]), (_without_places, [0]),
    (_chart_all_rows, [0]), (_chart_below_rows, [0, 10]), (_chart_other_sheet, [0, 10]),
    (_merges_empty_rows, [0, None]), (_unordered_duplicate_rows, [26, None])], ids=lambda v: getattr(v, "__name__", None))
def test_the_cells_are_kept_only_when_they_are_necessary(make, expected, tmp_path, monkeypatch):
    path, ways = make(tmp_path), _ways(monkeypatch)
    se._read_sheets(path, "a.xlsx")
    assert ways == expected


@pytest.mark.parametrize("text_at_the_end, expected", [(False, [0]), (True, [0, None])])
def test_a_long_tail_of_empty_cells_with_a_format(text_at_the_end, expected, tmp_path, monkeypatch):
    book, sheet = _book()
    for r in range(8, 41):
        for c in range(1, 5):
            sheet.cell(r, c).value = None
            sheet.cell(r, c).number_format = "0.0%"
    if text_at_the_end:
        sheet["B40"] = "Last pump"
    path, ways = _save(book, tmp_path), _ways(monkeypatch)
    monkeypatch.setattr(se, "EMPTY_CELLS_IN_A_ROW", 10)
    limited = se._read_sheets(path, "a.xlsx")
    assert ways == expected and limited == se._read_sheets(path, "a.xlsx", whole=True)
    assert len(limited[0].rows) == 7 + text_at_the_end


def test_a_formula_in_a_cell_without_attributes_gets_its_mark(tmp_path):
    book, _ = _book()
    path = _save(book, tmp_path, lambda xml: _replace_rows(xml, [b"<row><c><f>A1+1</f></c><c><v>5</v></c></row>"]))
    sheet, = se._read_sheets(path, "a.xlsx")
    assert sheet.rows == [["[no stored value: =A1+1]", "5"]] and _cut(sheet, "formula_values")["total"] == 1


def test_notes_and_links_after_the_cut(tmp_path, monkeypatch):
    """They make a new cell where the cell of the file was left out: it must not take the place of that one."""
    book, sheet = _book(columns=2, numeric=True)
    for place in ("B38", "A30", "A4", "D33", "B12", "D3"):
        sheet[place].comment = Comment(f"Note {place}", "Tester")
    sheet["B25"].hyperlink = "https://example.invalid/pump"
    sheet["B25"].value = 252
    sheet["E31"].hyperlink = "https://example.invalid/valve"
    sheet["B36"].number_format = ";;;"
    chart = BarChart()
    chart.add_data(Reference(sheet, min_col=2, min_row=24, max_row=27))
    sheet.add_chart(chart, "G2")
    path, ways = _save(book, tmp_path), _ways(monkeypatch)
    limited = se._read_sheets(path, "a.xlsx")
    assert limited == se._read_sheets(path, "a.xlsx", whole=True) and None not in ways[:-1]
    assert "| 252 |" in limited[0].charts[0] and len(limited[0].notes) == 6 and _cut(limited[0], "rows")["total"] == 40


@pytest.mark.parametrize("seed", range(25))
def test_random_workbooks(seed, tmp_path, monkeypatch):
    path = random_book(random.Random(seed), tmp_path)
    monkeypatch.setattr(se, "SPREADSHEET_MAX_ROWS", 10)
    monkeypatch.setattr(se, "ROWS_AFTER_THE_CUT", 0)
    monkeypatch.setattr(se, "EMPTY_CELLS_IN_A_ROW", 5 if seed % 2 else 1000)
    assert se._read_sheets(path, "a.xlsx") == se._read_sheets(path, "a.xlsx", whole=True)


def random_book(rnd, tmp_path):
    book = openpyxl.Workbook()
    book.active.title = "Pump"
    for sheet in (book.active, book.create_sheet("Valve")):
        for r in range(1, rnd.randint(5, 45)):
            for c in range(1, rnd.randint(1, 5)):
                value = rnd.choice([None, None, r * c, r / 8, f"Pump {r}", " ", "=1+1", True, date(2031, 1, 1 + r % 28)])
                cell = sheet.cell(r, c, value)
                cell.number_format = rnd.choice(["General"] * 6 + [";;;", "0.0%"])
            sheet.row_dimensions[r].hidden = rnd.random() < 0.1
        for _ in range(rnd.randint(0, 3)):
            r, c = rnd.randint(1, 40), rnd.randint(1, 4)
            area = f"{chr(64 + c)}{r}:{chr(64 + c + rnd.randint(0, 2))}{r + rnd.randint(1, 9)}"
            sheet.merged_cells.add(area)
        for _ in range(rnd.randint(0, 5)):
            cell = sheet.cell(rnd.randint(1, 45), rnd.randint(1, 6))
            if rnd.random() < 0.5:
                cell.comment = Comment(f"Note {cell.coordinate}", "Tester")
            else:
                value = cell.value
                cell.hyperlink = "https://example.invalid/a"
                cell._value = value
        if rnd.random() < 0.6:
            first = rnd.randint(1, 35)
            _add_chart(book.active, first, first + rnd.randint(1, 30), sheet)
    return _save(book, tmp_path)
