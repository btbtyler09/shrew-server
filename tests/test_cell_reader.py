"""The reader of workbooks and CSV files: what a cell says, and what was cut.

All values in this file are made up.
"""

import datetime as dt

import openpyxl
import pytest
from openpyxl.comments import Comment

from app import spreadsheet_extract as se
from app.spreadsheet_extract import read_workbook
from app.text_extract import read_csv

ACCOUNTING = '_($* #,##0.00_);_($* \\(#,##0.00\\);_($* "-"??_);_(@_)'


def _read(tmp_path, fill):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Plan"
    fill(wb, ws)
    path = tmp_path / "book.xlsx"
    wb.save(path)
    return read_workbook(str(path), str(tmp_path))


@pytest.mark.parametrize("value, number_format, text", [
    (0.155, "0.0%", "15.5%"),
    (0.15549, "0%", "15.549%"),                       # the format rounds, the text does not
    (-0.02, "0%", "-2%"),
    (7, "00000", "00007"),
    (dt.datetime(2031, 3, 4), "mm/dd/yyyy", "2031-03-04"),
    (dt.datetime(2031, 3, 4, 13, 30), "mm/dd/yyyy hh:mm", "2031-03-04T13:30:00"),
    (1234.56, "#,##0", "1234.56"),                    # shown as 1,235 by Excel
    (1234.5, '"$"#,##0.00', "$1234.50"),
    (-1234.5, '"$"#,##0.00;[Red]\\("$"#,##0.00\\)', "($1234.50)"),
    (-1234.5, "#,##0.00_);(#,##0.00)", "(1234.50)"),
    (-1234.5, "0.00;[Red]0.00", "-1234.50"),          # Excel shows no sign; the text must
    (1234.5, ACCOUNTING, "$1234.50"),
    (-1234.567, ACCOUNTING, "($1234.567)"),
    (99.5, "#,##0.00 [$€-407]", "99.50 €"),
    (99.5, "[$-409]0.00", "99.50"),                   # a language code is not a currency
    (0.30000000000000004, "General", "0.3"),
    (1234567890123, "General", "1234567890123"),
    (True, "General", "TRUE"),
])
def test_cell_text_follows_the_number_format_and_keeps_all_digits(tmp_path, value, number_format, text):
    def fill(wb, ws):
        ws.append(["Item", "Value"])
        ws.append(["x", value])
        ws["B2"].number_format = number_format
    assert _read(tmp_path, fill)[0].rows[1][1] == text


def test_formula_without_a_stored_value_is_marked_and_counted(tmp_path):
    def fill(wb, ws):
        ws.append(["Hours", "Rate", "Cost"])
        ws.append([12, 30, "=A2*B2"])
    sheet = _read(tmp_path, fill)[0]
    assert sheet.rows[1][2] == "[no stored value: =A2*B2]"
    assert sheet.cut == [{"what": "formula_values", "kept": 0, "total": 1}]


def test_hidden_sheet_rows_and_columns_are_kept_and_noted(tmp_path):
    def fill(wb, ws):
        ws.append(["a", "b", "c"])
        ws.append(["d", "e", "f"])
        ws.row_dimensions[2].hidden = True
        ws.column_dimensions["B"].hidden = True
        other = wb.create_sheet("Rates")
        other.append(["g"])
        other.sheet_state = "hidden"
    plan, rates = _read(tmp_path, fill)
    assert plan.rows == [["a", "b", "c"], ["d", "e", "f"]]
    assert (plan.hidden, plan.hidden_rows, plan.hidden_columns) == (False, 1, 1)
    assert rates.hidden and rates.rows == [["g"]]


def test_merged_cell_gives_its_value_to_the_cells_it_covers(tmp_path):
    def fill(wb, ws):
        ws.append(["Quarter 1", None, None])
        ws.append(["Jan", "Feb", "Mar"])
        ws.merge_cells("A1:C1")
    assert _read(tmp_path, fill)[0].rows[0] == ["Quarter 1"] * 3


def test_empty_rows_and_columns_are_left_out_and_order_is_kept(tmp_path):
    def fill(wb, ws):
        ws["B2"], ws["E2"], ws["B900"] = "first", "second", "third"
    assert _read(tmp_path, fill)[0].rows == [["first", "second"], ["third", ""]]


def test_cell_note_is_kept(tmp_path):
    def fill(wb, ws):
        ws["A1"] = "Total"
        ws["A1"].comment = Comment("Without the made-up option 3", "me")
    assert _read(tmp_path, fill)[0].notes == ["A1: Without the made-up option 3"]


def test_cut_rows_and_columns_are_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(se, "SPREADSHEET_MAX_ROWS", 5)
    monkeypatch.setattr(se, "SPREADSHEET_MAX_COLS", 3)

    def fill(wb, ws):
        for r in range(8):
            ws.append([f"r{r}c{c}" for c in range(4)])
    sheet = _read(tmp_path, fill)[0]
    assert sheet.cut == [{"what": "rows", "kept": 5, "total": 8},
                         {"what": "columns", "kept": 3, "total": 4}]
    assert len(sheet.rows) == 5 and len(sheet.rows[0]) == 3
    path = tmp_path / "x.csv"
    path.write_text("\n".join(",".join(f"r{r}c{c}" for c in range(4)) for r in range(8)))
    assert read_csv(str(path)).cut == sheet.cut


def test_chart_sheet_is_not_skipped(tmp_path):
    from openpyxl.chart import BarChart, Reference

    def fill(wb, ws):
        for row in (["Month", "Cost"], ["Jan", 11], ["Feb", 12]):
            ws.append(row)
        chart = BarChart()
        chart.title = "Cost by month"
        chart.add_data(Reference(ws, min_col=2, min_row=1, max_row=3), titles_from_data=True)
        wb.create_chartsheet("Picture").add_chart(chart)
    sheets = _read(tmp_path, fill)
    assert [s.name for s in sheets] == ["Plan", "Picture"]
    assert "Cost by month" in sheets[1].charts[0] and "| 12 |" in sheets[1].charts[0]


def test_pivot_caches_are_never_read(tmp_path, monkeypatch):
    from openpyxl.reader import workbook

    def refuse(self):
        raise AssertionError("the pivot caches were read")
    monkeypatch.setattr(workbook.WorkbookParser, "pivot_caches", property(refuse))
    assert _read(tmp_path, lambda wb, ws: ws.append(["a", "b"]))[0].rows == [["a", "b"]]


def test_picture_that_cannot_be_read_is_reported(tmp_path):
    import zipfile
    path = tmp_path / "book.xlsx"
    openpyxl.Workbook().save(path)
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("xl/media/image1.emf", b"not a picture that can be read")
    cuts = []
    assert se.extract_spreadsheet_media(str(path), str(tmp_path), cuts=cuts) == []
    assert cuts == [{"sheet": None, "what": "images", "kept": 0, "total": 1}]


@pytest.mark.parametrize("source, total", [
    ('<worksheetSource ref="A1:B9" sheet="Plan"/>', 0),
    ('<worksheetSource ref="A1:B9" sheet="Deleted sheet"/>', 1),
    ('<worksheetSource ref="A1:B9" sheet="Plan" r:id="rId2"/>', 1),       # another workbook
    ("", 1),                                                             # a database
])
def test_pivot_data_that_is_in_no_sheet_is_reported(tmp_path, source, total):
    import zipfile
    wb = openpyxl.Workbook()
    wb.active.title = "Plan"
    wb.active.append(["a", 1])
    path = tmp_path / "book.xlsx"
    wb.save(path)
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("xl/pivotCache/pivotCacheDefinition1.xml",
                   f'<pivotCacheDefinition><cacheSource type="worksheet">{source}</cacheSource></pivotCacheDefinition>')
        z.writestr("xl/pivotCache/pivotCacheRecords1.xml", "<pivotCacheRecords/>")
    sheet = read_workbook(str(path), str(tmp_path))[-1]
    assert sheet.cut == ([{"sheet": None, "what": "pivot_data", "kept": 0, "total": 1}] if total else [])


def _strict(source, target):
    """The same workbook as Excel saves it with "Strict Open XML Spreadsheet"."""
    import re
    import zipfile
    with zipfile.ZipFile(source) as a, zipfile.ZipFile(target, "w") as b:
        for name in a.namelist():
            data = a.read(name)
            if name.startswith("xl/") or name == "_rels/.rels":
                data = re.sub(rb'((?:xmlns(?::\w+)?|Type)=")http://schemas\.openxmlformats\.org/(?!package)(\w+)/2006/',
                              rb"\1http://purl.oclc.org/ooxml/\2/", data)
            b.writestr(name, data)


def test_a_workbook_in_the_strict_format_is_read(tmp_path):
    """openpyxl finds no sheet in such a file, and the answer was empty, with no error."""
    from datetime import date
    from openpyxl import Workbook, load_workbook
    from openpyxl.chart import BarChart, Reference
    link = "http://purl.oclc.org/ooxml/spreadsheetml/main"
    book = Workbook()
    book.iso_dates = True                                       # the strict format has its dates as text
    book.active.title = "Costs"
    for row in (["Item", "Amount", "Due"], ["Pump P-3", 1250.4, date(2031, 3, 14)], [link, -75.1, None]):
        book.active.append(row)
    chart = BarChart()
    chart.add_data(Reference(book.active, min_col=2, min_row=1, max_row=3), titles_from_data=True)
    book.active.add_chart(chart, "F2")
    book.create_sheet("Old prices").append(["Tank 007", 990])
    book["Old prices"].sheet_state = "hidden"
    book.save(tmp_path / "usual.xlsx")
    _strict(tmp_path / "usual.xlsx", tmp_path / "strict.xlsx")
    assert load_workbook(tmp_path / "strict.xlsx").sheetnames == []       # the fault of the library
    usual, strict = (read_workbook(str(tmp_path / f"{n}.xlsx"), str(tmp_path)) for n in ("usual", "strict"))
    assert strict == usual
    assert [s.name for s in strict] == ["Costs", "Old prices"] and link in str(strict[0]) and "2031-03-14" in str(strict[0])
    assert strict[0].charts and strict[1].hidden


def test_a_workbook_without_a_readable_sheet_is_an_error(tmp_path):
    import zipfile
    from openpyxl import Workbook
    Workbook().save(tmp_path / "a.xlsx")
    with zipfile.ZipFile(tmp_path / "a.xlsx") as a, zipfile.ZipFile(tmp_path / "b.xlsx", "w") as b:
        for name in a.namelist():
            b.writestr(name, a.read(name).replace(b"http://schemas.openxmlformats.org/officeDocument/2006/relationships", b"urn:unknown")
                       if name == "xl/workbook.xml" else a.read(name))
    with pytest.raises(RuntimeError, match="no sheet"):
        read_workbook(str(tmp_path / "b.xlsx"), str(tmp_path))


def _with_text_box(source, target, shape):
    """The first sheet gets a drawing with the shape."""
    import zipfile
    ns = ('xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing" '
          'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"')
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    with zipfile.ZipFile(source) as a, zipfile.ZipFile(target, "w") as b:
        for name in a.namelist():
            data = a.read(name).decode()
            if name == "xl/worksheets/sheet1.xml":
                data = data.replace("</worksheet>", f'<drawing xmlns:r="{rel}" r:id="rId1"/></worksheet>')
            b.writestr(name, data)
        b.writestr("xl/drawings/drawing1.xml", f"<xdr:wsDr {ns}><xdr:absoluteAnchor>{shape}</xdr:absoluteAnchor></xdr:wsDr>")
        b.writestr("xl/worksheets/_rels/sheet1.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   f'<Relationship Id="rId1" Type="{rel}/drawing" Target="../drawings/drawing1.xml"/></Relationships>')


@pytest.mark.parametrize("strict", [False, True])
def test_the_text_of_a_text_box_is_read(tmp_path, strict):
    from app import cell_pages
    wb = openpyxl.Workbook()
    wb.active.title = "Costs"
    wb.active.append(["Pump P-3", 990])
    wb.create_sheet("Other").append(["x"])
    wb.save(tmp_path / "a.xlsx")
    box = "<xdr:sp><xdr:txBody>{}</xdr:txBody></xdr:sp>"
    _with_text_box(tmp_path / "a.xlsx", tmp_path / "b.xlsx", "<xdr:grpSp>" + box.format(
        "<a:p><a:r><a:t>Approved by the </a:t></a:r><a:r><a:t>board</a:t></a:r></a:p><a:p><a:r><a:t>on 9 June 2031 &amp; later</a:t></a:r></a:p>")
        + box.format("<a:p/>") + "</xdr:grpSp><AlternateContent><Choice/><Fallback>"
        + box.format("<a:p><a:r><a:t>This chart is not available in your version.</a:t></a:r></a:p>") + "</Fallback></AlternateContent>")
    if strict:
        _strict(tmp_path / "b.xlsx", tmp_path / "c.xlsx")
    sheets = read_workbook(str(tmp_path / ("c.xlsx" if strict else "b.xlsx")), str(tmp_path))
    assert [s.texts for s in sheets] == [["Approved by the board\non 9 June 2031 & later"], []]
    pages, _ = cell_pages.build_pages(sheets)
    assert "Approved by the board\non 9 June 2031 & later" in str(pages[0]["semantic_chunks"][-1]["content"])


def test_text_boxes_that_cannot_be_read_cost_no_cell_and_are_named(tmp_path, monkeypatch):
    from app.spreadsheet_extract import cut_text
    monkeypatch.setattr(se, "_text_boxes", lambda path: 1 / 0)
    sheet = _read(tmp_path, lambda wb, ws: ws.append(["Pump P-3", 990]))[0]
    assert sheet.rows == [["Pump P-3", "990"]] and "text boxes" in " ".join(cut_text(sheet))
