"""A small file whose text is copied for many elements: many comments over one long
text, a merged area or a link over a whole sheet, a chart of all cells, one text in many
cells. Both numbers stand in the file, and some KB filled the memory of the server."""
import time
import tracemalloc
import zipfile
from xml.etree import ElementTree

import openpyxl
import pytest
from openpyxl.chart import BarChart, Reference

from app import msg_extract, number_format, ooxml, spreadsheet_extract, text_extract, word_text
from tests._fake_ole import FakeOle

MB = 2 ** 20


@pytest.fixture
def small():
    """Fails when the work of a test took more than 5 s or 100 MB."""
    tracemalloc.start()
    began = time.process_time()
    yield
    took, peak = time.process_time() - began, tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert took < 5 and peak < 100 * MB


def changed(path, part, change):
    """The file with one part changed."""
    with zipfile.ZipFile(path) as z:
        parts = {name: z.read(name) for name in z.namelist()}
    assert change(parts[part]) != parts[part]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in parts.items():
            z.writestr(name, change(data) if name == part else data)
    return path


def workbook(tmp_path, *after_the_cells, chart=False):
    book = openpyxl.Workbook()
    sheet = book.active
    for cell, value in {"A1": "first", "B2": 5, "B3": 6, "D9000": "last"}.items():
        sheet[cell] = value
    if chart:
        bars = BarChart()
        bars.add_data(Reference(sheet, min_col=2, min_row=2, max_row=3))
        sheet.add_chart(bars, "F4")
    path = str(tmp_path / "a.xlsx")
    book.save(path)
    if after_the_cells:
        changed(path, "xl/worksheets/sheet1.xml",
                lambda x: x.replace(b"</sheetData>", b"</sheetData>" + "".join(after_the_cells).encode()))
    return path


def read(path, tmp_path):
    return spreadsheet_extract.read_workbook(path, str(tmp_path))


def test_a_thousand_open_comments_over_a_long_text():
    starts = "".join(f'<w:commentRangeStart w:id="{n}"/>' for n in range(1000))
    text = "<w:p><w:r><w:t>" + "word  " * (MB // 6) + "</w:t></w:r></w:p>"
    root = ElementTree.fromstring(f'<w:document xmlns:w="w">{starts}{text}</w:document>')
    tracemalloc.start()
    began = time.process_time()
    words = word_text._commented_words(root)
    took, peak = time.process_time() - began, tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert took < 2 and peak < 20 * MB
    assert len(words) == 1000
    assert all(w.startswith("word word word") and len(w) > word_text._ABOUT_MAX for w in words.values())


def test_the_words_of_a_comment_are_the_same_as_before():
    root = ElementTree.fromstring(
        '<w:d xmlns:w="w"><w:t>before </w:t><w:commentRangeStart w:id="1"/><w:p><w:t> one\n </w:t><w:t> two</w:t></w:p>'
        '<w:commentRangeStart w:id="2"/><w:p><w:t>three </w:t></w:p><w:commentRangeEnd w:id="1"/><w:t>four</w:t>'
        '<w:commentRangeEnd w:id="2"/><w:t>after</w:t></w:d>')
    assert word_text._commented_words(root) == {"1": "one two three", "2": "three four"}


def test_a_merged_area_and_a_link_over_a_whole_sheet(tmp_path, small):
    path = workbook(tmp_path, '<mergeCells><mergeCell ref="A1:XFD1048576"/></mergeCells>',
                    '<hyperlinks><hyperlink ref="A1:XFD1048576" location="A1"/></hyperlinks>')
    assert read(path, tmp_path)[0].rows == [["first"]]


def test_a_merged_area_repeats_its_text_in_the_rows_and_columns_with_a_value(tmp_path):
    path = workbook(tmp_path, '<mergeCells><mergeCell ref="A1:B2"/></mergeCells>')
    assert read(path, tmp_path)[0].rows == [["first", "first", ""], ["", "6", ""], ["", "", "last"]]


def test_merged_areas_that_lie_over_each_other(tmp_path, small):
    areas = "".join(f'<mergeCell ref="A{n}:XFD{n + 9000}"/>' for n in range(1, 3000))
    assert read(workbook(tmp_path, f"<mergeCells>{areas}</mergeCells>"), tmp_path)[0].rows[0][0] == "first"


def test_a_very_long_text_in_a_large_merged_area_stays_in_its_first_cell(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(spreadsheet_extract, "_REPEAT_MAX_CHARS", 20)
    path = workbook(tmp_path, '<mergeCells><mergeCell ref="A1:D1"/></mergeCells>')
    assert read(path, tmp_path)[0].rows[0] == ["first", "", ""]
    assert "1 merged areas" in caplog.text


def test_a_chart_of_all_cells_of_a_sheet(tmp_path, small):
    path = changed(workbook(tmp_path, chart=True), "xl/charts/chart1.xml",
                   lambda x: x.replace(b"$B$3:$B$3", b"$A$1:$XFD$1048576").replace(b"$B$2:$B$3", b"$A$1:$XFD$1048576"))
    assert "first" in read(path, tmp_path)[0].charts[0]


def test_charts_that_need_too_much_room_name_their_source(tmp_path, monkeypatch):
    monkeypatch.setattr(spreadsheet_extract, "_REPEAT_MAX_CHARS", 10)
    sheet = read(workbook(tmp_path, chart=True), tmp_path)[0]
    assert "source: 'Sheet'!" in sheet.charts[0] and "too large to repeat" in sheet.charts[0]
    assert sheet.rows[1][1] == "6" or sheet.rows[2][1] == "6"


def test_one_long_text_in_many_cells_counts_for_each_cell(tmp_path, monkeypatch):
    cells = "".join(f'<row r="{r}"><c r="A{r}" t="s"><v>0</v></c></row>' for r in range(1, 1000))
    path = changed(workbook(tmp_path), "xl/worksheets/sheet1.xml",
                   lambda x: x[:x.index(b"<sheetData>")] + f"<sheetData>{cells}".encode() + x[x.index(b"</sheetData>"):])
    changed(path, "[Content_Types].xml", lambda x: x.replace(b"</Types>", (
        b'<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument'
        b'.spreadsheetml.sharedStrings+xml"/></Types>')))
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("xl/sharedStrings.xml", '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                                           f"<si><t>{'x' * 3000}</t></si></sst>")
    assert len(read(path, tmp_path)[0].rows) == 999
    monkeypatch.setattr(spreadsheet_extract, "SPREADSHEET_MAX_UNCOMPRESSED_MB", 1)
    with pytest.raises(ValueError, match="when unpacked"):
        read(path, tmp_path)


def test_all_sheets_of_a_workbook_count_together(tmp_path, monkeypatch):
    book = openpyxl.Workbook()
    for n in range(4):
        sheet = book.create_sheet(f"S{n}")
        sheet["A1"], sheet["C1"] = "x" * 1000, "last"
        sheet.merge_cells("A1:B1")
        sheet.cell(2, 2, 1)
    path = str(tmp_path / "a.xlsx")
    book.save(path)
    monkeypatch.setattr(spreadsheet_extract, "_REPEAT_MAX_CHARS", 2 * 2 * 1008)
    assert [s.rows[0][1] == "x" * 1000 for s in read(path, tmp_path) if s.rows] == [True, True, False, False]
    monkeypatch.setattr(spreadsheet_extract, "check_workbook_zip_size", lambda path: None)
    monkeypatch.setattr(spreadsheet_extract, "SPREADSHEET_MAX_UNCOMPRESSED_MB", 3000 / MB)
    with pytest.raises(ValueError, match="when unpacked"):
        read(path, tmp_path)


def test_one_long_formula_for_many_cells_counts_for_each_cell(tmp_path, monkeypatch):
    cells = "".join(f'<row r="{r}"><c r="A{r}"><f t="shared" si="0"' + (
        f' ref="A1:A999">{"+".join(["B1"] * 700)}</f>' if r == 1 else "/>") + "</c></row>" for r in range(1, 1000))
    path = changed(workbook(tmp_path), "xl/worksheets/sheet1.xml",
                   lambda x: x[:x.index(b"<sheetData>")] + f"<sheetData>{cells}".encode() + x[x.index(b"</sheetData>"):])
    assert spreadsheet_extract._shared_formula_size(path) == 999 * 2099
    monkeypatch.setattr(spreadsheet_extract, "SPREADSHEET_MAX_UNCOMPRESSED_MB", 1)
    with pytest.raises(ValueError, match="when unpacked"):
        read(path, tmp_path)


def test_a_part_with_many_links_counts_for_each_link(tmp_path, monkeypatch):
    path = str(tmp_path / "a.pptx")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("ppt/notesSlides/n.xml", "x" * 10_000)
        z.writestr("ppt/slides/_rels/s.xml.rels", '<r Target="../notesSlides/n.xml"/>' * 200)
    spreadsheet_extract.check_workbook_zip_size(path)
    monkeypatch.setattr(spreadsheet_extract, "SPREADSHEET_MAX_UNCOMPRESSED_MB", 1)
    with pytest.raises(ValueError, match="is 2 MB when unpacked"):
        spreadsheet_extract.check_workbook_zip_size(path)


def test_the_same_notes_page_many_times(tmp_path, small):
    path, kind = str(tmp_path / "a.pptx"), "http://x/"
    links = "".join(f'<R Id="r{n}" Type="{kind}notesSlide" Target="../n.xml"/>' for n in range(1000))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("ppt/presentation.xml", '<p xmlns:r="r"><sldId r:id="r1"/><sldId r:id="r2"/></p>')
        z.writestr("ppt/_rels/presentation.xml.rels", "<Rs>" + "".join(
            f'<R Id="r{n}" Type="{kind}slide" Target="slides/s{n}.xml"/>' for n in (1, 2)) + "</Rs>")
        for n in (1, 2):
            z.writestr(f"ppt/slides/s{n}.xml", "<sld/>")
            z.writestr(f"ppt/slides/_rels/s{n}.xml.rels", f"<Rs>{links}</Rs>")
        z.writestr("ppt/n.xml", f"<notes><sp><p><t>{'x' * MB}</t></p></sp></notes>")
    assert [len(slide["notes"]) for slide in ooxml.slide_notes(path)] == [MB, MB]


def test_a_csv_with_one_very_wide_line(tmp_path, small):
    path = tmp_path / "a.csv"
    path.write_text("x," * 500_000 + "\n" + "a\n" * 9000)
    rows = text_extract.read_csv(str(path)).rows
    assert len(rows) == 9001 and {len(row) for row in rows} == {spreadsheet_extract.SPREADSHEET_MAX_COLS}


def test_a_table_cell_over_very_many_columns(tmp_path):
    path = tmp_path / "a.html"
    path.write_text("<table><tr>" + "<td colspan='1000'>x</td>" * 1000 + "</tr></table>")
    assert len(text_extract.extract_html(str(path))) < 1_300_000
    path.write_text("<table><tr><td colspan='²'>five</td></tr></table>")
    assert "five" in text_extract.extract_html(str(path))


def test_a_mail_with_very_many_recipients():
    ole = FakeOle({(f"__recip_version1.0_#{n:08X}", f"__substg1.0_{kind}001F"): "a@example.com".encode("utf-16le")
                   for n in range(3000) for kind in ("3001", "3003")})
    began = time.process_time()
    assert len(msg_extract._read_message(ole, [], "cp1252", 0)["recipients"]) == 3000
    assert time.process_time() - began < 5


def test_alternatives_inside_alternatives_lose_no_text(tmp_path):
    body = "Content-Type: text/html\n\n" + "<p>word 7</p>" * 4000
    for n in range(40):
        body = (f'Content-Type: multipart/alternative; boundary="b{n}"\n\n--b{n}\nContent-Type: text/plain\n\nplain {n}\n'
                f"--b{n}\n{body}\n--b{n}--\n")
    path = tmp_path / "a.eml"
    path.write_text(f"Subject: x\n{body}")
    began = time.process_time()
    text = text_extract.extract_eml(str(path))
    assert time.process_time() - began < 5
    assert "word 7" in text and all(f"plain {n}" in text for n in range(40))


def test_a_cell_with_very_many_parts():
    from openpyxl.cell.rich_text import CellRichText, TextBlock
    from openpyxl.cell.text import InlineFont
    value = CellRichText([TextBlock(InlineFont(strike=n % 2 == 0), "word 10") for n in range(100_000)])
    began = time.process_time()
    text = spreadsheet_extract._parts_text(value, None)
    assert time.process_time() - began < 3
    assert text.startswith("~~word 10~~word 10~~word") and len(text) == 100_000 * 7 + 50_000 * 4


@pytest.mark.parametrize("code", ["# " * 500_000, "0" * 1_000_000, '"a' * 500_000, "0/" * 500_000, "[<" * 500_000])
def test_a_very_long_number_format(code):
    began = time.process_time()
    assert "5" in number_format.number(5, "5", code) and number_format.words("a", code) == "a"
    assert time.process_time() - began < 1


def test_a_cell_tag_without_an_end():
    began = time.process_time()
    assert not spreadsheet_extract._rich_cells(b"<c " + b" vm=" * 500_000)
    assert not spreadsheet_extract._rich_cells(b"<c vm='1' " * 200_000)
    assert spreadsheet_extract._rich_cells(b"<row><c r='B2' t='e' vm='3'><v>") == [("B2", 3)]
    assert time.process_time() - began < 1
