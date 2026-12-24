"""Text of a workbook that stands in no cell: the second kind of a combined chart, data
that only the chart holds, text boxes, the description of a picture, pictures left out."""
import zipfile

import openpyxl
import pytest
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.drawing.image import Image
from PIL import Image as Picture

from app import spreadsheet_extract, text_extract
from tests.test_copied_text import changed

BOX = """<xdr:sp macro="" textlink=""><xdr:nvSpPr><xdr:cNvPr id="{n}" name="TextBox {n}"{more}/></xdr:nvSpPr>
<xdr:txBody><a:p><a:r><a:t>{text}</a:t></a:r></a:p></xdr:txBody></xdr:sp>"""


def table(sheet):
    for row in (("Month", "Leaks", "Cost in EUR"), ("Jan", 5, 558.5), ("Feb", 8, 885.5)):
        sheet.append(row)


@pytest.fixture
def combined(tmp_path):
    book = openpyxl.Workbook()
    table(book.active)
    months = Reference(book.active, min_col=1, min_row=2, max_row=3)
    bars, line = BarChart(), LineChart()
    for chart, column, title in ((bars, 2, "Count"), (line, 3, "Euro")):
        chart.add_data(Reference(book.active, min_col=column, min_row=1, max_row=3), titles_from_data=True)
        chart.set_categories(months)
        chart.y_axis.title = title
    line.y_axis.axId = 200
    bars.title = "Leaks and cost"
    bars += line
    book.active.add_chart(bars, "F2")
    book.save(tmp_path / "a.xlsx")
    return str(tmp_path / "a.xlsx")


def read(path, tmp_path):
    return spreadsheet_extract.read_workbook(path, str(tmp_path))


def test_all_kinds_of_a_combined_chart(combined, tmp_path):
    first, second = read(combined, tmp_path)[0].charts
    assert first.startswith("### Chart (bar): Leaks and cost") and "Leaks (Count)" in first and "| Feb | 8 |" in first
    assert second.startswith("### Chart (line): Leaks and cost") and "Cost in EUR (Euro)" in second
    assert "| Feb | 885.5 |" in second


def test_data_that_only_the_chart_holds(combined, tmp_path):
    def gone(xml):
        for sheet_range, kind, values in (("$B$2:$B$3", "num", "5.5 8.5"), ("$A$2:$A$3", "num", "46023 46054"), ("B1", "str", "Leaks")):
            cache = "".join(f'<pt idx="{n}"><v>{v}</v></pt>' for n, v in enumerate(values.split()))
            code = "" if kind == "str" else f"<formatCode>{'yyyy-mm-dd' if 'A' in sheet_range else 'General'}</formatCode>"
            old = f"<f>'Sheet'!{sheet_range}</f>".encode()
            assert old in xml
            xml = xml.replace(old, f"<f>[1]Gone!{sheet_range}</f><{kind}Cache>{code}<ptCount val=\"3\"/>{cache}</{kind}Cache>".encode())
        return xml
    chart = read(changed(combined, "xl/charts/chart1.xml", gone), tmp_path)[0].charts[0]
    assert "[1]Gone!" in chart and "external reference" not in chart
    assert "Leaks (Count)" in chart
    assert "| 2026-01-01 | 5.5 |" in chart and "| 2026-02-01 | 8.5 |" in chart


def test_text_boxes_and_descriptions_are_in_the_text(tmp_path):
    book = openpyxl.Workbook()
    table(book.active)
    Picture.new("RGB", (40, 40), "red").save(tmp_path / "p.png")
    book.active.add_image(Image(str(tmp_path / "p.png")), "F2")
    path = str(tmp_path / "a.xlsx")
    book.save(path)

    def drawing(xml):
        text = BOX.format(n=8, more="", text="Warning: close valve V-5 first")
        text += BOX.format(n=9, more=' descr="Arrow to pump P-8"', text="")
        end = xml.index(b"</xdr:oneCellAnchor>") if b"</xdr:oneCellAnchor>" in xml else xml.index(b"</oneCellAnchor>")
        xml = xml[:end] + text.encode() + xml[end:]
        return xml.replace(b'descr="Picture"', b'descr="Type plate of pump P-5"').replace(
            b"<wsDr ", b'<wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing" '
            b'', 1)
    changed(path, "xl/drawings/drawing1.xml", drawing)
    texts = read(path, tmp_path)[0].texts
    assert texts == ["Description of a picture: Type plate of pump P-5", "Warning: close valve V-5 first",
                     "Description of a picture: Arrow to pump P-8"]
    text = text_extract.extract_text(path, "spreadsheet", str(tmp_path))
    assert "Warning: close valve V-5 first" in text and "Type plate of pump P-5" in text


@pytest.mark.parametrize("name", ["photo04.png", "C:\\Pictures\\a b.JPG", "Picture", "Picture 5", "Chart 2", " "])
def test_a_file_name_is_no_description(name):
    assert not spreadsheet_extract._is_description(name)


def test_the_text_says_how_many_pictures_it_leaves_out(tmp_path):
    book = openpyxl.Workbook()
    table(book.active)
    for n in range(3):
        Picture.new("RGB", (40, 40), (n, 0, 0)).save(tmp_path / f"{n}.png")
        book.active.add_image(Image(str(tmp_path / f"{n}.png")), f"F{n + 2}")
    path = str(tmp_path / "a.xlsx")
    book.save(path)
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("xl/media/in_a_cell.png", b"x")
    text = text_extract.extract_text(path, "spreadsheet", str(tmp_path))
    assert "This workbook has 4 pictures. Their text is not in this text." in text
    cuts = []
    assert len(spreadsheet_extract.extract_spreadsheet_media(path, str(tmp_path), max_images=2, cuts=cuts)) == 2
    assert cuts == [{"sheet": None, "what": "images", "kept": 2, "total": 4}]


RICH = "http://schemas.microsoft.com/office/spreadsheetml/2017/richdata"


def with_rich_values(tmp_path, structures, values):
    """A workbook whose cells A1, A2, ... have the stored value #VALUE! and one rich value each."""
    path = str(tmp_path / "a.xlsx")
    openpyxl.Workbook().save(path)
    cells = "".join(f'<row r="{n}"><c r="A{n}" t="e" vm="{n}"><v>#VALUE!</v></c></row>' for n in range(1, len(values) + 1))
    cells += '<row r="9"><c r="A9" t="e"><v>#VALUE!</v></c></row>'
    changed(path, "xl/worksheets/sheet1.xml",
            lambda x: x[:x.index(b"<sheetData")] + f"<sheetData>{cells}</sheetData>".encode() + x[x.index(b"<pageMargins"):])
    each = range(len(values))
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("xl/metadata.xml", f'<metadata xmlns:x="{RICH}"><metadataTypes><metadataType name="OTHER"/>'
                   '<metadataType name="XLRICHVALUE"/></metadataTypes><futureMetadata name="XLRICHVALUE">'
                   + "".join(f'<bk><extLst><ext><x:rvb i="{n}"/></ext></extLst></bk>' for n in each) + "</futureMetadata><valueMetadata>"
                   + "".join(f'<bk><rc t="2" v="{n}"/></bk>' for n in each) + "</valueMetadata></metadata>")
        z.writestr("xl/richData/rdrichvaluestructure.xml", f'<s0 xmlns="{RICH}">{structures}</s0>')
        z.writestr("xl/richData/rdrichvalue.xml", f'<rvData xmlns="{RICH}">{"".join(values)}</rvData>')
    return path


def test_a_picture_inside_a_cell_is_no_error(tmp_path):
    path = with_rich_values(
        tmp_path, '<s t="_localImage"><k n="_rvRel:LocalImageIdentifier" t="i"/><k n="CalcOrigin" t="i"/><k n="Text" t="s"/></s>'
                  '<s t="_error"><k n="errorType" t="i"/></s><s t="_webimage"><k n="WebImageIdentifier" t="i"/></s>',
        ["<rv s='0'><v>0</v><v>5</v><v>Type plate P-5</v></rv>", "<rv s='1'><v>8</v></rv>", "<rv s='2'><v>0</v></rv>",
         "<rv s='0'><v>0</v><v>5</v><v>photo1.png</v></rv>"])
    assert read(path, tmp_path)[0].rows == [["[picture: Type plate P-5]"], ["#VALUE!"], ["[picture]"], ["[picture]"], ["#VALUE!"]]


def test_a_strange_mark_of_a_picture_costs_no_cell(tmp_path):
    path = with_rich_values(tmp_path, "<s/>", ["<rv s='7'/>"])
    assert read(path, tmp_path)[0].rows == [["#VALUE!"], ["#VALUE!"]]


def test_the_answer_says_at_its_start_how_many_pictures_it_leaves_out(tmp_path):
    from tests.test_cell_pages import Client, _convert
    book = openpyxl.Workbook()
    table(book.active)
    for n in range(22):
        Picture.new("RGB", (40, 40), (n, 0, 0)).save(tmp_path / f"{n}.png")
        book.active.add_image(Image(str(tmp_path / f"{n}.png")), f"F{n + 2}")
    book.save(tmp_path / "a.xlsx")
    text = _convert(tmp_path / "a.xlsx", tmp_path, Client('{"summary": "S"}'))["markdown"]
    assert text.index("Only 20 of 22 pictures of this workbook are in this answer.") < text.index("<table>")
