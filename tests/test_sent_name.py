"""No answer has the name of our temporary file. LibreOffice prints it where a document shows its own name."""
import json
import os
import shutil
import zipfile

import openpyxl
import pypdfium2
import pytest

from app import rasterizer, sent_name, spreadsheet_extract, text_extract
from tests.test_health_concurrency import api_client  # noqa: F401
from tests.test_refusal_words import ROUTES, _pdf, _send

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
STORED = "Pump list rev B.docx"


def _field(code, shown=STORED):
    return (f'<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> {code} </w:instrText></w:r><w:r>'
            f'<w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>{shown}</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r>')


def _docx(path, *runs, part="word/document.xml"):
    head = "http://schemas.openxmlformats.org/"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", f'<Types xmlns="{head}package/2006/content-types"><Default Extension="rels" ContentType='
                   '"application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override '
                   'PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
        z.writestr("_rels/.rels", f'<Relationships xmlns="{head}package/2006/relationships"><Relationship Id="r1" '
                   f'Type="{head}officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
        z.writestr(part, f"<w:document {W}><w:body>{''.join(f'<w:p>{run}</w:p>' for run in runs)}</w:body></w:document>")
    return str(path)


def _text(path, part="word/document.xml"):
    with zipfile.ZipFile(path) as z:
        return z.read(part).decode()


@pytest.fixture
def upload(tmp_path):
    made = []

    def make(kind, name):
        path = str(tmp_path / f"shrew_up_ab_1{kind}")
        sent_name.keep(path, name)
        made.append(path)
        return path
    yield make
    for path in made:
        sent_name.forget(path)


@pytest.mark.parametrize("route", ROUTES)
def test_the_metadata_has_the_name_that_was_sent(api_client, route):  # noqa: F811
    code, answer = _send(api_client, route, "C:\\Jobs\\Pump list.pdf", _pdf(["page 1"]))
    assert code == 200 and answer["metadata"]["file_path"] == "Pump list.pdf"
    assert "shrew_up_" not in json.dumps(answer) and not sent_name._sent


def test_a_file_that_was_not_sent_keeps_its_path():
    assert sent_name.of("/jobs/a.pdf") == "/jobs/a.pdf" and sent_name.put_back("see /jobs/a.pdf", "/jobs/a.pdf") == "see /jobs/a.pdf"


@pytest.mark.parametrize("sent, name", [("a.pdf", "a.pdf"), ("x/y/a b.pdf", "a b.pdf"), ("C:\\x\\ü 泵.pdf", "ü 泵.pdf"), ("a\r\nb\0.pdf", "ab.pdf")])
def test_the_name_has_no_folder_and_no_control_sign(upload, sent, name):
    assert sent_name.of(upload(".pdf", sent)) == name


@pytest.mark.parametrize("shown, right", [
    ("shrew_up_ab_1.doc", "Pump & Co.doc"), ("DIR/shrew_up_ab_1.doc", "Pump & Co.doc"),
    ("file://DIR/shrew_up_ab_1.doc", "Pump & Co.doc"), ("'file://DIR/shrew_up_ab_1.doc'#$Sheet", "'Pump & Co.doc'#$Sheet"),
    ("file://DIR/[shrew_up_ab_1.doc]Sheet", "[Pump & Co.doc]Sheet"), ("shrew_up_ab_1", "Pump & Co"), ("and/or shrew_up_ab_1.", "and/or Pump & Co."),
])
def test_each_form_of_our_name_is_replaced(tmp_path, upload, shown, right):
    path = upload(".doc", "Pump & Co.doc")
    shown = shown.replace("DIR", str(tmp_path))
    assert sent_name.put_back(f"File: {shown}", path) == f"File: {right}"
    assert sent_name.put_back_xml(f"<t>{shown}</t>".encode(), path) == f"<t>{right.replace('&', '&amp;')}</t>".encode()


@pytest.mark.parametrize("run", [_field("FILENAME"), _field("filename \\p"), _field(" FILENAME  \\* Caps"),
                                 f'<w:fldSimple w:instr=" FILENAME \\* Upper "><w:r><w:t>{STORED}</w:t></w:r></w:fldSimple>'])
def test_a_word_file_prints_the_name_that_stands_in_it(tmp_path, upload, run):
    """The text that the author saw. LibreOffice prints the name of the file on the disk for this command."""
    path = _docx(upload(".docx", "other.docx"), run)
    printed = rasterizer._copy_to_print(path, str(tmp_path / "out"))
    assert printed != path and STORED in _text(printed) and "filename" not in _text(printed).lower()


def test_the_words_of_a_document_are_no_command(tmp_path, upload):
    path = _docx(upload(".docx", "a.docx"), "<w:r><w:t>The FILENAME is long.</w:t></w:r>", _field("PAGE", "1"))
    assert rasterizer._copy_to_print(path, str(tmp_path)) == path


def test_an_odt_prints_the_name_that_stands_in_it(tmp_path, upload):
    path = upload(".odt", "other.odt")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("content.xml", '<a xmlns:text="urn:t"><text:p>N: <text:file-name text:display="full">P:\\Pump.odt</text:file-name>, <text:file-name/>'
                                  '</text:p></a>')
    text = _text(rasterizer._copy_to_print(path, str(tmp_path / "out")), "content.xml")
    assert "N: <text:span>P:\\Pump.odt</text:span>, <text:span/>" in text


def test_an_old_word_file_prints_the_name_that_was_sent(tmp_path, upload, monkeypatch):
    """LibreOffice writes our path into the .docx that it makes: the name that stood in the .doc is gone."""
    path = upload(".doc", "Pump <1>.doc")
    monkeypatch.setattr(rasterizer, "run_libreoffice", lambda to, src, out, **k: _docx(
        os.path.join(out, "shrew_up_ab_1.docx"), _field("FILENAME \\p", path)))
    printed = rasterizer._copy_to_print(path, str(tmp_path / "out"))
    assert "<w:t>Pump &lt;1&gt;.doc</w:t>" in _text(printed)


def test_the_name_in_an_rtf(tmp_path, upload, monkeypatch):
    path = upload(".rtf", "Pump.rtf")
    monkeypatch.setattr("app.rasterizer.run_libreoffice",
                        lambda to, src, out, **k: (tmp_path / "shrew_up_ab_1.txt").write_text("Name: shrew_up_ab_1.rtf", encoding="utf-8"))
    assert text_extract.extract_rtf(path, str(tmp_path)) == "Name: Pump.rtf"


def test_the_names_in_an_old_workbook(tmp_path, upload, monkeypatch):
    """A .xls that is a text gets its sheet name from the name of the file, as in Excel."""
    path = upload(".xls", "Export [2] 2026.xls")
    with open(path, "wb") as f:
        f.write(b"Tag\tFlow\n")

    def convert(to, src, out, **k):
        book = openpyxl.Workbook()
        book.active.title = "shrew_up_ab_1"
        book.active.append(["Tag", "Flow"])
        book.active.append(["P-101", f"'file://{path}'#$Sheet"])
        book.save(os.path.join(out, "shrew_up_ab_1.xlsx"))
    monkeypatch.setattr("app.rasterizer.run_libreoffice", convert)
    sheet, = spreadsheet_extract.read_workbook(path, str(tmp_path))
    assert sheet.name == "Export [2] 2026" and sheet.rows[1][-1] == "'Export [2] 2026.xls'#$Sheet"


@pytest.mark.skipif(not (shutil.which("libreoffice") or shutil.which("soffice")), reason="needs LibreOffice")
def test_with_libreoffice(tmp_path, upload):
    pdf = rasterizer.convert_office_to_pdf(_docx(upload(".docx", "other.docx"), "<w:r><w:t>Name:</w:t></w:r>" + _field("FILENAME \\p")), str(tmp_path))
    text = pypdfium2.PdfDocument(pdf)[0].get_textpage().get_text_bounded()
    assert STORED in text and "shrew_up" not in text


@pytest.mark.parametrize("data", [b"<w:instrText " * 80000, b"<w:instrText>" + b"a " * 500000, b'<w:fldSimple w:instr="' * 50000,
                                  b"<w:fldSimple " + b'w:instr="PAGE" ' * 60000, b"<w:instrText>" + b"FILENAMES " * 90000, b"<text:file-name " * 80000])
def test_no_part_takes_long(data):
    import time

    from app import word_text
    start = time.process_time()
    word_text._with_stored_name(data)
    assert time.process_time() - start < 2


@pytest.mark.parametrize("coding", ["utf-8", "windows-1252"])
def test_the_name_in_any_xml(upload, coding):
    """A name can have a quote, and the XML another encoding: it stays correct, and its other text the same."""
    from xml.dom.minidom import parseString
    path = upload(".docx", 'Caf\u00e9 "A" & <B>.docx')
    data = f'<?xml version="1.0" encoding="{coding}"?><a n="{sent_name._key(path)}">caf\u00e9 {path}</a>'.encode(coding)
    a = parseString(sent_name.put_back_xml(data, path)).documentElement
    assert a.getAttribute("n") == 'Caf\u00e9 "A" & <B>' and a.firstChild.data == 'caf\u00e9 Caf\u00e9 "A" & <B>.docx'
