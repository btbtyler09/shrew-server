"""Tracked changes and comments. LibreOffice draws deleted and new text side by side: 45 changed to 54 is read as 4554."""

import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pypdfium2
import pytest

from app import rasterizer, word_text
from tests.test_empty_answers import BODY, Client, _convert, _pdf, _reply, production_contract  # noqa: F401

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
STRICT = "http://purl.oclc.org/ooxml/wordprocessingml/main"
WHO = 'w:id="1" w:author="Reviewer &gt; One" w:date="2026-12-23T14:05:00Z"'


def run(text, tag="t"):
    return f'<w:r><w:{tag} xml:space="preserve">{text}</w:{tag}></w:r>'


def deleted(text):
    return f"<w:del {WHO}>{run(text, 'delText')}</w:del>"


def inserted(text):
    return f"<w:ins {WHO}>{run(text)}</w:ins>"


def para(*parts, mark="", style=""):
    mark = f"<w:rPr><w:{mark} {WHO}/></w:rPr>" if mark else ""
    return f"<w:p><w:pPr>{style}{mark}</w:pPr>{''.join(parts)}</w:p>"


def docx(path, body, more=None, ns=W):
    files = {"word/document.xml": f'<w:document xmlns:w="{W}"><w:body>{body}</w:body></w:document>', **(more or {})}
    with zipfile.ZipFile(path, "w") as z:
        for name, text in files.items():
            z.writestr(name, ('<?xml version="1.0" encoding="UTF-8"?>' + text).replace(W, ns))
    return path


def odt(path, body, changes=""):
    names = "".join(f' xmlns:{p}="urn:oasis:names:tc:opendocument:xmlns:{n}:1.0"' for p, n in (("office", "office"), ("text", "text")))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/vnd.oasis.opendocument.text")
        z.writestr("content.xml", f'<office:document-content{names} xmlns:dc="http://purl.org/dc/elements/1.1/"><office:body><office:text>'
                                  f"{changes}{body}</office:text></office:body></office:document-content>")
    return path


def paragraphs(path, part="word/document.xml"):
    xml = zipfile.ZipFile(path).read(part).decode()
    ET.fromstring(xml)          # still an XML file
    return [re.sub(r"<[^>]*>", "", p) for p in re.findall(r"<(?:w|text):p\b.*?</(?:w|text):p>", xml, re.DOTALL)]


CHANGED = para(run("Set the torque to "), deleted("45"), inserted("54"), run(" N·m."))


@pytest.mark.parametrize("ns", [W, STRICT])
@pytest.mark.parametrize("body, right", [
    (CHANGED, ["Set the torque to 54 N·m."]),
    (para(run("11.0 bar"), deleted(", at most 11.5 bar"), run(" in all tests.")), ["11.0 bar in all tests."]),
    # An inserted text that somebody deleted again.
    (para(run("a "), f"<w:ins {WHO}>{deleted('77')}{run('b')}</w:ins>"), ["a b"]),
    # Moved text stands at its new place only.
    (para(f"<w:moveFrom {WHO}>{run('moved 8')}</w:moveFrom>", run("one")) + para(run("two "), f"<w:moveTo {WHO}>{run('moved 8')}</w:moveTo>"),
     ["one", "two moved 8"]),
    # A deleted paragraph is gone: as an empty paragraph it would keep its list number, and the next numbers would be wrong.
    (para(run("first")) + para(deleted("second"), mark="del", style="<w:numPr/>") + para(run("third")), ["first", "third"]),
    # Only the end of the paragraph is deleted: the two become one.
    (para(run("Set the torque "), mark="del") + para(run("to 54 N·m.")), ["Set the torque to 54 N·m."]),
    (para(run("a "), mark="del") + para(run("b "), mark="del") + para(run("c")), ["a b c"]),
    # The last paragraph of a cell stays, or Word and LibreOffice cannot read the table.
    ("<w:tbl><w:tr><w:tc>" + para(deleted("old"), mark="del") + "</w:tc></w:tr></w:tbl>" + para(run("end")), ["", "end"]),
    ("<w:tbl><w:tr><w:trPr><w:del " + WHO + "/></w:trPr><w:tc>" + para(deleted("row 1")) + "</w:tc></w:tr><w:tr><w:tc>"
     + para(run("row 2")) + "</w:tc></w:tr></w:tbl>", ["row 2"]),
])
def test_the_text_is_as_it_is_after_the_changes(tmp_path, body, right, ns):
    path = docx(tmp_path / "a.docx", body, ns=ns)
    assert word_text.has_changes(str(path))
    word_text.accept_changes(str(path), str(tmp_path / "b.docx"))
    assert paragraphs(tmp_path / "b.docx") == right
    assert not word_text.has_changes(str(tmp_path / "b.docx"))


def test_everything_else_in_the_file_stays_byte_for_byte(tmp_path):
    rest = '<mc:X xmlns:mc="urn:x" mc:Ignorable="w14"/><!-- a > b --><w:p a=\'x>"y\'><w:r><w:rPr><w:insideH/></w:rPr><w:t>é &lt; 5</w:t></w:r></w:p>'
    path = docx(tmp_path / "a.docx", rest + CHANGED, {"word/media.xml": "<x/>", "word/header1.xml": f'<w:hdr xmlns:w="{W}">{CHANGED}</w:hdr>'})
    word_text.accept_changes(str(path), str(tmp_path / "b.docx"))
    a, b = zipfile.ZipFile(path), zipfile.ZipFile(tmp_path / "b.docx")
    assert a.namelist() == b.namelist() and a.read("word/media.xml") == b.read("word/media.xml")
    assert rest in b.read("word/document.xml").decode()
    assert paragraphs(tmp_path / "b.docx", "word/header1.xml") == ["Set the torque to 54 N·m."]


ODT_CHANGES = ('<text:tracked-changes><text:changed-region><text:deletion><text:p>45</text:p></text:deletion></text:changed-region></text:tracked-changes>')
ODT_BODY = ('<text:p>Set the torque to <text:change text:change-id="a"/><text:change-start text:change-id="b"/>54<text:change-end text:change-id="b"/> N·m.</text:p>')


def test_tracked_changes_in_an_odt_file(tmp_path):
    path = odt(tmp_path / "a.odt", ODT_BODY, ODT_CHANGES)
    assert word_text.has_changes(str(path))
    word_text.accept_changes(str(path), str(tmp_path / "b.odt"))
    assert paragraphs(tmp_path / "b.odt", "content.xml") == ["Set the torque to 54 N·m."]
    assert zipfile.ZipFile(tmp_path / "b.odt").namelist()[0] == "mimetype"


@pytest.mark.parametrize("make", [lambda p: docx(p, para(run("no changes, w:del in the text"))), lambda p: odt(p, "<text:p>no changes</text:p>")])
def test_a_file_without_changes(tmp_path, make):
    assert not word_text.has_changes(str(make(tmp_path / "a.docx")))


# --- the whole conversion ---------------------------------------------------------------------------------------

COMMENTS = {"word/comments.xml": f'<w:comments xmlns:w="{W}"><w:comment w:id="4" w:author="R. One"><w:p>{run("Is this S0-O5B8")}{run(" or 5?")}</w:p></w:comment>'
                                 f'<w:comment w:id="5" w:author="R. Two"><w:p>{run("Yes.")}</w:p></w:comment></w:comments>'}
COMMENTED = f'<w:p><w:commentRangeStart w:id="4"/>{run("Order 88 seals")}<w:commentRangeEnd w:id="4"/>{run(".")}</w:p>'


@pytest.fixture
def office(monkeypatch):
    """A stand-in for LibreOffice: a PDF with two pages, or the .docx that lies beside an old .doc."""
    calls = []

    def fake(convert_to, src, outdir, **kwargs):
        src = Path(src)
        calls.append((convert_to, src.suffix, word_text.has_changes(str(src)) if zipfile.is_zipfile(src) else None))
        if convert_to == "docx":
            shutil.copy(src.with_suffix(".new"), Path(outdir) / f"{src.stem}.docx")
        else:
            _pdf(Path(outdir) / f"{src.stem}.pdf", [BODY, BODY])
    monkeypatch.setattr(rasterizer, "run_libreoffice", fake)
    return calls


def test_a_word_file_with_changes_says_so_and_libreoffice_does_not_see_them(tmp_path, office):
    answer = _convert(docx(tmp_path / "a.docx", CHANGED + COMMENTED, COMMENTS), tmp_path, Client(_reply(BODY)))
    first, second = answer["markdown"].split("</page 1>")
    assert "## Tracked changes" in first and "The text here is the text after the changes." in first
    assert "## Comments" in second and "R. One, about “Order 88 seals”: Is this S0-O5B8 or 5?" in second and "R. Two: Yes." in second
    assert office == [("pdf", ".docx", False)]
    assert answer["processing_log"]["content_cut"] == [{"sheet": None, "what": "tracked_changes", "kept": 0, "total": 1}]


def test_an_old_word_file_is_read_through_a_new_one(tmp_path, office):
    docx(tmp_path / "a.new", CHANGED + COMMENTED, COMMENTS)
    (tmp_path / "a.doc").write_bytes(b"an old file")
    answer = _convert(tmp_path / "a.doc", tmp_path, Client(_reply(BODY)))
    assert "## Tracked changes" in answer["markdown"] and "Is this S0-O5B8 or 5?" in answer["markdown"]
    assert [c[0] for c in office] == ["docx", "pdf"] and office[1][2] is False


def test_an_old_word_file_without_changes_is_printed_itself(tmp_path, office):
    docx(tmp_path / "a.new", para(run("text")))
    (tmp_path / "a.doc").write_bytes(b"an old file")
    answer = _convert(tmp_path / "a.doc", tmp_path, Client(_reply(BODY)))
    assert office == [("docx", ".doc", None), ("pdf", ".doc", None)]
    assert "Tracked changes" not in answer["markdown"] and "Comments" not in answer["markdown"]


def test_comments_in_an_odt_file(tmp_path, office):
    body = '<text:p><office:annotation><dc:creator>R. One</dc:creator><dc:date>2026</dc:date><text:p>Is this 5?</text:p></office:annotation>a</text:p>'
    answer = _convert(odt(tmp_path / "a.odt", body), tmp_path, Client(_reply(BODY)))
    assert "R. One: Is this 5?" in answer["markdown"]


def test_changes_that_cannot_be_accepted_are_named_in_the_text(tmp_path, office, monkeypatch):
    def broken(*args):
        raise ValueError("x")
    monkeypatch.setattr(word_text, "accept_changes", broken)
    answer = _convert(docx(tmp_path / "a.docx", CHANGED), tmp_path, Client(_reply(BODY)))
    assert BODY[0] in answer["markdown"] and "Deleted and new text can stand side by side" in answer["markdown"]


def test_a_word_file_that_cannot_be_read_is_still_converted_and_named(tmp_path, office):
    (tmp_path / "a.docx").write_bytes(b"not a zip file")
    answer = _convert(tmp_path / "a.docx", tmp_path, Client(_reply(BODY)))
    assert BODY[0] in answer["markdown"]
    assert answer["processing_log"]["content_cut"] == [{"sheet": None, "what": "changes_and_comments", "kept": 0, "total": 1}]


@pytest.mark.skipif(shutil.which("libreoffice") is None, reason="needs LibreOffice")
@pytest.mark.parametrize("kind", ["docx", "doc", "odt"])
def test_libreoffice_shows_the_new_number_only(tmp_path, kind):
    types = ('<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" '
             'ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Override PartName="/word/document.xml" '
             'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
    rels = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="r1" Type='
            '"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
    path = docx(tmp_path / "a.docx", CHANGED, {"[Content_Types].xml": types, "_rels/.rels": rels})
    if kind != "docx":
        rasterizer.run_libreoffice(kind, str(path), str(tmp_path))
        path = tmp_path / f"a.{kind}"
    (tmp_path / "out").mkdir()
    pdf = rasterizer.convert_office_to_pdf(str(path), str(tmp_path / "out"))
    text = pypdfium2.PdfDocument(pdf)[0].get_textpage().get_text_bounded()
    assert "Set the torque to 54 N·m." in text and "45" not in text


def test_a_large_picture_part_is_not_read_into_memory(tmp_path):
    import tracemalloc
    source = docx(tmp_path / "a.docx", para(run("Flow is "), deleted("45"), inserted("54")))
    with zipfile.ZipFile(source, "a", zipfile.ZIP_DEFLATED) as z, z.open("word/media/image1.bmp", "w") as part:
        for _ in range(60):
            part.write(bytes(2 ** 20))
    tracemalloc.start()
    try:
        word_text.accept_changes(str(source), str(tmp_path / "b.docx"))
        most = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert most < 10 * 2 ** 20
    with zipfile.ZipFile(source) as before, zipfile.ZipFile(tmp_path / "b.docx") as after:
        assert after.testzip() is None and before.namelist() == after.namelist()
        old, new = (z.getinfo("word/media/image1.bmp") for z in (before, after))
        assert (old.file_size, old.CRC, old.compress_type) == (new.file_size, new.CRC, new.compress_type)


def test_a_file_that_is_too_large_when_unpacked_is_not_copied(tmp_path, monkeypatch, caplog):
    from app import spreadsheet_extract
    source = docx(tmp_path / "a.docx", para(run("Flow is "), deleted("45"), inserted("54")), {"word/notes.xml": "<a>" + "b" * 2 ** 21 + "</a>"})
    monkeypatch.setattr(spreadsheet_extract, "SPREADSHEET_MAX_UNCOMPRESSED_MB", 1)
    monkeypatch.setattr(word_text, "has_changes", lambda path: pytest.fail("the file was read"))
    assert rasterizer._copy_to_print(str(source), str(tmp_path)) == str(source)
    assert not rasterizer.changes_were_accepted(str(tmp_path)) and "no copy without tracked changes" in caplog.text
