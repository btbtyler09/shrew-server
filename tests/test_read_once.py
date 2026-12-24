"""Damaged or made-up XML with many start tags and no end: each part is read once.

A pattern like "start.*?end" searches to the end of the data again for each start. 2 MB
took more than ten minutes, `re` holds the lock of Python in that time, and nobody else
got an answer, not even from /health. As a zip, such a file has only some KB."""
import re
import time
import zipfile
from xml.etree import ElementTree

import pytest

from app import spreadsheet_extract, symbols, text_extract, word_text

SIZE = 2 * 2 ** 20
LINE = b'<a:pPr indent="5" marL="5"/>'
WORD = b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
ODF = b'<style:style style:name="a"><x fo:font-family="Symbol"/></style:style>'


def accepted(data):
    with pytest.raises(Exception, match="no element found|unclosed"):
        word_text._accepted(data)


def workbook(tmp_path, data):
    with zipfile.ZipFile(tmp_path / "a.xlsx", "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", data)
    return str(tmp_path / "a.xlsx")


@pytest.mark.parametrize("read, start, again, end", [
    (word_text.with_hanging_bullets, LINE, b"<p:sp>", b""),
    (word_text.with_hanging_bullets, b"<p:sp>" + LINE, b"<a:pPr >", b"</p:sp>"),
    (word_text.with_hanging_bullets, b"<p:sp>" + LINE, b"<a:pPr ", b"</p:sp>"),
    (word_text.with_hanging_bullets, b"<p:sp>" + LINE, b'<p:ph type="', b"</p:sp>"),
    (symbols.with_signs, b"<w:rFonts ", b'"Symbol" ', b"/>"),
    (symbols.with_signs, b"", b'<w:rFonts w:ascii="Symbol"/>', b""),
    (symbols.with_signs, b"<a:latin ", b'typeface="Symbol" ', b""),
    (symbols.with_signs, b"", b'<a:latin typeface="Symbol"/>', b""),
    (symbols.with_signs, b"<w:sym ", b'w:font="Symbol"w:char="F057"', b""),
    (symbols.with_signs, b"<text:p>Symbol", b'<style:style style:name="a">', b""),
    (symbols.with_signs, ODF + b"<text:p ", b'text:style-name="a" ', b""),
    (accepted, WORD, b"<w:t>", b""),
])
def test_many_starts_without_an_end(read, start, again, end):
    data = start + again * (SIZE // len(again)) + end
    began = time.process_time()
    read(data)
    assert time.process_time() - began < 2


@pytest.mark.parametrize("cell", [b"<c r>", b"<c r", b"<c r><v ", b"<c r><f/>"])
def test_cells_of_a_workbook_without_an_end(tmp_path, cell):
    path = workbook(tmp_path, cell * (SIZE // len(cell)))
    began = time.process_time()
    assert spreadsheet_extract._has_formula_without_value(path) is False
    assert time.process_time() - began < 2


@pytest.mark.parametrize("piece", ["![", "](", "[cid:", "![]("])
def test_a_line_of_a_mail_with_many_starts(piece):
    began = time.process_time()
    text_extract._with_other_text("the body", [piece * (SIZE // len(piece))])
    assert time.process_time() - began < 2


def test_many_comments_that_are_open_at_the_same_time():
    data = WORD + b"".join(b'<w:commentRangeStart w:id="%d"/>' % n for n in range(20_000)) + b"<w:t>word</w:t>" * 60_000
    root = ElementTree.fromstring(data + b"</w:document>")
    began = time.process_time()
    about = word_text._commented_words(root)
    assert time.process_time() - began < 2
    assert len(about) == 20_000 and about["7"].startswith("wordword")


def test_what_stands_after_a_start_without_an_end_stays():
    data = b"<p:sp>" + LINE + b"</p:sp><p:sp><p:ph/>" + LINE + b"</p:sp><p:sp>" + LINE
    assert word_text.with_hanging_bullets(data) == data.replace(
        b"<p:ph/>" + LINE, b'<p:ph/><a:pPr indent="-5" marL="10"/>')


def test_a_link_with_brackets_is_no_text_of_a_mail():
    pattern = text_extract._NO_WORDS
    assert re.sub(r"\s+", " ", pattern.sub(" ", "see [the page](http://a.example/x(1).html) now")) == "see [the page now"
