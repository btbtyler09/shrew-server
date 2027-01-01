"""A damaged file gives its text, or a refusal with a word: a caller does not send it again. The long run (20 cuts and 20
changes of each kind, with LibreOffice) is done by hand before a release."""
import io
import os
import struct
from pathlib import Path

import openpyxl
import pytest
from PIL import Image

from app import msg_extract, rasterizer
from app.refusal import Refusal
from tests.damaged_files import damaged, mail, ole
from tests.test_health_concurrency import api_client  # noqa: F401
from tests.test_empty_answers import _pdf as _printed
from tests.test_refusal_words import CONVERT, ROUTES, _pdf, _send
from tests.test_sent_name import _docx, _field
from tests.faults import set_faults

EML = (b"From: a@example.com\r\nSubject: Pump\r\nMIME-Version: 1.0\r\nContent-Type: multipart/mixed; boundary=XX\r\n\r\n--XX\r\nContent-Type: text/plain; "
       b"charset=utf-8\r\nContent-Transfer-Encoding: base64\r\n\r\nVGhlIHB1bXAgaXMgb3Blbi4=\r\n--XX\r\nContent-Type: message/rfc822\r\n\r\nSubject: inner\r\n\r\n"
       b"The inner mail.\r\n--XX--\r\n")


def _workbook():
    book, out = openpyxl.Workbook(), io.BytesIO()
    book.active.append(["Tag", "Flow"])
    book.active.append(["P-101", 12])
    book.save(out)
    return out.getvalue()


def _picture(kind):
    out = io.BytesIO()
    Image.effect_noise((60, 50), 80).save(out, kind)
    return out.getvalue()


def _word(tmp_path):
    with open(_docx(tmp_path / "good.docx", _field("FILENAME"), "<w:del w:id='1'><w:r><w:delText>x</w:delText></w:r></w:del>"), "rb") as f:
        return f.read()


GOOD = {"msg": lambda _: mail(), "eml": lambda _: EML, "xlsx": lambda _: _workbook(), "pdf": lambda _: _pdf(["page 1", "page 2"]),
        "png": lambda _: _picture("PNG"), "tif": lambda _: _picture("TIFF"), "docx": _word,
        "doc": lambda _: ole({"WordDocument": struct.pack("<HHHHHH", 0xA5EC, 193, 0, 0, 0, 0)}), "xls": lambda _: ole({"Workbook": b"\x09\x08"})}


@pytest.mark.parametrize("kind", GOOD)
def test_a_damaged_file_has_text_or_a_word(api_client, monkeypatch, tmp_path, kind):  # noqa: F811
    """LibreOffice has a stand-in that reads each file: what stays are the parts of Shrew that open the file itself."""
    def libreoffice(to, src, out, **k):
        new = os.path.join(out, os.path.splitext(os.path.basename(src))[0] + "." + to.split(":")[0])
        if to == "xlsx":
            with open(new, "wb") as f:
                f.write(_workbook())
        elif to == "docx":
            _docx(new, "<w:r><w:t>a</w:t></w:r>")
        else:
            _printed(Path(new), [["The pump is open."]])
    monkeypatch.setattr(rasterizer, "run_libreoffice", libreoffice)
    good = GOOD[kind](tmp_path)
    for what, data in [("good", good), *damaged(good, 3, 6)]:
        code, answer = _send(api_client, CONVERT, f"a.{kind}", data)
        assert code == 200 or answer.get("reason") == "not_readable" and code == 422 and what != "good", (what, code, answer)


def test_a_mail_that_cannot_be_opened(tmp_path):
    (tmp_path / "a.msg").write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + bytes(600))
    with pytest.raises(Refusal) as error:
        msg_extract.read_msg(str(tmp_path / "a.msg"))
    assert error.value.reason == "not_readable"


def test_one_damaged_field_does_not_cost_the_mail(tmp_path):
    good, time = mail(), struct.pack("<Q", 133_000_000_000_000_000)
    assert time in good
    (tmp_path / "a.msg").write_bytes(good.replace(time, b"\xff" * 8))
    read = msg_extract.read_msg(str(tmp_path / "a.msg"))
    assert (read["subject"], read["body"], read["sent_date"]) == ("Pump P-101", "The made-up pump is open.", None)
    assert read["mails"][0]["body"] == "The inner mail."


@pytest.mark.parametrize("fault", [MemoryError(), OSError(5, "Input/output error")])
def test_a_fault_of_the_machine_is_no_fault_of_the_file(tmp_path, monkeypatch, fault):
    def broken(*args):
        raise fault
    (tmp_path / "a.msg").write_bytes(mail())
    for place in (msg_extract.olefile, "OleFileIO"), (msg_extract, "_read_message"):
        with monkeypatch.context() as m, pytest.raises(type(fault)):
            m.setattr(*place, broken)
            msg_extract.read_msg(str(tmp_path / "a.msg"))


def _with_a_damaged_part(data: bytes, part: str) -> bytes:
    """The zip is whole, but the packed bytes of one part are not."""
    import zipfile
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        at = z.getinfo(part).header_offset
    at += 30 + len(part)
    return data[:at] + b"\xff" * 40 + data[at + 40:]


def _with_a_picture_list(data: bytes) -> bytes:
    """A list of links that the reader of the cells does not need."""
    import zipfile
    out = io.BytesIO(data)
    with zipfile.ZipFile(out, "a", zipfile.ZIP_DEFLATED) as z:
        z.writestr("xl/theme/_rels/theme1.xml.rels", "".join(f'<a n="{n * 7919 % 9973}"/>' for n in range(90)))
    return out.getvalue()


@pytest.mark.parametrize("part, read", [("xl/_rels/workbook.xml.rels", False), ("xl/theme/_rels/theme1.xml.rels", True)])
def test_a_workbook_with_damaged_links(tmp_path, monkeypatch, part, read):
    from app import spreadsheet_extract as se
    path = tmp_path / "a.xlsx"
    path.write_bytes(_with_a_damaged_part(_with_a_picture_list(_workbook()), part))
    if read:
        assert se.read_workbook(str(path), str(tmp_path))[0].rows[1] == ["P-101", "12"]
    else:
        with pytest.raises(Refusal) as error:
            se.read_workbook(str(path), str(tmp_path))
        assert error.value.reason == "not_readable"
    monkeypatch.setattr(se, "SPREADSHEET_MAX_UNCOMPRESSED_MB", 0.001)       # the protection counts the other parts
    monkeypatch.setattr(se, "load_book", lambda *a, **k: pytest.fail("the workbook was read"))
    with pytest.raises(Refusal) as error:
        se.read_workbook(str(path), str(tmp_path))
    assert error.value.reason == "file_too_large"


@pytest.mark.parametrize("number, reason", [(22, "not_readable"), (5, None), (24, None)])
def test_a_wrong_place_in_a_file_is_the_fault_of_the_file(tmp_path, monkeypatch, number, reason):
    """Errno 22: a damaged table sends the reader to a place before the start of the file. 5 and 24 are the machine."""
    from app import spreadsheet_extract as se

    def broken(*a, **k):
        raise OSError(number, "x")
    path = tmp_path / "a.xlsx"
    path.write_bytes(_workbook())
    monkeypatch.setattr(se, "load_book", broken)
    with pytest.raises((Refusal, OSError)) as error:
        se.read_workbook(str(path), str(tmp_path))
    assert getattr(error.value, "reason", None) == reason


@pytest.mark.parametrize("start, refused", [(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1\0\0\x07", True), (b"Tag\tFlow\n", False)])
def test_an_old_workbook_that_was_read_as_a_text(tmp_path, monkeypatch, start, refused):
    """LibreOffice takes a damaged .xls for a text, and names the sheet as the file. Many systems export real texts as .xls."""
    from app import sent_name, spreadsheet_extract as se
    path = tmp_path / "shrew_up_ab1.xls"
    path.write_bytes(start * 9)

    def convert(to, src, out, **k):
        book = openpyxl.Workbook()
        book.active.title = "shrew_up_ab1"
        book.active.append(["x"])
        book.save(os.path.join(out, "shrew_up_ab1.xlsx"))
    monkeypatch.setattr(rasterizer, "run_libreoffice", convert)
    sent_name.keep(str(path), "Export.xls")
    try:
        if refused:
            with pytest.raises(Refusal) as error:
                se.read_workbook(str(path), str(tmp_path))
            assert error.value.reason == "not_readable"
        else:
            assert se.read_workbook(str(path), str(tmp_path))[0].name == "Export"
    finally:
        sent_name.forget(str(path))


def test_a_zip_table_with_a_strange_version(tmp_path):
    good = _workbook()
    at = good.index(b"PK\x01\x02") + 6
    (tmp_path / "a.xlsx").write_bytes(good[:at] + b"\xe7\0" + good[at + 2:])
    from app import spreadsheet_extract as se
    with pytest.raises(Refusal):
        se.read_workbook(str(tmp_path / "a.xlsx"), str(tmp_path))


def _damaged_pages(*numbers):
    data = _pdf(["page 1 alpha", "page 2 beta", "page 3 gamma"])
    places = [n for n in range(len(data)) if data.startswith(b"/Type /Page\n", n)]
    for number in numbers:
        data = data[:places[number - 1]] + b"/Type /Pagf\n" + data[places[number - 1] + 12:]
    return data


@pytest.mark.parametrize("route", ROUTES)
def test_a_damaged_page_does_not_cost_the_others(api_client, route):  # noqa: F811
    code, answer = _send(api_client, route, "a.pdf", _damaged_pages(2))
    assert code == 200 and answer["processing_log"]["failed_page_numbers"] == [2]
    note, = answer["processing_log"]["page_notes"]
    assert (note["page"], note["dpi"]) == (2, None) and "damaged" in note["note"] and note["note"] in answer["markdown"]


def test_a_damaged_page_that_nobody_asked_for(api_client):  # noqa: F811
    code, answer = _send(api_client, CONVERT, "a.pdf", _damaged_pages(2), {"pages": "3"})
    assert code == 200 and "<page 3>" in answer["markdown"] and answer["processing_log"]["page_notes"] == []


@pytest.mark.parametrize("route", ROUTES)
def test_a_pdf_with_damaged_pages_only(api_client, route):  # noqa: F811
    code, answer = _send(api_client, route, "a.pdf", _damaged_pages(1, 2, 3))
    assert answer["reason"] == "not_readable" and "Page 1 " in answer["detail"]


def test_a_damaged_page_after_a_page_that_was_stopped(tmp_path, monkeypatch):
    """The drawing goes on in a new process there: the note of the damaged page must not be lost or stand twice."""
    path = tmp_path / "a.pdf"
    path.write_bytes(_damaged_pages(1, 3))
    set_faults(monkeypatch, kill=(2, f"{tmp_path}/once"))
    images, total, sizes = rasterizer.prepare_pages(str(path), str(tmp_path), 50, 50)
    assert total == 3 and [note["page"] for note in images.notes] == [1, 3] and set(images) == {2} and set(sizes) == {1, 2, 3}


@pytest.mark.parametrize("line, shown", [
    (b"From: a@", "**From:** a@"), (b"From: Some Body <a@", "**From:** Some Body <a@"),
    (b"From: =?utf-8?q?J=C3=B6rg?= <a@", "**From:** J\u00f6rg <a@"), (b"Date: 99 xx", "**Date:** 99 xx"),
    (b"Cc: Pump Team; a@b.org", "**Cc:** Pump Team; a@b.org"),                      # not damaged, but no list for Python
    (b"To: x@y.org, b@,\r\n Pump Team <c@z.org>", "**To:** x@y.org, b@, Pump Team <c@z.org>"),
    (b"To: A <a@b.org>,\r\n B <b@c.org>", "**To:** A <a@b.org>, B <b@c.org>"), (b"From: Pump Team", '**From:** "Pump Team"')])
def test_a_line_at_the_head_of_a_mail_loses_nothing(tmp_path, line, shown):
    """Python 3.11 ends with an error for "a@", and 3.13 leaves it out: then the line comes as it stands."""
    from app.text_extract import extract_eml
    (tmp_path / "a.eml").write_bytes(line + b"\r\nContent-Type: text/plain\r\n\r\nThe pump is open.\r\n")
    text = extract_eml(str(tmp_path / "a.eml"))
    assert shown in text.splitlines() and "The pump is open." in text


def test_a_mail_that_no_reader_can_take_apart(tmp_path, monkeypatch):
    from app import text_extract

    def broken(*args):
        raise IndexError("string index out of range")
    monkeypatch.setattr(text_extract, "_walk_mail", broken)
    (tmp_path / "a.eml").write_bytes(EML)
    with pytest.raises(Refusal) as error:
        text_extract.extract_eml(str(tmp_path / "a.eml"))
    assert error.value.reason == "not_readable"


@pytest.mark.parametrize("route", ROUTES)
def test_a_damaged_page_does_not_hide_that_the_model_server_is_away(api_client, monkeypatch, route):  # noqa: F811
    """The damaged page went nowhere near the model. No page that was asked for got an answer."""
    from tests.test_health_concurrency import FakeVLMClient

    def away(*args, **kwargs):
        raise ConnectionError("no answer")
    monkeypatch.setattr(FakeVLMClient, "chat_completion", away)
    code, answer = _send(api_client, route, "a.pdf", _damaged_pages(2))
    assert answer["reason"] == "model_backend_unavailable"


def test_a_damaged_page_that_was_stopped_has_one_note(tmp_path, monkeypatch):
    path = tmp_path / "a.pdf"
    path.write_bytes(_damaged_pages(1))
    run, stops = rasterizer._run_isolated, [1]

    def stopped_at_first(name, *args, watch=None, **kwargs):
        if name == "_raster_worker" and stops:
            watch.page, watch.total = stops.pop(), 3
            raise rasterizer._PageStopped
        return run(name, *args, watch=watch, **kwargs) if watch else run(name, *args, **kwargs)
    monkeypatch.setattr(rasterizer, "_run_isolated", stopped_at_first)
    images, total, _ = rasterizer.prepare_pages(str(path), str(tmp_path), 50, 50)
    assert total == 3 and set(images) == {2, 3} and [(note["page"], note["dpi"]) for note in images.notes] == [(1, None)]
