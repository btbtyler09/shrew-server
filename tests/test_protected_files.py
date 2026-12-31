"""Made-up files that need a reason when their contents are locked."""
import io

import pytest
from openpyxl import Workbook
from pypdf.constants import UserAccessPermissions

from app import rasterizer
from app import spreadsheet_extract as sheets
from app.password import has_password
from app.refusal import Refusal
from tests.damaged_files import ole


def _reason(path):
    from app.protected_files import protection_reason
    return protection_reason(str(path))


def _pdf(path, pages=1, attachment=None, encrypt=None, label=False):
    objects = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: ("<< /Type /Pages /Kids [%s] /Count %d >>" % (" ".join(f"{n} 0 R" for n in range(3, pages + 3)), pages)).encode(),
    }
    for number in range(3, pages + 3):
        objects[number] = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>"
    extra = ""
    if attachment:
        name, relationship = attachment
        spec, payload = pages + 3, pages + 4
        relation = f" /AFRelationship {relationship}" if relationship else ""
        objects[spec] = (f"<< /Type /Filespec /F ({name}) /UF ({name}){relation} "
                         f"/EF << /F {payload} 0 R >> >>").encode()
        objects[payload] = b"<< /Length 4 /Type /EmbeddedFile >>\nstream\nmade\nendstream"
        objects[1] = (b"<< /Type /Catalog /Pages 2 0 R /AF [" + f"{spec} 0 R".encode() +
                      b"] /Names << /EmbeddedFiles << /Names [(" + name.encode() +
                      f") {spec} 0 R] >> >> >>".encode())
        extra = ""
    if encrypt:
        number = max(objects) + 1
        objects[number] = encrypt
        extra += f" /Encrypt {number} 0 R"
    if label:
        number = max(objects) + 1
        objects[number] = b"<< /MSIP_Label_11111111-2222-3333-4444-555555555555_Enabled (true) >>"
        extra += f" /Info {number} 0 R"
    out = bytearray(b"%PDF-1.7\n")
    places = {}
    for number, body in sorted(objects.items()):
        places[number] = len(out)
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    start = len(out)
    out += f"xref\n0 {max(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    for number in range(1, max(objects) + 1):
        out += (f"{places[number]:010d} 00000 n \n".encode() if number in places else b"0000000000 65535 f \n")
    out += f"trailer\n<< /Size {max(objects) + 1} /Root 1 0 R{extra} >>\nstartxref\n{start}\n%%EOF\n".encode()
    path.write_bytes(out)


def _limits_pdf(path):
    from pypdf import PdfWriter
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.encrypt("", "made-up-owner", permissions_flag=UserAccessPermissions(0))
    with path.open("wb") as handle:
        writer.write(handle)


def _compound(path, parts):
    path.write_bytes(ole(parts))


def _certificate_info(password=False):
    keys = b'<keyEncryptor uri="made-up/keyEncryptor/certificate"/>'
    if password:
        keys += b'<keyEncryptor uri="made-up/keyEncryptor/password"/>'
    return b"<encryption><keyEncryptors>" + keys + b"</keyEncryptors></encryption>"


def test_encrypted_payload_attachment_is_rights_protected(tmp_path):
    path = tmp_path / "cover.pdf"
    _pdf(path, attachment=("locked.bin", "/EncryptedPayload"))
    assert _reason(path) == "rights_protected"


def test_protected_pdf_name_is_rights_protected(tmp_path):
    path = tmp_path / "cover.pdf"
    _pdf(path, attachment=("MicrosoftIRMServices Protected PDF.pdf", None))
    assert _reason(path) == "rights_protected"


def test_long_pdf_with_attachment_is_not_refused(tmp_path):
    path = tmp_path / "real.pdf"
    _pdf(path, pages=4, attachment=("MicrosoftIRMServices Protected PDF.pdf", "/EncryptedPayload"))
    assert _reason(path) is None


@pytest.mark.parametrize("handler, reason", [("/MicrosoftIRMServices", "rights_protected"), ("/Adobe.PubSec", "certificate")])
def test_pdf_encryption_handler_has_its_own_reason(tmp_path, handler, reason):
    path = tmp_path / "locked.pdf"
    _pdf(path, encrypt=f"<< /Filter {handler} /V 1 /R 2 >>".encode())
    assert _reason(path) == reason


def test_new_office_rights_storage_is_refused(tmp_path):
    path = tmp_path / "locked.docx"
    _compound(path, {
        "\x06DataSpaces/TransformInfo/DRMEncryptedTransform/encrypted": b"made up",
        "EncryptedPackage": b"made up",
    })
    assert _reason(path) == "rights_protected"


def test_old_office_rights_stream_is_refused(tmp_path):
    path = tmp_path / "locked.doc"
    _compound(path, {"\tDRMContent": b"made up", "WordDocument": b"made up"})
    assert _reason(path) == "rights_protected"


def test_office_certificate_without_password_is_certificate(tmp_path):
    path = tmp_path / "locked.xlsx"
    _compound(path, {"EncryptedPackage": b"made up", "EncryptionInfo": _certificate_info()})
    assert _reason(path) == "certificate"


def test_office_certificate_with_password_stays_password(tmp_path):
    path = tmp_path / "locked.xlsx"
    _compound(path, {"EncryptedPackage": b"made up", "EncryptionInfo": _certificate_info(True)})
    assert _reason(path) is None
    assert has_password(str(path))


@pytest.mark.parametrize("attachment", [None, ("notes.txt", None)])
def test_an_ordinary_pdf_is_looked_at_to_its_end_and_drawn(tmp_path, attachment):
    """``protection_reason`` hides each fault. A look that breaks off would find nothing in any file."""
    from app.protected_files import _pdf as look

    path = tmp_path / "ordinary.pdf"
    _pdf(path, attachment=attachment)
    assert look(str(path)) is None
    images, total, _ = rasterizer.prepare_pages(str(path), str(tmp_path / "out"))
    assert total == len(images) == 1


def test_limits_only_pdf_is_not_refused(tmp_path):
    path = tmp_path / "limits.pdf"
    _limits_pdf(path)
    assert _reason(path) is None
    document = rasterizer._open_pdf(str(path))
    try:
        assert len(document) == 1
    finally:
        document.close()


def test_label_only_pdf_is_not_refused(tmp_path):
    path = tmp_path / "label.pdf"
    _pdf(path, label=True)
    assert _reason(path) is None


def test_protected_sheet_is_not_refused(tmp_path):
    path = tmp_path / "sheet.xlsx"
    book = Workbook()
    book.active["A1"] = "made-up cell"
    book.active.protection.sheet = True
    book.save(path)
    book.close()
    assert _reason(path) is None
    result = sheets.read_workbook(str(path), str(tmp_path / "out"))
    assert result[0].rows == [["made-up cell"]]


def test_damaged_files_keep_the_old_answer(tmp_path):
    for name, data in (("broken.pdf", b"%PDF-1.7\nbroken"), ("broken.doc", b"\xd0\xcf\x11\xe0broken")):
        path = tmp_path / name
        path.write_bytes(data)
        assert _reason(path) is None


def test_a_cover_page_is_not_converted(tmp_path):
    path = tmp_path / "cover.pdf"
    _pdf(path, attachment=("MicrosoftIRMServices Protected PDF.pdf", None))
    with pytest.raises(Refusal) as error:
        rasterizer.prepare_pages(str(path), str(tmp_path / "out"))
    assert error.value.reason == "rights_protected"
    assert error.value.code == 422
    assert "organization" in str(error.value) and "owner" in str(error.value)


def test_a_pdf_with_a_certificate_is_not_converted(tmp_path):
    path = tmp_path / "certificate.pdf"
    _pdf(path, encrypt=b"<< /Filter /Adobe.PubSec /V 1 /R 2 >>")
    with pytest.raises(Refusal) as error:
        rasterizer.prepare_pages(str(path), str(tmp_path / "out"))
    assert error.value.reason == "certificate" and error.value.code == 422


def test_the_check_runs_also_when_the_first_page_is_not_asked_for(tmp_path):
    path = tmp_path / "cover.pdf"
    _pdf(path, pages=3, attachment=("locked.bin", "/EncryptedPayload"))
    with pytest.raises(Refusal) as error:
        rasterizer.prepare_pages(str(path), str(tmp_path / "out"), page_range=(2, 3))
    assert error.value.reason == "rights_protected"


def test_office_refusal_happens_before_libreoffice(tmp_path, monkeypatch):
    path = tmp_path / "locked.doc"
    _compound(path, {"\tDRMContent": b"made up", "WordDocument": b"made up"})
    monkeypatch.setattr(rasterizer, "run_libreoffice", lambda *args: pytest.fail("LibreOffice was started"))
    with pytest.raises(Refusal) as error:
        rasterizer.prepare_pages(str(path), str(tmp_path / "out"))
    assert error.value.reason == "rights_protected"


def test_workbook_refusal_happens_before_openpyxl(tmp_path, monkeypatch):
    path = tmp_path / "locked.xlsx"
    _compound(path, {"EncryptedPackage": b"made up", "EncryptionInfo": _certificate_info()})
    monkeypatch.setattr(sheets, "check_workbook_zip_size", lambda *args: pytest.fail("the workbook was read"))
    with pytest.raises(Refusal) as error:
        sheets.read_workbook(str(path), str(tmp_path / "out"))
    assert error.value.reason == "certificate"
