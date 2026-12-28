"""What a caller reads never has a path, a traceback or the text of an exception. The log has it."""
import io
import json
import os
import re

import pytest
import requests
from PIL import Image
from pypdf import PdfWriter

from app import rasterizer, scratch
from app import structured_pipeline as sp
from tests.test_health_concurrency import FakeVLMClient, api_client  # noqa: F401

NOISE = b"no such document \x00\x01\x02" * 40


def _pdf(password=None):
    out, pdf = io.BytesIO(), PdfWriter()
    pdf.add_blank_page(200, 200)
    if password:
        pdf.encrypt(user_password=password)
    pdf.write(out)
    return out.getvalue()


def _half_a_png():
    out = io.BytesIO()
    Image.effect_noise((200, 200), 50).save(out, "PNG")
    return out.getvalue()[:9000]


def _ask(client, way, name, data):
    """(code, everything that the caller gets as text, the sentence)"""
    answer = client.post(f"/v1/{way}", files={"file": (name, data)})
    if way == "convert":
        return answer.status_code, answer.text, answer.json().get("error")
    event = next(e for e in re.split("\r?\n\r?\n", answer.text) if e.startswith("event: error"))
    return answer.status_code, event, json.loads(event.split("data: ", 1)[1])["message"]


def _is_clean(text):
    for sign in ("/", "Traceback", 'File \\"', "File \"", "Error:", "Errno", "shrew_up_", "secret"):
        assert sign not in text, text[:600]


@pytest.fixture
def no_office(tmp_path, monkeypatch):
    """A LibreOffice that ends with an error and says a path."""
    folder = tmp_path / "bin"
    folder.mkdir()
    program = folder / "libreoffice"
    program.write_text('#!/bin/sh\necho "Error: secret /srv/data/a.docx could not be loaded" >&2\nexit 1\n')
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")


@pytest.mark.parametrize("way", ["convert", "convert/stream"])
@pytest.mark.parametrize("name, data", [
    ("a.pdf", NOISE), ("locked.pdf", _pdf("made-up")), ("a.png", NOISE), ("half.png", _half_a_png()), ("a.xlsx", NOISE),
    ("a.msg", NOISE), ("a.docx", NOISE), ("a.rtf", NOISE), ("a.xls", NOISE)], ids=lambda v: v if isinstance(v, str) else "")
def test_a_file_that_cannot_be_read(api_client, no_office, caplog, way, name, data):  # noqa: F811
    _, text, sentence = _ask(api_client, way, name, data)
    _is_clean(text)
    assert sentence.endswith(".") and "not converted" in sentence
    assert "Traceback" in caplog.text                       # an administrator still finds the cause


def test_the_words_of_libreoffice_are_in_the_log(api_client, no_office, caplog):  # noqa: F811
    _ask(api_client, "convert", "a.docx", NOISE)
    assert "secret /srv/data/a.docx could not be loaded" in caplog.text


@pytest.mark.parametrize("way", ["convert", "convert/stream"])
def test_an_office_program_without_a_result(api_client, tmp_path, monkeypatch, way):  # noqa: F811
    monkeypatch.setattr(rasterizer, "run_libreoffice", lambda *a, **k: None)
    for name in ("a.docx", "a.rtf", "a.xls"):
        _, text, sentence = _ask(api_client, way, name, NOISE)
        _is_clean(text)
        assert sentence.startswith("The LibreOffice conversion gave no ")


@pytest.mark.parametrize("way", ["convert", "convert/stream"])
def test_an_error_that_nobody_expected(api_client, monkeypatch, caplog, way):  # noqa: F811
    def fails(*args, **kwargs):
        raise KeyError("secret /srv/data/a.txt")
    monkeypatch.setattr("app.server.run_structured_pipeline", fails)
    _, text, sentence = _ask(api_client, way, "a.pdf", _pdf())
    _is_clean(text)
    assert sentence == ("The document was not converted because of an error in the server. The log of the server has the cause.")
    assert "secret /srv/data/a.txt" in caplog.text


def test_a_page_with_an_error(monkeypatch, caplog):
    def ask():
        raise requests.ConnectionError("HTTPConnectionPool(host='secret.example.org', port=8000): /v1/chat")
    result = sp._kept_or_asked(1, None, ask, FakeVLMClient("http://fake"), None, None)
    assert result["status"] == "transport_error" and result["error"] == "ConnectionError"
    assert "secret.example.org" in caplog.text


def test_the_code_of_a_page_error_is_kept():
    from app.refusal import cause
    answer = requests.Response()
    answer.status_code = 502
    assert cause(requests.HTTPError("502 for http://secret/v1", response=answer)) == "HTTPError 502"
    assert cause(ValueError("secret")) == "ValueError"


def test_a_full_scratch_folder_in_the_drawing_is_still_known(tmp_path):
    """The process of the drawing says it, and the server makes a 507 of it."""
    (tmp_path / "a.pdf").write_bytes(_pdf())
    (tmp_path / "page_0001_display.png").symlink_to("/dev/full")
    with pytest.raises(Exception) as error:
        rasterizer._run_isolated("_raster_worker", str(tmp_path / "a.pdf"), str(tmp_path), 72, 72, None, watch=rasterizer._PageWatch())
    assert scratch.is_full_error(error.value)


def test_a_full_scratch_folder_in_libreoffice_is_still_known(tmp_path):
    program = tmp_path / "office"
    program.write_text('#!/bin/sh\necho "write error: No space left on device" >&2\nexit 1\n')
    program.chmod(0o755)
    with pytest.raises(Exception) as error:
        rasterizer.run_libreoffice("pdf", str(tmp_path / "a.docx"), str(tmp_path), timeout=30, binary=str(program))
    assert scratch.is_full_error(error.value)
