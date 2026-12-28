"""Each refusal has its code, its sentence and its word, on both ways. The words stand in app/refusal.py."""
import errno
import io
import json
import logging
import zipfile

import pytest
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import app.server as server
from app import cell_pages, spreadsheet_extract as sheets, structured_pipeline as structured, text_extract as texts
from tests.test_health_concurrency import GOOD_PAGE_JSON, FakeVLMClient, api_client  # noqa: F401


CONVERT = "/v1/convert"
STREAM = "/v1/convert/stream"
ROUTES = [CONVERT, STREAM]

def _kind(name):
    extension = "." + name.rsplit(".", 1)[-1]
    return {".pdf": "application/pdf", ".png": "image/png",
            ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}.get(
                extension, "application/octet-stream")


def _events(text):
    events, name, data = [], "message", []
    for line in [*text.splitlines(), ""]:
        if not line:
            if data:
                events.append((name, json.loads("\n".join(data))))
            name, data = "message", []
        elif line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].strip())
    return events


def _send(client, route, name="doc.txt", data=b"made-up text", fields=None):
    kwargs = {"data": fields or {}}
    if name is not None:
        kwargs["files"] = {"file": (name, data, _kind(name))}
    response = client.post(route, **kwargs)
    if not response.headers.get("content-type", "").startswith("text/event-stream"):
        try:
            answer = response.json()
        except ValueError:
            answer = {"raw": response.text}
        return response.status_code, answer
    events = _events(response.text)
    if events:
        event, answer = events[-1]
        if event == "error":
            return response.status_code, answer
        if event == "complete":
            return response.status_code, answer.get("result", answer)
    return response.status_code, {"raw": response.text}


def _assert_refusal(route, result, status, reason, early=False):
    code, answer = result
    if route == STREAM and not early:
        assert code == 200, answer
        sentence = answer.get("message")
        assert isinstance(sentence, str) and sentence
        assert sentence in (answer["detail"], f"{reason}: {answer['detail']}")     # three old errors have the word in front
    else:
        assert code == status, answer
        sentence = answer.get("error")
        assert isinstance(sentence, str) and sentence
        assert answer.get("detail") == sentence
    assert answer.get("reason") == reason, answer


def _pdf(labels, password=None):
    writer = PdfWriter()
    font = DictionaryObject()
    font.update({NameObject("/Type"): NameObject("/Font"),
                 NameObject("/Subtype"): NameObject("/Type1"),
                 NameObject("/BaseFont"): NameObject("/Helvetica")})
    font_ref = writer._add_object(font)
    for label in labels:
        page = writer.add_blank_page(width=612, height=792)
        resources = DictionaryObject()
        resources[NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font_ref})
        page[NameObject("/Resources")] = resources
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 24 Tf 72 720 Td ({label}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    if password is not None:
        writer.encrypt(password)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _workbook():
    from openpyxl import Workbook
    book = Workbook()
    book.active["A1"] = "made-up cell"
    out = io.BytesIO()
    book.save(out)
    book.close()
    return out.getvalue()


def _zip_workbook(styles=b"made-up styles"):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("xl/workbook.xml", "<workbook/>")
        archive.writestr("xl/styles.xml", styles)
    return out.getvalue()


def _png():
    out = io.BytesIO()
    Image.new("RGB", (40, 50), "white").save(out, format="PNG")
    return out.getvalue()


def _large_picture():
    # A 1-bit TIFF keeps this above Pillow's point limit without a large file.
    out = io.BytesIO()
    Image.new("1", (14000, 14000), 1).save(out, format="TIFF", compression="group4")
    return out.getvalue()


def _case(case, monkeypatch):
    if case == "declared_upload":
        monkeypatch.setattr(server, "MAX_FILE_SIZE", 0)
        return "doc.txt", b"x" * (1024 * 1024 + 2048), {}, 413, "file_too_large", True
    if case == "saved_upload":
        monkeypatch.setattr(server, "MAX_FILE_SIZE", 1024)
        return "doc.txt", b"x" * 2048, {}, 413, "file_too_large", True
    if case == "text_cap":
        monkeypatch.setattr(texts, "MAX_TEXT_MB", 0.000001)
        return "doc.txt", b"made-up text", {}, 413, "file_too_large", False
    if case == "unpacked_workbook":
        monkeypatch.setattr(sheets, "SPREADSHEET_MAX_UNCOMPRESSED_MB", 0.000001)
        return "doc.xlsx", _workbook(), {}, 422, "file_too_large", False
    if case == "workbook_styles":
        monkeypatch.setattr(sheets, "WORKBOOK_MAX_STYLES_MB", 0.000001)
        return "doc.xlsx", _zip_workbook(b"x" * 2048), {}, 422, "file_too_large", False
    if case == "picture_points":
        monkeypatch.setenv("IMAGE_MAX_MB", "1")          # the new process reads it
        return "doc.tiff", _large_picture(), {}, 422, "file_too_large", False
    if case == "drawing_memory":
        # Keep the child alive long enough for the parent to sample its memory.
        monkeypatch.setenv("SHREW_RASTER_TEST_MB", "300")
        monkeypatch.setenv("SHREW_RASTER_MAX_MB", "20")
        return "doc.png", _png(), {}, 422, "memory_limit", False
    if case == "workbook_memory":
        monkeypatch.setattr(sheets, "OWN_PROCESS_MB", 0)
        monkeypatch.setenv("SHREW_RASTER_TEST_MB", "300")
        monkeypatch.setenv("SHREW_WORKBOOK_MAX_MB", "20")
        return "doc.xlsx", _workbook(), {}, 422, "memory_limit", False
    if case == "password":
        return "doc.pdf", _pdf(["made-up page"], "made-up-password"), {}, 422, "password", False
    if case in {"unreadable_pdf", "unreadable_png", "unreadable_xlsx"}:
        extension = case.rsplit("_", 1)[1]
        return "doc." + extension, b"no such document", {}, 422, "not_readable", False
    if case == "wrong_pages":
        return "doc.pdf", _pdf(["page 1 alpha", "page 2 beta", "page 3 gamma"]), {"pages": "5-9"}, 422, "wrong_pages", False
    if case == "drawing_crash":
        monkeypatch.setenv("SHREW_RASTER_TEST_CRASH", "1")
        return "doc.pdf", _pdf(["made-up page"]), {}, 500, "crashed", False
    if case == "drawing_timeout":
        monkeypatch.setenv("SHREW_RASTER_TEST_HANG", "30")
        monkeypatch.setenv("SHREW_RASTER_TIMEOUT_S", "1")
        return "doc.pdf", _pdf(["made-up page"]), {}, 500, "timed_out", False
    if case == "model_unavailable":
        FakeVLMClient.ready = False
        return "doc.png", _png(), {}, 503, "model_backend_unavailable", True
    if case == "scratch_full":
        def full(*args, **kwargs):
            raise OSError(errno.ENOSPC, "No space left on device")
        monkeypatch.setattr(server, "run_structured_pipeline", full)
        return "doc.png", _png(), {}, 507, "scratch_full", False
    if case == "missing_file":
        return None, b"", {}, 422, None, True
    raise AssertionError(case)


CASES = [
    "declared_upload", "saved_upload", "text_cap", "unpacked_workbook",
    "workbook_styles", "picture_points", "drawing_memory", "workbook_memory",
    "password", "unreadable_pdf", "unreadable_png", "unreadable_xlsx",
    "wrong_pages", "drawing_crash", "drawing_timeout", "model_unavailable",
    "scratch_full", "missing_file",
]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("case", CASES)
def test_refusal_has_a_stable_word(api_client, monkeypatch, route, case):  # noqa: F811
    name, data, fields, status, reason, early = _case(case, monkeypatch)
    result = _send(api_client, route, name, data, fields)
    _assert_refusal(route, result, status, reason, early)


@pytest.mark.parametrize("route", ROUTES)
def test_unexpected_error_is_generic_but_logged(api_client, monkeypatch, caplog, route):  # noqa: F811
    def unexpected(*args, **kwargs):
        raise RuntimeError("secret /srv/data/a.txt")
    monkeypatch.setattr(server, "run_structured_pipeline", unexpected)
    with caplog.at_level(logging.DEBUG, logger="shrew.server"):
        code, answer = _send(api_client, route, "doc.png", _png())
    assert code == (500 if route == CONVERT else 200)
    assert "reason" not in answer
    assert "secret" not in json.dumps(answer)
    assert "secret /srv/data/a.txt" in caplog.text
    if route == CONVERT:
        assert isinstance(answer.get("error"), str) and answer["error"]
        assert answer.get("detail") == answer["error"]
    else:
        assert isinstance(answer.get("message"), str) and answer["message"]
        assert answer.get("detail") == answer["message"]


@pytest.mark.parametrize("route", ROUTES)
def test_pages_beyond_the_end_still_return_the_real_pages(api_client, monkeypatch, route):  # noqa: F811
    labels = {1: "page 1 alpha", 2: "page 2 beta", 3: "page 3 gamma"}

    def page(page_no, *args, **kwargs):
        return structured._page_result(page_no, {
            "ok": True, "status": "ok", "data": cell_pages.text_page(labels[page_no]),
        }, "B1")

    monkeypatch.setattr(structured, "_process_one_page", page)
    monkeypatch.setenv("SHREW_MISSING_TEXT", "off")
    monkeypatch.setenv("SHREW_DOC_SUMMARY_MODE", "off")
    code, answer = _send(api_client, route, "doc.pdf",
                         _pdf(list(labels.values())), {"pages": "1-31", "high_dpi": "50"})
    assert code == 200, answer
    assert answer["processing_log"]["total_pages"] == 3
    for label in labels.values():
        assert label in answer["markdown"]


@pytest.mark.parametrize("route", ROUTES)
def test_a_server_that_starts_says_when_to_come_back(api_client, monkeypatch, route):  # noqa: F811
    monkeypatch.setattr(server, "_config", None)
    answer = api_client.post(route, files={"file": ("doc.png", _png())})
    assert answer.status_code == 503 and answer.json()["reason"] == "not_ready" and answer.headers["Retry-After"] == "10"
    assert answer.json()["error"] == answer.json()["detail"]


@pytest.mark.parametrize("route", ROUTES)
def test_no_time_is_given_when_the_model_server_is_away(api_client, route):  # noqa: F811
    """It can be off for hours, and a client would call the server busy."""
    FakeVLMClient.ready = False
    answer = api_client.post(route, files={"file": ("doc.png", _png())})
    assert answer.status_code == 503 and "Retry-After" not in answer.headers


def _scan(line):
    from PIL import ImageDraw
    out, page = io.BytesIO(), Image.new("L", (1700, 2200), 255)
    ImageDraw.Draw(page).text((200, 200), line, fill=0)
    page.save(out, format="PNG")
    return out.getvalue()


SHORT = {"one short line": ("doc.png", lambda: _scan("Pump P-101")), "a blank scan": ("doc.png", lambda: _scan("")),
         "a text layer": ("doc.pdf", lambda: _pdf(["ab"])), "two pages": ("doc.pdf", lambda: _pdf(["ab", ""]))}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("name, data", SHORT.values(), ids=SHORT)
def test_a_page_with_little_ink_when_the_model_server_goes_away(api_client, monkeypatch, route, name, data):  # noqa: F811
    """The server was there at the start. Nobody has looked at the page, so nobody can say that it is blank."""
    def away(*args, **kwargs):
        raise ConnectionError("no answer")
    monkeypatch.setattr(FakeVLMClient, "chat_completion", away)
    _assert_refusal(route, _send(api_client, route, name, data()), 503, "model_backend_unavailable")


@pytest.mark.parametrize("route", ROUTES)
def test_a_blank_scan_is_no_error_when_the_model_answers(api_client, monkeypatch, route):  # noqa: F811
    nothing = json.dumps({**json.loads(GOOD_PAGE_JSON), "semantic_chunks": [], "summary": ""})
    monkeypatch.setattr(FakeVLMClient, "chat_completion", lambda *a, **k: {
        "choices": [{"finish_reason": "stop", "message": {"content": nothing}}]})
    code, answer = _send(api_client, route, "doc.png", _scan(""))
    assert code == 200 and "markdown" in answer
