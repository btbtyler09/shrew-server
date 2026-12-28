"""How the server knows the cause of a refusal. Where it cannot know it, the word is `crashed` and never a guess."""
import errno
import io
import struct
import time
import zipfile

import pytest

import app.server as server_module
from app import rasterizer, scratch
from app import spreadsheet_extract as se
from app.password import has_password
from app.refusal import CODES, Refusal, body
from tests.test_answers_without_internals import NOISE, _pdf
from tests.test_health_concurrency import _BlockingPipeline, api_client  # noqa: F401


def _ole(streams: dict[str, bytes]) -> bytes:
    """A small file of the old Office kind (compound file, sectors of 512 bytes). Each stream is filled to 4,096 bytes,
    so that it needs no second table."""
    free, end, none = 0xFFFFFFFF, 0xFFFFFFFE, 0xFFFFFFFF
    data = {name: text.ljust(4096, b"\0") for name, text in streams.items()}
    fat, body_, first = [0xFFFFFFFD, end], b"", {}
    for name, text in data.items():
        first[name] = len(fat)
        fat += [len(fat) + n + 1 for n in range(7)] + [end]
        body_ += text

    def entry(name, kind, child, right, start, size):
        raw = name.encode("utf-16-le")
        return raw.ljust(64, b"\0") + struct.pack("<HBBIII16xI8x8xIQ", len(raw) + 2, kind, 1, none, right, child, 0, start, size)
    names = sorted(data, key=lambda n: (len(n), n.upper()))
    folder = entry("Root Entry", 5, 1, none, end, 0)
    for n, name in enumerate(names):
        folder += entry(name, 2, none, n + 2 if n + 1 < len(names) else none, first[name], 4096)
    folder = folder.ljust(512, b"\0")[:512]
    head = (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + bytes(16) + struct.pack("<HHHHH6xIIIIIIIII", 0x3E, 3, 0xFFFE, 9, 6, 0, 1, 1, 0, 4096, end, 0, end, 0)
            + struct.pack("<109I", 0, *[free] * 108))
    return head + struct.pack("<128I", *fat, *[free] * (128 - len(fat))) + folder + body_


def _zip(parts):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, text in parts.items():
            z.writestr(name, text)
    return out.getvalue()


def _word(flags):
    return _ole({"WordDocument": struct.pack("<HHHHHH", 0xA5EC, 193, 0, 0, 0, flags)})


def _excel(*records):
    return _ole({"Workbook": struct.pack("<HH", 0x809, 4) + bytes(4) + b"".join(struct.pack("<HH", r, 2) + bytes(2) for r in records)})


LOCKED = {"a.docx": _ole({"EncryptedPackage": b"x", "EncryptionInfo": b"x"}), "a.doc": _word(0x1100), "a.xls": _excel(0x2F, 0xE1),
          "a.odt": _zip({"META-INF/manifest.xml": "<manifest:manifest><manifest:encryption-data/></manifest:manifest>"})}
OPEN = {"a.doc": _word(0x1000), "a.xls": _excel(0xE1, 0x2F2F, 0x85), "a.odt": _zip({"META-INF/manifest.xml": "<manifest:manifest/>"}),
        "a.docx": _zip({"word/document.xml": "encryption-data EncryptedPackage"}), "b.docx": NOISE, "c.docx": b"",
        "d.doc": LOCKED["a.docx"][:700], "e.xls": _ole({"Workbook": b"\x09\x08"})}


@pytest.mark.parametrize("name", LOCKED)
def test_an_office_file_says_that_it_has_a_password(tmp_path, name):
    (tmp_path / name).write_bytes(LOCKED[name])
    assert has_password(str(tmp_path / name))


@pytest.mark.parametrize("name", OPEN)
def test_another_office_file_has_no_password(tmp_path, name):
    (tmp_path / name).write_bytes(OPEN[name])
    assert not has_password(str(tmp_path / name))


def _office(tmp_path, says, code=1):
    program = tmp_path / "office"
    program.write_text(f'#!/bin/sh\necho x >> "{tmp_path}/tries"\necho "{says}" >&2\nexit {code}\n')
    program.chmod(0o755)
    return str(program)


@pytest.mark.parametrize("name, data, says, reason, tries", [
    ("a.doc", LOCKED["a.doc"], "Error: source file could not be loaded", "password", 1),
    ("a.doc", OPEN["a.doc"], "Error: source file could not be loaded", "not_readable", 2),
    ("a.ods", NOISE, "Error: no export filter for /tmp/a.xlsx found, aborting.", "not_readable", 2),
    ("a.doc", OPEN["a.doc"], "Unspecified Application Error", "crashed", 2),
    ("a.doc", OPEN["a.doc"], "", "crashed", 2)], ids=["locked", "broken", "another-kind", "crash", "no-word"])
def test_what_libreoffice_says(tmp_path, name, data, says, reason, tries):
    (tmp_path / name).write_bytes(data)
    with pytest.raises(Refusal) as error:
        rasterizer.run_libreoffice("pdf", str(tmp_path / name), str(tmp_path), timeout=30, binary=_office(tmp_path, says))
    assert error.value.reason == reason and len((tmp_path / "tries").read_text().split()) == tries


def test_libreoffice_can_open_a_locked_file_that_asks_for_no_password(tmp_path):
    """Excel locks a write-protected workbook with a password that every program knows."""
    program = tmp_path / "office"
    program.write_text('#!/bin/sh\necho %%EOF > "$6/a.pdf"\n')
    program.chmod(0o755)
    (tmp_path / "a.xls").write_bytes(LOCKED["a.xls"])
    rasterizer.run_libreoffice("pdf", str(tmp_path / "a.xls"), str(tmp_path), timeout=30, binary=str(program))
    assert (tmp_path / "a.pdf").exists()


def test_a_slow_libreoffice(tmp_path):
    program = tmp_path / "office"
    program.write_text("#!/bin/sh\nsleep 30\n")
    program.chmod(0o755)
    with pytest.raises(Refusal) as error:
        rasterizer.run_libreoffice("pdf", str(tmp_path / "a.docx"), str(tmp_path), timeout=1, binary=str(program))
    assert error.value.reason == "timed_out"


def test_a_locked_workbook(tmp_path):
    (tmp_path / "a.xlsx").write_bytes(LOCKED["a.docx"])
    with pytest.raises(Refusal) as error:
        se.read_workbook(str(tmp_path / "a.xlsx"), str(tmp_path))
    assert error.value.reason == "password" and "password" in str(error.value)


@pytest.mark.parametrize("fault", [MemoryError(), OSError(errno.EIO, "Input/output error")])
def test_a_fault_of_the_machine_is_not_a_fault_of_the_workbook(tmp_path, monkeypatch, fault):
    def fails(*args, **kwargs):
        raise fault
    monkeypatch.setattr(se, "load_book", fails)
    (tmp_path / "a.xlsx").write_bytes(b"x")
    with pytest.raises(type(fault)):
        se.read_workbook(str(tmp_path / "a.xlsx"), str(tmp_path))



def test_a_workbook_has_a_limit_of_processor_time(monkeypatch):
    """The same workbook reaches it again, so a new try cannot help."""
    monkeypatch.setenv("SHREW_WORKBOOK_MAX_S", "1")
    monkeypatch.setenv("SHREW_RASTER_TEST_SPIN", "30")
    began = time.monotonic()
    with pytest.raises(Refusal) as error:
        rasterizer.read_large_workbook("_read_sheets", "/nowhere.xlsx", "a.xlsx")
    assert error.value.reason == "time_limit" and "SHREW_WORKBOOK_MAX_S" in str(error.value) and time.monotonic() - began < 15


def test_a_workbook_that_only_waits_ends_by_the_clock(monkeypatch):
    """A busy machine can be the cause, so a new try can help."""
    monkeypatch.setenv("SHREW_WORKBOOK_MAX_S", "1")
    monkeypatch.setenv("SHREW_RASTER_TEST_HANG", "60")
    with pytest.raises(Refusal) as error:
        rasterizer.read_large_workbook("_read_sheets", "/nowhere.xlsx", "a.xlsx")
    assert error.value.reason == "timed_out"


def test_the_end_by_the_deadline_is_no_499(api_client, monkeypatch):  # noqa: F811
    monkeypatch.setenv("SHREW_CONVERT_DEADLINE_S", "1")
    monkeypatch.setattr(server_module, "run_structured_pipeline", _BlockingPipeline())
    answer = api_client.post("/v1/convert", files={"file": ("a.pdf", _pdf())})
    assert answer.status_code == 500 and answer.json()["reason"] == "timed_out"
    assert "SHREW_CONVERT_DEADLINE_S" in answer.json()["error"]


def test_a_refusal_comes_whole_out_of_its_process():
    import pickle
    there = pickle.loads(pickle.dumps(Refusal("Too large.", "file_too_large", 413)))
    assert (str(there), there.reason, there.code) == ("Too large.", "file_too_large", 413)
    assert (Refusal("a").reason, Refusal("a").code) == (None, 500)
    with pytest.raises(KeyError):
        Refusal("a", "a word that is not on the list")


def test_the_list_of_words_is_closed():
    """The clients know these words."""
    assert CODES == {"file_too_large": 422, "memory_limit": 422, "time_limit": 422, "not_readable": 422, "password": 422,
                     "wrong_pages": 422, "no_text": 422, "model_empty_answers": 422, "timed_out": 500, "crashed": 500,
                     "model_backend_unavailable": 503, "scratch_full": 507, "not_ready": 503}
    assert body("A sentence.", "password") == {"error": "A sentence.", "detail": "A sentence.", "reason": "password"}
    assert body("A sentence.") == {"error": "A sentence.", "detail": "A sentence."}
    assert scratch.full_body()["reason"] in CODES


@pytest.mark.parametrize("name, work, says", [("a.pdf", "_raster_worker", "Data format error"), ("a.png", "_image_worker", "UnidentifiedImageError")])
def test_the_log_has_the_cause_of_a_file_that_cannot_be_read(tmp_path, capfd, name, work, says):
    (tmp_path / name).write_bytes(NOISE)
    more = (None,) if name == "a.pdf" else ()
    with pytest.raises(Refusal) as error:
        rasterizer._run_isolated(work, str(tmp_path / name), str(tmp_path), 72, 72, *more)
    assert error.value.reason == "not_readable" and says not in str(error.value) and says in capfd.readouterr().err
