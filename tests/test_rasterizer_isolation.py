"""Rasterizer crash isolation (work-prod hardening).

Production failure being pinned down: shrew-server exited 139 (SIGSEGV in
native code) while rasterizing an 889-page PDF under overlapped
/v1/convert/stream requests — no OOM, 37 MB process peak. Two defects:

1. Lifetime: the final loop iteration's page/bitmap locals outlived
   doc.close(), so their finalizers touched a freed PDFium document.
2. Containment: PDFium finalizers run on whichever thread drops the last
   reference, so RASTERIZE_LOCK can't serialize native teardown — and any
   PDFium fault killed the whole server with every in-flight request.

The fix routes all PDFium work through a spawned worker process. These tests
pin the contract: a worker segfault or hang becomes a RuntimeError for that
one document, and the server process keeps serving the next one.
"""
import sys
import time
import os

import pypdfium2
import pytest

from PIL import Image

from app import rasterizer
from app.rasterizer import (
    RASTERIZE_LOCK,
    get_page_count_and_dims,
    prepare_pages,
)


@pytest.fixture
def two_page_pdf(tmp_path):
    pdf_path = tmp_path / "doc.pdf"
    doc = pypdfium2.PdfDocument.new()
    doc.new_page(612, 792)   # US letter
    doc.new_page(612, 1008)  # US legal — distinct dims to assert per-page
    doc.save(str(pdf_path))
    doc.close()
    return str(pdf_path)


def test_isolated_roundtrip_renders_and_reports_dims(two_page_pdf, tmp_path):
    out = tmp_path / "out"
    page_images, total, dims = prepare_pages(two_page_pdf, str(out))
    assert total == 2
    assert set(page_images) == {1, 2}
    for display, hires in page_images.values():
        assert display.exists() and hires.exists()
    assert dims[1] == (612, 792)
    assert dims[2] == (612, 1008)


def test_worker_segfault_is_contained_and_server_recovers(
        two_page_pdf, tmp_path, monkeypatch):
    # The env var crosses the spawn boundary (monkeypatched attrs don't) and
    # makes the worker SIGSEGV itself before touching PDFium.
    monkeypatch.setenv("SHREW_RASTER_TEST_CRASH", "1")
    with pytest.raises(RuntimeError, match="Rasterization crashed"):
        prepare_pages(two_page_pdf, str(tmp_path / "a"))

    # The contract that matters in production: the process that just lost a
    # worker serves the next document normally.
    monkeypatch.delenv("SHREW_RASTER_TEST_CRASH")
    page_images, total, _ = prepare_pages(two_page_pdf, str(tmp_path / "b"))
    assert total == 2 and len(page_images) == 2


def test_hung_worker_times_out_and_lock_is_released(
        two_page_pdf, tmp_path, monkeypatch):
    monkeypatch.setenv("SHREW_RASTER_TEST_HANG", "60")
    monkeypatch.setenv("SHREW_RASTER_TIMEOUT_S", "2")
    with pytest.raises(RuntimeError, match="timed out"):
        prepare_pages(two_page_pdf, str(tmp_path / "a"))

    # The throttle lock must not stay held by the dead call.
    assert RASTERIZE_LOCK.acquire(timeout=1)
    RASTERIZE_LOCK.release()

    monkeypatch.delenv("SHREW_RASTER_TEST_HANG")
    monkeypatch.delenv("SHREW_RASTER_TIMEOUT_S")
    _, total, _ = prepare_pages(two_page_pdf, str(tmp_path / "b"))
    assert total == 2


def test_inproc_escape_hatch(two_page_pdf, tmp_path, monkeypatch):
    monkeypatch.setenv("SHREW_RASTER_INPROC", "1")
    page_images, total, dims = prepare_pages(two_page_pdf, str(tmp_path / "out"))
    assert total == 2 and set(page_images) == {1, 2}
    assert dims[2] == (612, 1008)


def test_count_and_dims_without_rendering(two_page_pdf):
    total, dims = get_page_count_and_dims(two_page_pdf)
    assert total == 2
    assert dims == {1: (612, 792), 2: (612, 1008)}


def test_high_page_count_repeated_rasterization(tmp_path):
    """Regression for the production exit-139: the crash needed a large
    document (heap churn makes the freed-parent access actually fault) and
    fired at the END of rasterization — 'Rasterized 889/889' then SIGSEGV.
    Two consecutive full-document runs in one process pin clean completion
    including the teardown boundary where the old code died."""
    pdf_path = tmp_path / "big.pdf"
    doc = pypdfium2.PdfDocument.new()
    for _ in range(200):
        doc.new_page(612, 792)
    doc.save(str(pdf_path))
    doc.close()

    for run in ("a", "b"):
        page_images, total, dims = prepare_pages(
            str(pdf_path), str(tmp_path / run), low_dpi=40, high_dpi=60)
        assert total == 200
        assert len(page_images) == 200
        assert len(dims) == 200


@pytest.mark.parametrize("crashes, tries, works", [(0, 1, True), (1, 2, True), (9, 2, False)])
def test_libreoffice_gets_a_second_try_after_a_crash(tmp_path, caplog, crashes, tries, works):
    """It crashes by chance, mostly at the first start in a fresh container ("terminate
    called after throwing ... Unspecified Application Error"), and the document failed."""
    from app import rasterizer
    log, program = tmp_path / "log", tmp_path / "office"
    program.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\nif [ $(wc -l < "{log}") -le {crashes} ]; then\n'
                       '  echo "Unspecified Application Error" >&2; exit 134\nfi\necho %%EOF > "$6/a.pdf"\n')
    program.chmod(0o755)

    def convert():
        rasterizer.run_libreoffice("pdf", str(tmp_path / "a.docx"), str(tmp_path), timeout=30, binary=str(program))
    if works:
        convert()
    else:
        with pytest.raises(RuntimeError, match="LibreOffice conversion failed"):
            convert()
        assert caplog.text.count("Unspecified Application Error") == tries
    calls = log.read_text().splitlines()
    assert len(calls) == tries and len(set(calls)) == tries         # each try has a profile of its own


def test_libreoffice_gets_no_second_try_after_the_time_limit(tmp_path):
    from app import rasterizer
    log, program = tmp_path / "log", tmp_path / "office"
    program.write_text(f'#!/bin/sh\necho x >> "{log}"\nsleep 30\n')
    program.chmod(0o755)
    with pytest.raises(RuntimeError, match="timed out"):
        rasterizer.run_libreoffice("pdf", str(tmp_path / "a.docx"), str(tmp_path), timeout=1, binary=str(program))
    assert log.read_text() == "x\n"


def test_a_half_file_of_the_first_try_is_never_the_result(tmp_path):
    """LibreOffice 25.8 ends with 0 and no file when it cannot read a document. The file of
    the first try that crashed must not stay there and look like the result."""
    from app import rasterizer
    log, program, out = tmp_path / "log", tmp_path / "office", tmp_path / "out"
    out.mkdir()
    (out / "a.docx").write_text("the source stays")
    program.write_text(f'#!/bin/sh\necho x >> "{log}"\nwhile [ "$1" != "--outdir" ]; do shift; done\n'
                       f'if [ $(wc -l < "{log}") -eq 1 ]; then echo half > "$2/a.pdf"; exit 134; fi\n')
    program.chmod(0o755)
    with pytest.raises(RuntimeError, match="conversion failed"):
        rasterizer.run_libreoffice("pdf", str(out / "a.docx"), str(out), timeout=30, binary=str(program))
    assert log.read_text() == "x\nx\n" and [p.name for p in out.iterdir()] == ["a.docx"]


def test_two_tries_of_libreoffice_have_one_time_limit(tmp_path):
    from app import rasterizer
    log, program = tmp_path / "log", tmp_path / "office"
    program.write_text(f'#!/bin/sh\necho x >> "{log}"\n[ $(wc -l < "{log}") -eq 1 ] && sleep 2 && exit 134\nsleep 60\n')
    program.chmod(0o755)
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        rasterizer.run_libreoffice("pdf", str(tmp_path / "a.docx"), str(tmp_path), timeout=14, binary=str(program))
    assert log.read_text() == "x\nx\n" and time.monotonic() - start < 20


WHOLE_PDF = b"%PDF-1.7\n" + b"x" * 9000 + b"\n%%EOF\n"


def _whole_zip():
    import io
    import zipfile
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("word/document.xml", "x" * 9000)
    return data.getvalue()


def _office(tmp_path, kind, *tries):
    """A LibreOffice that ends with 0 each time and writes these bytes, one after the other."""
    for n, data in enumerate(tries, 1):
        (tmp_path / f"try{n}").write_bytes(data)
    program = tmp_path / "office"
    program.write_text(f'#!/bin/sh\necho x >> "{tmp_path}/log"\nwhile [ "$1" != --outdir ]; do shift; done\n'
                       f'n=$(wc -l < "{tmp_path}/log")\ncp "{tmp_path}/try$n" "$2/a.{kind}"\n')
    program.chmod(0o755)
    out = tmp_path / "out"
    out.mkdir()
    return lambda: rasterizer_run(kind, tmp_path, out, program) or (out / f"a.{kind}").read_bytes()


def rasterizer_run(kind, tmp_path, out, program):
    from app import rasterizer
    rasterizer.run_libreoffice(kind, str(tmp_path / "a.src"), str(out), timeout=30, binary=str(program))


@pytest.mark.parametrize("kind, whole, cut", [
    ("pdf", WHOLE_PDF, WHOLE_PDF[:8192]), ("docx", _whole_zip(), _whole_zip()[:4096]), ("xlsx", _whole_zip(), b""),
    ("txt", b"Line of the pump\n" * 600, (b"Line of the pump\n" * 600)[:8192]), ("txt", b"Line\n", b"")])
def test_a_file_that_a_full_disk_cut_is_not_the_result(tmp_path, monkeypatch, kind, whole, cut):
    """LibreOffice 25.8 (Alpine) ends with 0 when the disk is full, and the file has only its
    first blocks. A cut text looks like a whole one: 525 of 3,000 lines were the answer."""
    from collections import namedtuple
    from app import rasterizer, scratch
    convert = _office(tmp_path, kind, cut, whole)
    assert convert() == whole and (tmp_path / "log").read_text() == "x\nx\n"      # there was room again
    (tmp_path / "log").unlink()
    (tmp_path / "try2").write_bytes(cut)
    monkeypatch.setattr(rasterizer.shutil, "disk_usage", lambda path: namedtuple("usage", "total used free")(2 ** 30, 2 ** 30, 0))
    with pytest.raises(OSError) as full:
        convert()
    assert scratch.is_full_error(full.value)


def test_a_text_with_the_size_of_a_cut_one_is_good_when_two_tries_agree(tmp_path):
    text = b"x" * 8191 + b"\n"
    assert _office(tmp_path, "txt", text, text)() == text


def test_a_whole_file_needs_one_try(tmp_path):
    assert _office(tmp_path, "pdf", WHOLE_PDF)() == WHOLE_PDF


def test_a_document_that_needs_too_much_memory_is_stopped(tmp_path, monkeypatch):
    path = tmp_path / "a.png"
    Image.new("RGB", (100, 100), "white").save(path)
    monkeypatch.setenv("SHREW_RASTER_TEST_MB", "900")
    monkeypatch.setenv("SHREW_RASTER_MAX_MB", "400")
    with pytest.raises(RuntimeError, match="more than 400 MB of memory"):
        rasterizer.prepare_image_pages(str(path), str(tmp_path), 100, 200)
    monkeypatch.setenv("SHREW_RASTER_MAX_MB", "0")          # no limit
    assert rasterizer.prepare_image_pages(str(path), str(tmp_path), 100, 200)[1] == 1
    monkeypatch.delenv("SHREW_RASTER_MAX_MB")               # the default
    assert rasterizer.prepare_image_pages(str(path), str(tmp_path), 100, 200)[1] == 1


def _office_program(tmp_path, mb, seconds=20):
    """A stand-in for LibreOffice: a script that starts a second process, and that one uses the memory."""
    work = tmp_path / "work.py"
    work.write_text(f"import sys, time\nheld = []\nfor _ in range({mb} // 10):\n    held.append(b'x' * 10_000_000)\n    time.sleep(0.01)\n"
                    f"open(sys.argv[1] + '/a.pdf', 'wb').write(b'%PDF-1.4 %%EOF')\ntime.sleep({seconds})\n")
    program = tmp_path / "office"
    program.write_text(f'#!/bin/sh\nout="$6"\n{sys.executable} {work} "$out"\n')
    program.chmod(0o755)
    (tmp_path / "a.docx").write_bytes(b"a")
    return str(program)


def test_an_office_file_that_needs_too_much_memory_is_refused(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("SHREW_RASTER_MAX_MB", "150")
    program, began = _office_program(tmp_path, 1000), time.monotonic()
    with pytest.raises(RuntimeError, match=r"^The document needs more than 150 MB of memory\. It was not converted\. Other documents are not affected\."):
        rasterizer.run_libreoffice("pdf", str(tmp_path / "a.docx"), str(tmp_path), timeout=30, binary=program)
    assert time.monotonic() - began < 10 and "trying once more" not in caplog.text and not (tmp_path / "a.pdf").exists()
    time.sleep(0.2)
    assert not [p for p in os.listdir("/proc") if p.isdigit() and str(tmp_path / "work.py").encode() in _command_of(p)]


def _command_of(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read()
    except OSError:
        return b""


@pytest.mark.parametrize("limit", ["400", "0"])
def test_an_office_file_below_the_limit_is_converted(tmp_path, monkeypatch, limit):
    monkeypatch.setenv("SHREW_RASTER_MAX_MB", limit)
    rasterizer.run_libreoffice("pdf", str(tmp_path / "a.docx"), str(tmp_path), timeout=30, binary=_office_program(tmp_path, 100, seconds=0.5))
    assert (tmp_path / "a.pdf").exists()


def test_libreoffice_waits_for_the_place_of_a_drawing(tmp_path):
    """Else three workbooks of the old kind could each use the limit beside a drawing."""
    import threading
    program = _office_program(tmp_path, 10, seconds=0)
    work = threading.Thread(target=rasterizer.run_libreoffice, args=("pdf", str(tmp_path / "a.docx"), str(tmp_path)), kwargs={"binary": program})
    with rasterizer.RASTERIZE_LOCK:
        work.start()
        work.join(1)
        assert work.is_alive() and not (tmp_path / "a.pdf").exists()
    work.join(20)
    assert (tmp_path / "a.pdf").exists()
