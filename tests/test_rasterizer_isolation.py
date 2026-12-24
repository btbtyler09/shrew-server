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
import time
import os

import pypdfium2
import pytest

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
def test_libreoffice_gets_a_second_try_after_a_crash(tmp_path, crashes, tries, works):
    """It crashes by chance, mostly at the first start in a fresh container ("terminate
    called after throwing ... Unspecified Application Error"), and the document failed."""
    from app import rasterizer
    log, program = tmp_path / "log", tmp_path / "office"
    program.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\nif [ $(wc -l < "{log}") -le {crashes} ]; then\n'
                       '  echo "Unspecified Application Error" >&2; exit 134\nfi\necho x > "$6/a.pdf"\n')
    program.chmod(0o755)

    def convert():
        rasterizer.run_libreoffice("pdf", str(tmp_path / "a.docx"), str(tmp_path), timeout=30, binary=str(program))
    if works:
        convert()
    else:
        with pytest.raises(RuntimeError, match="Unspecified Application Error"):
            convert()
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
