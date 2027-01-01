"""A large workbook is read in a process of its own, with limits. The result and the errors are the same as in the server."""
import io
import os
import threading
import time

import pytest
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.comments import Comment
from openpyxl.drawing.image import Image as Picture
from PIL import Image

from app import rasterizer
from app import spreadsheet_extract as se
from tests.faults import set_faults


def book(path, rows=40, pictures=0):
    wb = Workbook()
    ws = wb.active
    ws.title = "Pumps"
    ws.append(["Pump", "Flow", "Half"])
    for n in range(rows):
        ws.append([f"P-{n}", n * 1.5, f"=B{n + 2}/2"])
    ws["A2"].comment = Comment("Tested in May", "A")
    ws.row_dimensions[4].hidden = True
    ws.merge_cells("A6:A7")
    chart = BarChart()
    chart.add_data(Reference(ws, min_col=2, min_row=1, max_row=6), titles_from_data=True)
    ws.add_chart(chart, "F2")
    for n in range(pictures):
        data = io.BytesIO()
        Image.new("RGB", (30, 20), (n * 40, 0, 0)).save(data, "PNG")
        data.seek(0)
        ws.add_image(Picture(data), f"H{n * 5 + 1}")
    wb.create_sheet("Second")["B3"] = "Valve V-1 is closed"
    wb.save(path)
    return str(path)


def only_in_a_new_process(monkeypatch):
    monkeypatch.setattr(se, "OWN_PROCESS_MB", 0)
    for name in ("_read_sheets", "_read_media"):
        monkeypatch.setattr(se, name, lambda *a: pytest.fail("read in the server"))      # a new process does not see this


def test_the_sheets_are_the_same(tmp_path, monkeypatch):
    path = book(tmp_path / "a.xlsx")
    here = se.read_workbook(path, str(tmp_path))
    assert here[0].charts and here[0].notes and here[0].hidden_rows == 1 and here[0].cut
    only_in_a_new_process(monkeypatch)
    assert se.read_workbook(path, str(tmp_path)) == here


def test_a_small_workbook_needs_no_process(tmp_path, monkeypatch):
    monkeypatch.setattr(rasterizer, "_run_isolated", lambda *a, **k: pytest.fail("a new process"))
    assert se.read_workbook(book(tmp_path / "a.xlsx"), str(tmp_path))[1].rows == [["Valve V-1 is closed"]]


def test_the_pictures_are_the_same(tmp_path, monkeypatch):
    path = book(tmp_path / "a.xlsx", pictures=3)
    cuts, there = [], []
    here = se.extract_spreadsheet_media(path, str(tmp_path / "x"), max_images=2, cuts=cuts)
    only_in_a_new_process(monkeypatch)
    new = se.extract_spreadsheet_media(path, str(tmp_path / "y"), max_images=2, cuts=there)
    assert len(new) == 2 and there == cuts == [{"sheet": None, "what": "images", "kept": 2, "total": 3}]
    assert [open(a["path"], "rb").read() for a in new] == [open(a["path"], "rb").read() for a in here]


def test_pictures_that_cannot_be_read_are_named(tmp_path, monkeypatch):
    path, cuts = book(tmp_path / "a.xlsx", pictures=3), []
    monkeypatch.setattr(se, "OWN_PROCESS_MB", 0)
    set_faults(monkeypatch, crash=True)
    assert se.extract_spreadsheet_media(path, str(tmp_path), cuts=cuts) == []
    assert cuts == [{"sheet": None, "what": "images", "kept": 0, "total": 3}]


def test_a_workbook_over_the_limits_is_refused_with_a_sentence(tmp_path, monkeypatch):
    path = book(tmp_path / "a.xlsx", rows=60000)
    only_in_a_new_process(monkeypatch)
    monkeypatch.setenv("SPREADSHEET_MAX_ROWS", "1000000")        # the cells of these rows are kept
    monkeypatch.setenv("SHREW_WORKBOOK_MAX_MB", "120")
    with pytest.raises(RuntimeError, match=r"^The workbook needs more than 120 MB of memory\. It was not converted\. Other documents are not "
                                           r"affected\. .*SHREW_WORKBOOK_MAX_MB"):
        se.read_workbook(path, str(tmp_path))
    monkeypatch.setenv("SHREW_WORKBOOK_MAX_MB", "4096")
    monkeypatch.setenv("SHREW_WORKBOOK_MAX_S", "0.5")
    with pytest.raises(RuntimeError, match=r"^The workbook needs more than 0\.5 s of processor time\. It was not converted\. .*SHREW_WORKBOOK_MAX_S"):
        se.read_workbook(path, str(tmp_path))


def test_an_error_keeps_its_kind_and_its_sentence(tmp_path, monkeypatch):
    path = book(tmp_path / "a.xlsx")
    data = open(path, "rb").read()
    monkeypatch.setattr(se, "OWN_PROCESS_MB", 0)
    monkeypatch.setenv("SPREADSHEET_MAX_UNCOMPRESSED_MB", "0.0001")                      # the new process reads it, the server has read it
    with pytest.raises(ValueError, match="MB when unpacked, and the limit is"):
        se.read_workbook(path, str(tmp_path))
    monkeypatch.delenv("SPREADSHEET_MAX_UNCOMPRESSED_MB")
    (tmp_path / "b.xlsx").write_bytes(data.replace(b"xl/workbook.xml", b"xl/workbooc.xml"))
    here = pytest.raises(RuntimeError, se._read_sheets, str(tmp_path / "b.xlsx"), "b.xlsx").value
    with pytest.raises(RuntimeError) as there:
        se.read_workbook(str(tmp_path / "b.xlsx"), str(tmp_path))
    assert str(there.value) == str(here) and "The workbook was not opened" in str(here)


def test_a_process_that_ends_without_a_word_is_an_error(tmp_path, monkeypatch):
    path = book(tmp_path / "a.xlsx")
    only_in_a_new_process(monkeypatch)
    set_faults(monkeypatch, crash=True)
    with pytest.raises(RuntimeError, match=r"^The reading of the workbook ended without a result \(exit code -11\)\. It was not converted\."):
        se.read_workbook(path, str(tmp_path))


def test_the_server_goes_on_while_a_workbook_is_read(tmp_path, monkeypatch):
    path = book(tmp_path / "a.xlsx", rows=30000)
    only_in_a_new_process(monkeypatch)
    done, longest = threading.Event(), 0.0
    thread = threading.Thread(target=lambda: (se.read_workbook(path, str(tmp_path)), done.set()))
    thread.start()
    steps = 0
    while not done.is_set() and thread.is_alive():
        began = time.monotonic()
        time.sleep(0.001)
        longest, steps = max(longest, time.monotonic() - began), steps + 1
    assert done.is_set() and steps > 100 and longest < 0.5


@pytest.mark.parametrize("limit,mb,line", [
    ("6442450944", "4096", "2 x 4,096 MB"), ("17179869184", "4096", None), ("6442450944", "2500", None), ("max", "4096", None), (None, "4096", None)])
def test_the_server_says_when_its_limits_do_not_fit_into_the_container(tmp_path, monkeypatch, limit, mb, line):
    file = tmp_path / "memory.max"
    if limit:
        file.write_text(limit + "\n")
    monkeypatch.setattr(rasterizer, "_CONTAINER_MEMORY", str(file))
    monkeypatch.setenv("SHREW_WORKBOOK_MAX_MB", mb)
    monkeypatch.setenv("SHREW_RASTER_MAX_MB", "2500")
    said = rasterizer.limits_too_large(places=2)
    assert (line in said and "6,144 MB" in said) if line else said is None
    assert os.environ["SHREW_WORKBOOK_MAX_MB"] == mb
