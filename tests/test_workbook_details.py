"""Durations and empty results of formulas."""
import zipfile
from datetime import timedelta

import openpyxl
import pytest
from openpyxl.utils.datetime import CALENDAR_MAC_1904

from app import spreadsheet_extract as se


def _read(book, tmp_path, change=None):
    path = tmp_path / "a.xlsx"
    book.save(path)
    if change:
        parts = {}
        with zipfile.ZipFile(path) as z:
            parts = {n: z.read(n) for n in z.namelist()}
        parts["xl/worksheets/sheet1.xml"] = change(parts["xl/worksheets/sheet1.xml"])
        with zipfile.ZipFile(path, "w") as z:
            for name, data in parts.items():
                z.writestr(name, data)
    return se.read_workbook(str(path), str(tmp_path))


@pytest.mark.parametrize("value,text", [
    (timedelta(hours=40), "40:00:00"), (timedelta(hours=7, minutes=30), "7:30:00"),
    (timedelta(days=3, seconds=5), "72:00:05"), (timedelta(seconds=1.5), "0:00:01.500000")])
def test_a_duration_has_all_its_hours(tmp_path, value, text):
    book = openpyxl.Workbook()
    book.active["A1"] = value
    book.active["A1"].number_format = "[h]:mm:ss"
    assert _read(book, tmp_path)[0].rows == [[text]]


def test_a_duration_below_zero(tmp_path):
    book = openpyxl.Workbook()
    book.epoch = CALENDAR_MAC_1904
    book.active["A1"] = -0.5 / 24
    book.active["A1"].number_format = "[h]:mm"
    assert _read(book, tmp_path)[0].rows == [["-0:30:00"]]


def test_an_empty_result_is_a_result(tmp_path):
    book = openpyxl.Workbook()
    book.active.append(["a", "b", "c", "d"])
    book.active.append([1, "X1", "X2", "X3"])
    cells = {b"X1": b'<c r="B2" t="str"><f>IF(A9="","",A9)</f><v></v></c>', b"X2": b'<c r="C2" t="str"><f>IF(A8="","",A8)</f></c>',
             b"X3": b'<c r="D2"><f>A2*2</f></c>'}

    def change(xml):
        import re
        for (_, cell), place in zip(cells.items(), (b"B2", b"C2", b"D2")):
            xml, n = re.subn(rb'<c r="' + place + rb'".*?</c>', lambda m: cell, xml)
            assert n == 1
        return xml
    sheet = _read(book, tmp_path, change)[0]
    assert sheet.rows[1] == ["1", "", "", "[no stored value: =A2*2]"]
    assert sheet.cut == [{"what": "formula_values", "kept": 0, "total": 1}]
