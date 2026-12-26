"""Durations, empty results of formulas, and the points of charts."""
import zipfile
from datetime import timedelta

import openpyxl
import pytest
from openpyxl.chart import BarChart, LineChart, Reference, Series
from openpyxl.chart.data_source import AxDataSource, NumData, NumDataSource, NumRef, NumVal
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


def _chart(book, kind, values, names=None):
    chart = kind()
    chart.title = "Flow"
    chart.add_data(Reference(book["Data"], range_string=f"Data!{values}"))
    if names:
        chart.set_categories(Reference(book["Data"], range_string=f"Data!{names}"))
    book["Data"].add_chart(chart, "H2")


def _data(rows):
    book = openpyxl.Workbook()
    book.active.title = "Data"
    for row in rows:
        book.active.append(row)
    return book


def test_values_without_a_category_are_in_the_table(tmp_path):
    book = _data([["n", "v"], ["a", 11], ["b", 12], ["c", 13], ["d", 14], ["e", 15]])
    _chart(book, BarChart, "$B$2:$B$8", "$A$2:$A$4")
    text = _read(book, tmp_path)[0].charts[0]
    rows = [line for line in text.splitlines() if line.startswith("|")][2:]
    assert rows == ["| a | 11 |", "| b | 12 |", "| c | 13 |", "|  | 14 |", "|  | 15 |"]


@pytest.mark.parametrize("last,total", [(9, 8), (999999, 8), (6, 5)])
def test_the_answer_names_the_points_of_a_chart_over_the_limit(tmp_path, monkeypatch, last, total):
    monkeypatch.setattr(se, "SPREADSHEET_MAX_ROWS", 5)
    book = _data([["v"], *[[i] for i in range(8)]])
    _chart(book, LineChart, f"$A$2:$A${last}")
    cut = [c for c in _read(book, tmp_path)[0].cut if c["what"] == "chart_points"]
    assert cut == ([{"what": "chart_points", "kept": 5, "total": total}] if total > 5 else [])


def test_points_that_only_the_chart_holds_are_counted_too(tmp_path, monkeypatch):
    monkeypatch.setattr(se, "SPREADSHEET_MAX_ROWS", 5)
    book = _data([["v"], [1]])
    chart = LineChart()
    cache = NumData(ptCount=7, pt=[NumVal(idx=i, v=str(i)) for i in range(7)])
    series = Series(Reference(book.active, range_string="Data!$A$2:$A$2"))
    series.val = NumDataSource(numRef=NumRef(f="[1]Old!$A$1:$A$7", numCache=cache))
    chart.series.append(series)
    book.active.add_chart(chart, "C3")
    sheet = _read(book, tmp_path)[0]
    assert {"what": "chart_points", "kept": 5, "total": 7} in sheet.cut
    assert any("only the first 5 of 7 chart points" in line for line in se.cut_text(sheet))


@pytest.mark.parametrize("mac,day", [(True, "2026-01-01"), (False, "2021-12-31")])
def test_the_dates_of_a_chart_count_from_the_first_day_of_the_workbook(tmp_path, mac, day):
    book = _data([["v"], [1]])
    if mac:
        book.epoch = CALENDAR_MAC_1904
    chart = LineChart()
    series = Series(Reference(book.active, range_string="Data!$A$2:$A$2"))
    dates = NumData(formatCode="yyyy\\-mm\\-dd", ptCount=1, pt=[NumVal(idx=0, v="44561")])
    series.cat = AxDataSource(numRef=NumRef(f="[1]Old!$A$1", numCache=dates))
    chart.series.append(series)
    book.active.add_chart(chart, "C3")
    assert f"| {day} | 1 |" in _read(book, tmp_path)[0].charts[0]
