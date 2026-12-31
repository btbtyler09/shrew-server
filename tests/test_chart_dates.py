"""Dates in charts follow the format of their source."""

from datetime import datetime, timedelta

import openpyxl
import pytest
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.data_source import (
    AxDataSource, NumData, NumFmt, NumRef, NumVal, StrData, StrRef, StrVal,
)
from openpyxl.utils.datetime import CALENDAR_MAC_1904, to_excel

from app import spreadsheet_extract

DAY = datetime(2031, 3, 4, 13, 30)
FORMATS = [
    ("yyyy", "2031"),
    ("mmm-yy", "Mar-31"),
    ("m/d/yyyy", "2031-03-04"),
    ("yyyy-mm-dd", "2031-03-04"),
    ("d-mmm", "4-Mar"),
]


def _cell_book(code, value=DAY, epoch=None):
    book = openpyxl.Workbook()
    if epoch is not None:
        book.epoch = epoch
    sheet = book.active
    sheet.title = "Data"
    sheet.append(["Day", "Amount"])
    sheet.append([value, 5])
    sheet["A2"].number_format = code
    chart = BarChart()
    chart.title = "Flow"
    chart.add_data(Reference(sheet, min_col=2, min_row=1, max_row=2), titles_from_data=True)
    chart.set_categories(Reference(sheet, min_col=1, min_row=2, max_row=2))
    sheet.add_chart(chart, "D2")
    return book


def _stored_book(code, value=DAY, epoch=None, cached=None):
    book = _cell_book(code, value, epoch)
    series = book.active._charts[0].series[0]
    if isinstance(value, str):
        series.cat = AxDataSource(strRef=StrRef(
            f="[1]Old!$A$2", strCache=StrData(ptCount=1, pt=[StrVal(idx=0, v=value)])))
    else:
        if cached is None:
            cached = to_excel(value, book.epoch) if isinstance(value, datetime) else value
        series.cat = AxDataSource(numRef=NumRef(
            f="[1]Old!$A$2", numCache=NumData(formatCode=code, ptCount=1, pt=[NumVal(idx=0, v=cached)])))
    series.val.numRef.f = "[1]Old!$B$2"
    series.val.numRef.numCache = NumData(formatCode="General", ptCount=1, pt=[NumVal(idx=0, v=5)])
    return book


def _read(book, tmp_path):
    path = tmp_path / "book.xlsx"
    book.save(path)
    return spreadsheet_extract.read_workbook(str(path), str(tmp_path))[0].charts[0]


def _rows(text):
    return [line for line in text.splitlines() if line.startswith("|")][2:]


@pytest.mark.parametrize("code, expected", FORMATS)
def test_dates_in_cells_follow_the_cell_format(tmp_path, code, expected):
    assert _rows(_read(_cell_book(code), tmp_path)) == [f"| {expected} | 5 |"]


@pytest.mark.parametrize("code, expected", FORMATS)
def test_dates_in_the_chart_copy_follow_its_format(tmp_path, code, expected):
    assert _rows(_read(_stored_book(code), tmp_path)) == [f"| {expected} | 5 |"]


@pytest.mark.parametrize("cached", [False, True])
def test_dates_from_1904_follow_the_cell_or_chart_format(tmp_path, cached):
    book = _stored_book("mmm-yy", epoch=CALENDAR_MAC_1904) if cached else _cell_book("mmm-yy", epoch=CALENDAR_MAC_1904)
    assert _rows(_read(book, tmp_path)) == ["| Mar-31 | 5 |"]


def test_the_first_day_of_1904_is_a_date(tmp_path):
    book = _stored_book("mmm-yy", epoch=CALENDAR_MAC_1904, cached=0)
    assert _rows(_read(book, tmp_path)) == ["| Jan-04 | 5 |"]


@pytest.mark.parametrize("cached", [False, True])
def test_text_is_not_a_date(tmp_path, cached):
    book = _stored_book("yyyy", value="Not a date") if cached else _cell_book("yyyy", value="Not a date")
    assert _rows(_read(book, tmp_path)) == ["| Not a date | 5 |"]


@pytest.mark.parametrize("cached", [False, True])
def test_numbers_on_the_axis_stay_numbers(tmp_path, cached):
    book = _stored_book("General", value=10) if cached else _cell_book("General", value=10)
    assert _rows(_read(book, tmp_path)) == ["| 10 | 5 |"]


@pytest.mark.parametrize("cached", [False, True])
def test_the_axis_format_overrides_the_source_format(tmp_path, cached):
    book = _stored_book("yyyy") if cached else _cell_book("yyyy")
    book.active._charts[0].x_axis.numFmt = NumFmt(formatCode="mmm-yy", sourceLinked=False)
    assert _rows(_read(book, tmp_path)) == ["| Mar-31 | 5 |"]


def test_the_axis_format_can_date_a_general_chart_copy(tmp_path):
    book = _stored_book("General")
    book.active._charts[0].x_axis.numFmt = NumFmt(formatCode="mmm-yy", sourceLinked=False)
    assert _rows(_read(book, tmp_path)) == ["| Mar-31 | 5 |"]


def test_a_linked_axis_uses_the_cell_format(tmp_path):
    book = _cell_book("mmm-yy")
    book.active._charts[0].x_axis.numFmt = NumFmt(formatCode="d-mmm", sourceLinked=True)
    assert _rows(_read(book, tmp_path)) == ["| Mar-31 | 5 |"]


@pytest.mark.parametrize("cached", [None, 1.5])
def test_hours_above_24_are_not_a_date(tmp_path, cached):
    """36 hours in the format [h]:mm. The chart copy has the number 1.5 only."""
    book = _cell_book("[h]:mm", timedelta(hours=36)) if cached is None else _stored_book("[h]:mm", cached, cached=cached)
    assert _rows(_read(book, tmp_path)) == ["| 36:00:00 | 5 |"]
