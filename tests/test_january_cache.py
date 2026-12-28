"""Chart caches are used only when their cell source has no values."""
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference, ScatterChart, Series
from openpyxl.chart.data_source import NumData, NumVal, StrData, StrRef, StrVal

from app.spreadsheet_extract import extract_spreadsheet


VALUES = [11, 22, 33]
CATEGORIES = ["alpha", "beta", "gamma"]


def _cache_bar(chart, sheet, with_cells):
    if with_cells:
        for row, (category, value) in enumerate(zip(CATEGORIES, VALUES), 1):
            sheet.cell(row=row, column=1, value=category)
            sheet.cell(row=row, column=2, value=value)
    chart.add_data(Reference(sheet, min_col=2, min_row=1, max_row=3), titles_from_data=False)
    chart.set_categories(Reference(sheet, min_col=1, min_row=1, max_row=3))
    series = chart.series[0]
    series.val.numRef.numCache = NumData(
        ptCount=3, pt=[NumVal(idx=i, v=value) for i, value in enumerate([90, 91, 92] if with_cells else VALUES)])
    series.cat.numRef = None
    series.cat.strRef = StrRef(
        f=f"'{sheet.title}'!$A$1:$A$3",
        strCache=StrData(ptCount=3, pt=[StrVal(idx=i, v=value) for i, value in enumerate(["old", "stale", "copy"] if with_cells else CATEGORIES)]))


def _bar_book(path, with_cells=True, source_sheet=True):
    book = Workbook()
    sheet = book.active
    sheet.title = "Quiet Data"
    chart = BarChart()
    chart.title = "Copied chart"
    _cache_bar(chart, sheet, with_cells)
    board = book.create_sheet("Chart Board")
    board.add_chart(chart, "A1")
    if not source_sheet:
        book.remove(sheet)
    book.save(path)


def _extract(path, tmp_path):
    return extract_spreadsheet(str(path), str(tmp_path))


def test_empty_cells_use_the_chart_copy(tmp_path):
    path = tmp_path / "empty.xlsx"
    _bar_book(path, with_cells=False)
    text = _extract(path, tmp_path)
    assert "| alpha | 11 |" in text
    assert "| beta | 22 |" in text
    assert "| gamma | 33 |" in text


def test_missing_sheet_uses_the_chart_copy(tmp_path):
    path = tmp_path / "missing.xlsx"
    _bar_book(path, with_cells=False, source_sheet=False)
    text = _extract(path, tmp_path)
    assert "| alpha | 11 |" in text
    assert "| beta | 22 |" in text
    assert "| gamma | 33 |" in text


def test_cells_win_over_an_old_chart_copy(tmp_path):
    path = tmp_path / "cells-win.xlsx"
    _bar_book(path, with_cells=True)
    text = _extract(path, tmp_path)
    assert "| alpha | 11 |" in text
    assert "| beta | 22 |" in text
    assert "| gamma | 33 |" in text
    assert "old" not in text
    assert "90" not in text


def test_scatter_uses_copies_when_both_cell_ranges_are_empty(tmp_path):
    book = Workbook()
    sheet = book.active
    sheet.title = "Quiet Data"
    chart = ScatterChart()
    chart.title = "Copied scatter"
    xref = Reference(sheet, min_col=1, min_row=1, max_row=3)
    yref = Reference(sheet, min_col=2, min_row=1, max_row=3)
    series = Series(yref, xref)
    series.xVal.numRef.numCache = NumData(
        ptCount=3, pt=[NumVal(idx=i, v=value) for i, value in enumerate([1, 2, 3])])
    series.yVal.numRef.numCache = NumData(
        ptCount=3, pt=[NumVal(idx=i, v=value) for i, value in enumerate(VALUES)])
    chart.series.append(series)
    sheet.add_chart(chart, "D1")
    path = tmp_path / "scatter.xlsx"
    book.save(path)
    text = _extract(path, tmp_path)
    assert "| 1 | 11 |" in text
    assert "| 2 | 22 |" in text
    assert "| 3 | 33 |" in text


def test_empty_cells_and_no_chart_copy_stay_empty(tmp_path):
    book = Workbook()
    sheet = book.active
    sheet.title = "Quiet Data"
    chart = BarChart()
    chart.add_data(Reference(sheet, min_col=2, min_row=1, max_row=3), titles_from_data=False)
    chart.set_categories(Reference(sheet, min_col=1, min_row=1, max_row=3))
    sheet.add_chart(chart, "D1")
    path = tmp_path / "both-empty.xlsx"
    book.save(path)
    text = _extract(path, tmp_path)
    assert "11" not in text
    assert "alpha" not in text
    assert "|  |  |" in text
