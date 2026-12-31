"""Dates and times as the sheet shows them: a cell that shows "1960" is not the 1st of January 1960."""
from datetime import datetime, time

import openpyxl
import pytest
from openpyxl.utils.datetime import CALENDAR_MAC_1904

from app import number_format, spreadsheet_extract

DAY, NOON = datetime(2031, 3, 4), datetime(2031, 3, 4, 13, 30)
MONEY = 44                                          # the built-in format with this number


def shown(tmp_path, value, code, epoch=None):
    book = openpyxl.Workbook()
    if epoch:
        book.epoch = epoch
    cell = book.active["A1"]
    cell.value = value
    cell.number_format = openpyxl.styles.numbers.BUILTIN_FORMATS[code] if isinstance(code, int) else code
    book.save(tmp_path / "a.xlsx")
    return spreadsheet_extract.read_workbook(str(tmp_path / "a.xlsx"), str(tmp_path))[0].rows[0][0]


@pytest.mark.parametrize("value, code, text", [
    # A part of a date is written as it is shown.
    (datetime(1960, 1, 1), "yyyy", "1960"), (DAY, "yy", "31"), (DAY, "mmm-yy", "Mar-31"), (DAY, 17, "Mar-31"), (DAY, "[$-409]mmm\\-yy;@", "Mar-31"),
    (DAY, "mmmm yyyy", "March 2031"), (DAY, "yyyy-mm", "2031-03"), (DAY, "m/yy", "3/31"), (DAY, "mmm 'yy", "Mar '31"), (DAY, "mmmmm", "M"),
    (DAY, "d", "4"), (DAY, "dd.mm.", "04.03."), (DAY, "d-mmm", "4-Mar"), (DAY, "ddd", "Tue"), (DAY, "dddd, d mmmm", "Tuesday, 4 March"), (5, "d", "5"),
    (DAY, '"FY "yyyy', "FY 2031"), (DAY, '"Week of "mmm d', "Week of Mar 4"), (NOON, "mmm-yy", "Mar-31"), (NOON, "d mmm h:mm", "4 Mar 13:30"),
    (NOON, "ddd h:mm AM/PM", "Tue 1:30 PM"), (datetime(2031, 3, 4, 0, 5, 7), "d mmm hh:mm:ss", "4 Mar 00:05:07"),
    # A whole date and a time keep their forms, with the words beside them.
    (DAY, "m/d/yyyy", "2031-03-04"), (DAY, "dddd, mmmm d, yyyy", "2031-03-04"), (DAY, '"Issued "m/d/yyyy', "Issued 2031-03-04"),
    (DAY, 'yyyy-mm-dd" (planned)"', "2031-03-04 (planned)"), (NOON, "m/d/yy h:mm", "2031-03-04T13:30:00"), (NOON, 'yyyy-mm-dd"T"hh:mm:ss', "2031-03-04T13:30:00"),
    (time(9, 5), 'hh:mm" ET"', "09:05:00 ET"), (time(9, 5), 'h" h "mm" min"', "09:05:00"), (DAY, 'yyyy"年"m"月"d"日"', "2031-03-04"), (time(0, 4, 7), "mm:ss", "00:04:07"),
    # What the sheet does not show is left out.
    (NOON, "yyyy-mm-dd", "2031-03-04"), (NOON, "h:mm", "13:30:00"), (1.5, "h:mm", "12:00:00"),
    # An empty cell that a formula points to has the value 0. Excel shows 1/0/1900.
    (0, "m/d/yyyy", "1900-01-00"), (0, "mmm-yy", "Jan-00"), (0, "dddd", "Saturday"), (0, "h:mm", "00:00:00"), (0, "yyyy-mm-dd hh:mm", "1900-01-00"),
    (-0.0625, "h:mm", "-01:30:00"),
])
def test_a_date_as_the_sheet_shows_it(tmp_path, value, code, text):
    assert shown(tmp_path, value, code) == text


@pytest.mark.parametrize("code, text", [
    ("[$-411]ge.m.d", "2031-03-04"), ('[$-411]ggge"年"m"月"d"日"', "2031-03-04"), ("ggge", "2031"), ('[$-411]gge"年"', "2031年"),
    ('"kg "yyyy', "kg 2031"), ("yyyy\\g", "2031g"),        # a "g" that is a text stays
])
def test_the_era_of_a_japanese_date_is_left_out(tmp_path, code, text):
    assert number_format.moment(DAY, code) == text
    if "m" in code:                                     # openpyxl takes "ggge" alone for the format of a number
        assert shown(tmp_path, DAY, code) == text


def test_a_date_without_a_date_format():
    """In the "Strict Open XML" format a date can stand in a cell with any format."""
    for code in ("General", "", "@", "[Red]General", "0.0"):
        assert number_format.moment(DAY, code) == "2031-03-04" and number_format.moment(NOON, code) == "2031-03-04T13:30:00"
    assert number_format.moment(DAY.date(), "yyyy") == "2031" and number_format.moment(time(9, 5), "General") == "09:05:00"


def test_dates_from_1904(tmp_path):
    for value, code, text in ((datetime(1960, 1, 1), "yyyy", "1960"), (0, "mmm-yy", "Jan-04"), (0, "d", "1"), (0.5625, "h:mm", "13:30:00"),
                              (-0.0625, "h:mm", "-01:30:00"), (NOON, "h:mm", "13:30:00")):
        assert shown(tmp_path, value, code, CALENDAR_MAC_1904) == text


@pytest.mark.parametrize("value, code, text", [
    # An arrow down says that the number is negative. With a minus too, it would say it twice.
    (-0.021, "▲0.0%;▼0.0%", "▼2.1%"), (0.021, "▲0.0%;▼0.0%", "▲2.1%"), (-3.2, '[Green]"▲ "0.0;[Red]"▼ "0.0', "▼ 3.2"), (-0.021, '0.0%"↑";0.0%"↓"', "2.1%↓"),
    (-0.021, '0.0%;0.0%"*"', "-2.1%*"),             # a sign that says nothing: the minus stays
    # A sign in place of a number is a word.
    (1, '"✓";;"✗"', "✓"), (0, '"✓";;"✗"', "✗"), (-1, '"✓";;"✗"', "-1"), (3, '[Green]"●";[Red]"●"', "● [stored value: 3]"), (0, '0;-0;"-"', "0"),
    (1234.5, MONEY, "$1234.50"), (-1234.5, MONEY, "($1234.50)"), ("Total", MONEY, "Total"),
])
def test_signs(tmp_path, value, code, text):
    assert shown(tmp_path, value, code) == text


@pytest.mark.parametrize("code", ["y" * 1_000_000, '"y' * 500_000, "[h" * 500_000, "ms" * 500_000])
def test_a_very_long_date_format_ends(code):
    import time as clock
    began = clock.process_time()
    number_format.moment(DAY, code)
    assert clock.process_time() - began < 1
