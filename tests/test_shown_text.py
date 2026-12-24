"""What a cell shows and its stored value does not say: superscripts, struck-out text,
and the words and signs of its number format. "5 × 10⁶" as "5 × 106" is a wrong number."""
from datetime import datetime

import openpyxl
import pytest
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.styles import Font
from openpyxl.utils.datetime import CALENDAR_MAC_1904

from app import spreadsheet_extract


def shown(tmp_path, value, code=None, font=None, epoch=None):
    book = openpyxl.Workbook()
    if epoch:
        book.epoch = epoch
    cell = book.active["A1"]
    cell.value = value
    if code:
        cell.number_format = code
    if font:
        cell.font = font
    book.save(tmp_path / "a.xlsx")
    return spreadsheet_extract.read_workbook(str(tmp_path / "a.xlsx"), str(tmp_path))[0].rows[0][0]


def up(text):
    return TextBlock(InlineFont(vertAlign="superscript"), text)


def down(text):
    return TextBlock(InlineFont(vertAlign="subscript"), text)


def out(text):
    return TextBlock(InlineFont(strike=True), text)


@pytest.mark.parametrize("parts, text", [
    (["Load 5 × 10", up("6"), " N"], "Load 5 × 10⁶ N"),
    (["2.5·10", up("-3"), " m/s", up("2")], "2.5·10⁻³ m/s²"),
    (["2.5·10", up("\u22123")], "2.5·10⁻³"),
    (["10", up("0.5")], "10^{0.5}"),
    (["10", up("n")], "10^{n}"),
    (["the 1", up("st"), " and 22", up("nd"), " test"], "the 1st and 22nd test"),
    (["Shrew", up("TM")], "ShrewTM"),
    (["Rate 5", up("[3]")], "Rate 5[3]"),
    (["log", down("10"), "5"], "log₁₀5"),
    (["H", down("2"), "S"], "H2S"),                    # reads right, and the search finds it
    (["Torque ", out("45"), " 54 N·m"], "Torque ~~45~~ 54 N·m"),
    (["Torque ", out("4"), out("5 "), "54 N·m"], "Torque ~~45~~ 54 N·m"),
    (["A", out(" "), "B"], "A B"),
])
def test_parts_of_a_text(tmp_path, parts, text):
    assert shown(tmp_path, CellRichText(parts)) == text


def test_a_cell_that_is_struck_out(tmp_path):
    assert shown(tmp_path, "Old seal", font=Font(strike=True)) == "~~Old seal~~"
    assert shown(tmp_path, 45.5, "0.0", Font(strike=True)) == "~~45.5~~"


@pytest.mark.parametrize("value, code, text", [
    (0.02, '[<0.05]"< 0.05";0.00', "< 0.05"),
    (0.07, '[<0.05]"< 0.05";0.00', "0.07"),
    (0.05, '"±"0.00', "±0.05"),
    (0.05, "±0.00", "±0.05"),
    (0.05, '"<"0.00', "<0.05"),
    (5.8, "+0.0;-0.0", "+5.8"),
    (-5.8, "+0.0;-0.0", "-5.8"),
    (-5, '0;"5 below limit"', "5 below limit"),
    (-5, '0" above";0" below"', "5 below"),
    (5, '0" above";0" below"', "5 above"),
    (1, '"yes";;"no"', "yes"),
    (0, '"yes";;"no"', "no"),
    (-3, '"yes";;"no"', "-3"),
    (0, '0;-0;"none"', "none"),
    (1, '[=1]"open";[=0]"closed";General', "open"),
    (0, '[=1]"open";[=0]"closed";General', "closed"),
    (7, '[=1]"open";[=0]"closed";General', "7"),
    (508015, '"B0-"000"-"000', "B0-508-015"),
    (15, '"B0-"000"-"000', "B0-000-015"),
    (5550815, "000-0000", "555-0815"),
    (5550815, "[<=9999999]###-####;(###) ###-####", "555-0815"),
    (8005550815, "[<=9999999]###-####;(###) ###-####", "(800) 555-0815"),
    (12, "[<=9999999]###-####;(###) ###-####", "12"),
    (0.6875, '# ??/16" in"', "0.6875 in"),
    (1234567, '# ##0" kg"', "1234567 kg"),
    (5.25, '000"-"000', "5.25"),
    (5, '0"; "0"x"', "0; 5x"),
    (5, '0" a_b"', "5 a_b"),
    # As before: no digit is taken away, and a sign that says nothing new stays out.
    (0, '_-* #,##0.00_-;-* #,##0.00_-;_-* "-"??_-;_-@_-', "0"),
    (0, "0;-0;;@", "0"),
    (0, ";;;", "0"),
    (-5, '0" mm";[Red]0" mm"', "-5 mm"),
    (-4508.05, "#,##0.00;(#,##0.00)", "(4508.05)"),
    (88000, '#,##0,"k"', "88000"),
    (1234.56, "#,##0", "1234.56"),
    (1058.5, '#,##0.00 "€"', "1058.50 €"),
    (1058.5, "[$€-407] #,##0.00", "€1058.50"),
    (0.0825, "0.00%", "8.25%"),
    (742, "00000", "00742"),
    (-1234.5, '\\$#,##0.00;"($"#,##0.00\\)', "($1234.50)"),
    (690912, '"abc"', "abc [stored value: 690912]"),
    ("S5-0815", '@" (checked)"', "S5-0815 (checked)"),
    ("S5-0815", '0;-0;0;"part "@', "part S5-0815"),
    ("S5-0815", ";;;", "S5-0815"),
])
def test_the_words_and_signs_of_a_number_format(tmp_path, value, code, text):
    assert shown(tmp_path, value, code) == text


def test_the_first_day_of_a_workbook_that_counts_from_1904(tmp_path):
    assert shown(tmp_path, datetime(1904, 1, 1), "yyyy-mm-dd", epoch=CALENDAR_MAC_1904) == "1904-01-01"
    assert shown(tmp_path, datetime(1904, 1, 1, 12, 30), "yyyy-mm-dd hh:mm", epoch=CALENDAR_MAC_1904) == "1904-01-01T12:30:00"
    assert shown(tmp_path, 0.5, "hh:mm", epoch=CALENDAR_MAC_1904) == "12:00:00"
