"""The text that PDFium gives for a page: a hyphen that the file calls a soft hyphen, and numbers that stand apart by letter spacing."""
import pytest

from app import rasterizer
from tests.form_files import FONT, _pdf

# The file says that the code of "-" is the soft hyphen, U+00AD.
SOFT = ("", b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def /CMapType 2 def 1 begincodespacerange <00> <FF> "
            b"endcodespacerange 2 beginbfrange <20> <2C> <0020> <2E> <7E> <002E> endbfrange 1 beginbfchar <2D> <00AD> endbfchar endcmap end end")


def read(tmp_path, body, rotate=0):
    font = FONT.replace(">>", "/ToUnicode 6 0 R >>")
    (tmp_path / "a.pdf").write_bytes(_pdf([
        "<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [4 0 R] /Count 1 >>", font,
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate {rotate} /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>",
        ("", f"BT /F1 12 Tf 72 700 Td {body} ET".encode("latin-1")), SOFT]))
    lines = rasterizer.extract_pdf_lines(str(tmp_path / "a.pdf"), [1])[1]["lines"]
    return [line["text"] for line in lines], rasterizer.extract_pdf_pages(str(tmp_path / "a.pdf"))[0]


def test_a_soft_hyphen_inside_a_part_number_is_a_hyphen(tmp_path):
    lines, text = read(tmp_path, "(Valve SS-2541-03-M, 5-6 bar) Tj")
    assert lines == ["Valve SS-2541-03-M, 5-6 bar"]
    assert "SS-2541-03-M, 5-6 bar" in text and "\xad" not in text


def test_a_word_that_is_divided_at_the_end_of_a_line_has_no_hyphen(tmp_path):
    assert rasterizer.clean_line("the hydro\xad") == "the hydro"
    assert rasterizer.clean_line("a \xad b") == "a b"


@pytest.mark.parametrize("body, right", [
    ("60 Tc (30) Tj 0 Tc ( kg) Tj", "3 0 kg"),                          # two columns of a table, one string
    ("(Total ) Tj 40 Tc (301) Tj", "Total 3 0 1"),
    ("[(4) 3200 (3) 3200 (2) 3200 (1) 3200 (0)] TJ", "4 3 2 1 0"),     # a scale that the file writes from right to left
    ("(which) Tj 8 Tc (i) Tj 0 Tc (s) Tj", "whichi s"),                 # one wide gap: the letters stand apart
    ("(12.75 and 11.1 and 1,111) Tj", "12.75 and 11.1 and 1,111"),
    ("6 Tc (NOTES 2031) Tj", "NOTES 2031"),                             # a word with wide spacing stays a word
    ("1 Tc (P-4471-B) Tj", "P-4471-B"),
])
def test_a_wide_gap_is_a_space(tmp_path, body, right):
    assert read(tmp_path, body)[0] == [right]


def test_a_wide_gap_on_a_turned_page(tmp_path):
    assert read(tmp_path, "0 1 -1 0 412 90 Tm 60 Tc (30) Tj 0 Tc ( kg) Tj", rotate=90)[0] == ["3 0 kg"]


def test_the_comparison_sees_two_joined_numbers(tmp_path):
    """The model reads "3 0" from the picture. The file's text says the same now, so nothing is named."""
    from tests.test_missing_text import Client, _convert, _reply
    read(tmp_path, "(Steel bolts M12 and nuts, number of boxes ) Tj 60 Tc (30) Tj 0 Tc ( for each site) Tj")
    said = "Steel bolts M12 and nuts, number of boxes 3 0 for each site"
    assert _convert(tmp_path / "a.pdf", tmp_path, Client(_reply([said])))["processing_log"]["missing_text"] == []


def test_a_soft_hyphen_between_small_letters_is_a_divided_word():
    assert rasterizer.clean_line("map\xadpings of P\xad101 and X\xadray") == "mappings of P-101 and X-ray"
