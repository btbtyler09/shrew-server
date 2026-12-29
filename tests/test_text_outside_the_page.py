"""A PDF can hold text outside of the visible page: beside a cropped page, or beyond the edge of the sheet.
Nobody sees it, so it is no text of the page. All files are made up."""
import pypdfium2
import pytest

from app import rasterizer
from tests.form_files import form, text_field
from tests.test_missing_text import Client, _convert, _reply
from tests.test_set_boxes import words

SEEN = [(40, 700, "Pump station notes, made up for a test"), (40, 600, "The seal is dry and the oil is good"), (40, 400, "The motor runs at 1450 rpm")]
BESIDE = [(330, 600, "Old remark number 4711 that nobody sees"), (330, 350, "The motor runs at 1470 rpm")]


def cropped(tmp_path, items, fields=(), box=(0, 0, 306, 792), how="set_cropbox", turn=0):
    (tmp_path / "all.pdf").write_bytes(form((words(items), list(fields))))
    pdf = pypdfium2.PdfDocument(str(tmp_path / "all.pdf"))
    getattr(pdf[0], how)(*box)
    pdf[0].set_rotation(turn)
    pdf.save(str(tmp_path / "f.pdf"))
    pdf.close()
    return str(tmp_path / "f.pdf")


def lines(path):
    return [line["text"] for line in rasterizer.extract_pdf_lines(path, [1])[1]["lines"]]


@pytest.mark.parametrize("how", ["set_cropbox", "set_mediabox"])
@pytest.mark.parametrize("turn", [0, 90])
def test_text_beside_the_visible_page_is_no_line_of_it(tmp_path, how, turn):
    assert set(lines(cropped(tmp_path, SEEN + BESIDE, how=how, turn=turn))) == {item[2] for item in SEEN}


def test_the_answer_does_not_get_it_and_no_loss_is_named(tmp_path):
    path = cropped(tmp_path, SEEN + BESIDE)
    answer = _convert(path, tmp_path, Client(_reply([item[2] for item in SEEN])))
    assert "4711" not in answer["markdown"] and "1470" not in answer["markdown"]
    assert answer["processing_log"]["missing_text"] == []


def test_a_line_that_goes_over_the_edge_keeps_each_word_of_which_a_part_is_seen(tmp_path):
    over = (250, 500, "Spare parts are in room 12 of the old hall")         # the edge is in "parts"
    assert "Spare parts" in lines(cropped(tmp_path, [*SEEN, over]))


def test_a_neighbour_at_the_same_height_does_not_come_with_the_line(tmp_path):
    """PDFium makes one line of both."""
    path = cropped(tmp_path, [(40, 700, "Pump P-101 flow 73.25"), (190, 700, "Motor M-7 power 45")], box=(0, 0, 180, 792))
    assert lines(path) == ["Pump P-101 flow 73.25"]


def test_a_field_beside_the_visible_page_is_not_read(tmp_path):
    fields = [text_field("a", "73.25", (100, 500, 180, 514)), text_field("b", "99.75", (400, 500, 480, 514))]
    path = cropped(tmp_path, SEEN, fields)
    assert any("73.25" in line for line in lines(path)) and not any("99.75" in line for line in lines(path))
    assert "73.25" in rasterizer.extract_pdf_text(path) and "99.75" not in rasterizer.extract_pdf_text(path)


class Page:
    def __init__(self, *box):
        self.box = box

    def get_bbox(self):
        return self.box


@pytest.mark.parametrize("page, box, on", [
    (Page(0, 0, 306, 792), (0, 0, 0, 0), True),             # a letter without a size at the corner
    (Page(0, 0, 306, 792), (300, 10, 320, 20), True),       # a part of it is on the page
    (Page(0, 0, 306, 792), (307, 10, 320, 20), False),
    (Page(0, 0, 306, 792), (320, 20, 307, 10), False),      # corners the other way round
    (Page(50, 50, 50, 50), (300, 10, 320, 20), True)])      # a page box without a size proves nothing
def test_what_counts_as_on_the_page(page, box, on):
    assert rasterizer._on_the_page(page, *box) is on


def test_a_letter_without_a_size_counts_by_its_starting_point(tmp_path, monkeypatch):
    path = cropped(tmp_path, SEEN + BESIDE, box=(20, 0, 306, 792))
    monkeypatch.setenv("SHREW_RASTER_INPROC", "1")
    real = pypdfium2.raw.FPDFText_GetCharBox

    def broken(textpage, index, *places):
        real(textpage, index, *places)
        for place in places:
            place.value = 0
        return 1
    monkeypatch.setattr(pypdfium2.raw, "FPDFText_GetCharBox", broken)
    assert {item[2] for item in SEEN} <= set(lines(path))
