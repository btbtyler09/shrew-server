"""Report PDF text outside the visible page. All texts are made up."""
import re

import pypdfium2
import pytest

from app import rasterizer
from tests.form_files import form
from tests.test_missing_text import Client, _convert, _reply, production_contract  # noqa: F401
from tests.test_set_boxes import words
from tests.test_text_outside_the_page import BESIDE, SEEN, cropped


@pytest.mark.parametrize("how", ["set_cropbox", "set_mediabox"])
@pytest.mark.parametrize("turn", [0, 90])
def test_the_field_names_the_two_beside_lines(tmp_path, how, turn):
    """Both box methods and both turns report BESIDE on page one."""
    path = cropped(tmp_path, SEEN + BESIDE, how=how, turn=turn)
    answer = _convert(path, tmp_path, Client(_reply([item[2] for item in SEEN])))
    log = answer["processing_log"]
    assert log["outside_page_text_lines"] == 2
    assert len(log["outside_page_text"]) == 2
    assert {(entry["page"], entry["text"]) for entry in log["outside_page_text"]} == {
        (1, item[2]) for item in BESIDE}


def test_beside_text_stays_out_of_the_answer(tmp_path):
    """Passes today: BESIDE is already omitted from all three."""
    path = cropped(tmp_path, SEEN + BESIDE)
    answer = _convert(path, tmp_path, Client(_reply([item[2] for item in SEEN])))
    parts = (answer["markdown"], str(answer["semantic_chunks"]), str(answer["processing_log"]["missing_text"]))
    # Words shared with SEEN are visible already.
    visible = {word for _, _, text in SEEN for word in text.split()}
    outside = {word for _, _, text in BESIDE for word in text.split()} - visible
    for part in parts:
        assert outside.isdisjoint(re.findall(r"\w+", part))


def test_only_words_completely_outside_are_named(tmp_path):
    over = (250, 500, "Spare parts are in room 12 of the old hall")  # the edge is in "parts"
    path = cropped(tmp_path, [*SEEN, over])
    answer = _convert(path, tmp_path, Client(_reply([item[2] for item in SEEN] + ["Spare parts"])))
    log = answer["processing_log"]
    assert log["outside_page_text_lines"] == 1
    assert len(log["outside_page_text"]) == 1
    entry = log["outside_page_text"][0]
    assert entry["page"] == 1
    assert entry["text"].split() == ["are", "in", "room", "12", "of", "the", "old", "hall"]


def test_a_visible_neighbour_is_not_named(tmp_path):
    items = [(40, 700, "Pump P-101 flow 73.25"), (190, 700, "Motor M-7 power 45")]
    path = cropped(tmp_path, items, box=(0, 0, 180, 792))
    answer = _convert(path, tmp_path, Client(_reply(["Pump P-101 flow 73.25"])))
    log = answer["processing_log"]
    assert log["outside_page_text_lines"] == 1
    assert log["outside_page_text"] == [{"page": 1, "text": "Motor M-7 power 45"}]


def test_a_page_without_outside_text_has_no_field(tmp_path):
    """Passes today: both keys are already absent."""
    path = cropped(tmp_path, SEEN)
    answer = _convert(path, tmp_path, Client(_reply([item[2] for item in SEEN])))
    log = answer["processing_log"]
    assert "outside_page_text" not in log and "outside_page_text_lines" not in log


def test_only_the_second_page_is_named(tmp_path):
    (tmp_path / "all.pdf").write_bytes(form((words(SEEN), []), (words(SEEN + BESIDE), [])))
    pdf = pypdfium2.PdfDocument(str(tmp_path / "all.pdf"))
    pdf[1].set_cropbox(0, 0, 306, 792)
    pdf.save(str(tmp_path / "f.pdf"))
    pdf.close()
    answer = _convert(str(tmp_path / "f.pdf"), tmp_path, Client(_reply([item[2] for item in SEEN])))
    log = answer["processing_log"]
    assert log["outside_page_text_lines"] == 2
    assert len(log["outside_page_text"]) == 2
    assert {(entry["page"], entry["text"]) for entry in log["outside_page_text"]} == {
        (2, item[2]) for item in BESIDE}


def _eight_pages(tmp_path):
    """70 lines outside of each page; 9-point steps keep the lines apart."""
    pages = [(words([(40, 740, "Visible sheet text")] +
                    [(330, 700 - 9 * i, f"Outside {page} {i}") for i in range(70)]), [])
             for page in range(8)]
    (tmp_path / "all.pdf").write_bytes(form(*pages))
    pdf = pypdfium2.PdfDocument(str(tmp_path / "all.pdf"))
    for number in range(len(pdf)):
        pdf[number].set_cropbox(0, 0, 306, 792)
    pdf.save(str(tmp_path / "f.pdf"))
    pdf.close()
    return str(tmp_path / "f.pdf")


def test_the_texts_of_all_pages_together_are_capped_while_they_are_read(tmp_path):
    """A file with thousands of pages must not fill the memory before the list is cut."""
    pages = rasterizer.extract_pdf_lines(_eight_pages(tmp_path), list(range(1, 9)))
    outside = [pages[n]["outside"] for n in range(1, 9)]
    assert [len(page["texts"]) for page in outside] == [70] * 7 + [10]
    assert [page["count"] for page in outside] == [70] * 8


def test_the_list_is_capped_and_the_count_is_full(tmp_path):
    answer = _convert(_eight_pages(tmp_path), tmp_path, Client(_reply(["Visible sheet text"])))
    log = answer["processing_log"]
    assert log["outside_page_text_lines"] == 560
    assert len(log["outside_page_text"]) == 500


def test_a_failed_page_still_reports_outside_text(tmp_path):
    """A degenerate reply falls back to the visible PDF text."""
    path = cropped(tmp_path, SEEN + BESIDE)
    answer = _convert(path, tmp_path, Client("<td>0</td>" * 3000))
    log = answer["processing_log"]
    assert log["outside_page_text_lines"] == 2
    assert len(log["outside_page_text"]) == 2
    assert {entry["text"] for entry in log["outside_page_text"]} == {item[2] for item in BESIDE}
    assert all(entry["page"] == 1 for entry in log["outside_page_text"])
    visible = {word for _, _, text in SEEN for word in text.split()}
    outside = {word for _, _, text in BESIDE for word in text.split()} - visible
    assert outside.isdisjoint(re.findall(r"\w+", answer["markdown"]))
