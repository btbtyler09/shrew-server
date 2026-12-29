"""The mark of a set box goes into the text, when the page shows it and its place is without doubt. All forms are made up."""
import pytest

from app import rasterizer
from tests.form_files import form
from tests.test_missing_text import Client, _convert, _reply
from tests.test_set_boxes import read, tick, words

ITEMS = [(72, 740, "Check sheet of the pump station, made up for a test"), (90, 700, "Seal is dry"), (90, 680, "Oil is good"), (90, 660, "Guard is there")]


def convert(tmp_path, said, boxes, items=ITEMS):
    (tmp_path / "f.pdf").write_bytes(form((words(items), boxes)))
    answer = _convert(tmp_path / "f.pdf", tmp_path, Client(_reply(said)))
    return answer["markdown"], answer["processing_log"]["missing_text"]


def sheet(first="Seal is dry"):
    return [ITEMS[0][2], first, "Oil is good", "Guard is there"]


EMPTY_FRAME = {**tick("a", True, 72, 698), "states": {"Yes": b"q 1 w 0.5 0.5 11 11 re S Q", "Off": b"q Q"}}
SET = [tick("a", True, 72, 698), tick("b", False, 72, 678), tick("c", True, 72, 658, radio=True)]


def test_the_mark_is_written_in_front_of_the_label_and_nothing_else_moves(tmp_path):
    plain, _ = convert(tmp_path, sheet(), [])
    text, missing = convert(tmp_path, sheet(), SET)
    assert text == plain.replace("Seal is dry", "☒ Seal is dry").replace("Guard is there", "◉ Guard is there") != plain
    assert missing == [{"page": 1, "text": "☒ Seal is dry", "added": True}, {"page": 1, "text": "◉ Guard is there", "added": True}]


@pytest.mark.parametrize("line, written", [
    ("- **Seal is dry**", "- **☒ Seal is dry**"), ("| 1 | Seal is dry | ok |", "| 1 | ☒ Seal is dry | ok |"),
    ("3. SEAL IS DRY", "3. ☒ SEAL IS DRY"), ("Seal is dry, 2031-03-14", "☒ Seal is dry, 2031-03-14")])
def test_the_place_in_markdown(tmp_path, line, written):
    text, missing = convert(tmp_path, sheet(line), SET[:2])
    assert written in text and missing == [{"page": 1, "text": "☒ Seal is dry", "added": True}]


@pytest.mark.parametrize("line", [
    "☐ Seal is dry",                                    # the model says something else: only the reader can decide
    "Seal is dry ☐",
    "Seal is dry\n\nNote: Seal is dry",                 # two places
    "Seal is dry\n\n☒",                                 # a mark that stands at no label
    "Seal\n\nis dry"])
def test_with_any_doubt_the_box_is_not_written(tmp_path, line):
    text, missing = convert(tmp_path, sheet(line), SET[:2])
    assert text.count("☒") == line.count("☒") and not any(entry["added"] for entry in missing)


def test_a_label_that_stands_twice_on_the_page_is_only_named(tmp_path):
    items = [*ITEMS, (90, 600, "Yes"), (150, 600, "No"), (90, 580, "Yes"), (150, 580, "No")]
    boxes = [tick("a", True, 72, 598), tick("b", False, 132, 598), tick("c", False, 72, 578), tick("d", True, 132, 578)]
    text, missing = convert(tmp_path, [*sheet(), "Yes No", "Yes No"], boxes, items)
    assert "☒" not in text and [(entry["text"], entry["added"]) for entry in missing] == [("☒ Yes", False), ("☒ No", False)]


def test_a_box_that_only_the_file_calls_set_is_named_and_not_written(tmp_path):
    text, missing = convert(tmp_path, sheet(), [EMPTY_FRAME])
    assert "☒" not in text and missing == [{"page": 1, "text": "☒ Seal is dry", "added": False,
                                            "numbers": [{"file": "☒ Seal is dry", "answer": "Seal is dry"}]}]


def test_a_box_without_a_drawing_of_its_own_has_a_tick_on_the_picture(tmp_path):
    text, missing = convert(tmp_path, sheet(), [tick("a", True, 72, 698, drawn=False)])
    assert "☒ Seal is dry" in text and missing == [{"page": 1, "text": "☒ Seal is dry", "added": True}]


def test_what_is_printed_in_the_box_is_no_mark(tmp_path):
    """The page itself has an x at this place. The form draws nothing."""
    empty = {**tick("a", True, 72, 698), "states": {"Yes": b"q Q", "Off": b"q Q"}}
    assert not any(box.get("drawn") for box in read(tmp_path, [(90, 700, "Seal is dry"), (75, 700, "X")], [empty]))


@pytest.mark.parametrize("extra", ["", "/Rotate 90", "/Rotate 180", "/Rotate 270"])
def test_the_drawing_is_found_on_a_turned_page(tmp_path, extra):
    (tmp_path / "f.pdf").write_bytes(form((words(ITEMS), SET), page_extra=extra))
    boxes = rasterizer.extract_pdf_lines(str(tmp_path / "f.pdf"), [1])[1]["boxes"]
    assert sorted((box["on"], box.get("drawn", False)) for box in boxes) == [(False, False), (True, True), (True, True)]


def test_the_setting_report_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("SHREW_MISSING_TEXT", "report")
    text, missing = convert(tmp_path, sheet(), SET)
    assert "☒" not in text and [entry["added"] for entry in missing] == [False, False]
