"""A set check box or radio button whose mark is not in the answer is named in missing_text. All forms are made up."""
import time

import pytest

from app import rasterizer, set_boxes
from tests.form_files import form
from tests.test_missing_text import Client, _convert, _reply


def words(items):
    """Lines for form(): each text at its own place (x, y)."""
    return [") Tj " + " ".join(f"1 0 0 1 {x} {y} Tm ({t}) Tj" for x, y, t in items) + " ("]


def tick(name, on, x, y, size=12, radio=False, flags=4, drawn=True, high=None):
    state, high = "Yes" if on else "Off", size if high is None else high
    states = {"Yes": f"q 1.5 w 2 2 m {size - 2} {size - 2} l S Q".encode(), "Off": b"q Q"}
    return {"dict": f"/FT /Btn /T ({name}) /V /{state} /AS /{state} /Ff {32768 if radio else 0}", "rect": (x, y, x + size, y + high),
            "f": flags, **({"states": states} if drawn else {})}


def read(tmp_path, items, boxes, **extra):
    (tmp_path / "f.pdf").write_bytes(form((words(items), boxes), **extra))
    return rasterizer.extract_pdf_lines(str(tmp_path / "f.pdf"), [1])[1].get("boxes", [])


def named(boxes, answer):
    return [entry["text"] for entry in set_boxes.lost(boxes, answer)]


def one(label="Seal is dry", radio=False, on=True):
    return {"on": on, "radio": radio, "label": label, "row": "", "marks": ""}


# --- the label of a box, from the page ---------------------------------------------------------------------------

def test_the_label_stands_at_the_right_up_to_the_next_box(tmp_path):
    boxes = read(tmp_path, [(90, 700, "Day shift"), (190, 700, "Night shift"), (290, 700, "Weekend"), (72, 660, "Date: 2031-03-14")],
                 [tick("a", True, 72, 698), tick("b", False, 172, 698), tick("c", True, 272, 698)])
    assert [(b["label"], b["on"]) for b in boxes] == [("Day shift", True), ("Night shift", False), ("Weekend", True)]


def test_labels_at_the_left(tmp_path):
    boxes = read(tmp_path, [(72, 700, "Yes"), (122, 700, "No"), (172, 700, "Open")],
                 [tick("a", False, 96, 698), tick("b", True, 142, 698), tick("c", False, 204, 698)])
    assert [b["label"] for b in boxes] == ["Yes", "No", "Open"]


def test_a_number_in_front_of_the_box_is_not_its_label(tmp_path):
    boxes = read(tmp_path, [(72, 700, "1."), (104, 700, "Seal is dry"), (72, 680, "2."), (104, 680, "Oil is good")],
                 [tick("a", True, 86, 698), tick("b", False, 86, 678)])
    assert [b["label"] for b in boxes] == ["Seal is dry", "Oil is good"]


def test_the_only_box_of_a_line_takes_its_text_also_from_far(tmp_path):
    boxes = read(tmp_path, [(72, 700, "Seal is dry")], [tick("a", True, 302, 698)])
    assert named(boxes, "Seal is dry") == ["☒ Seal is dry"]


def test_the_spaces_of_a_label_are_those_of_the_file(tmp_path):
    boxes = read(tmp_path, [(90, 700, "SIZE: MEDIUM, LILIUM I AND II")], [tick("a", True, 72, 698)])
    assert boxes[0]["label"] == "SIZE: MEDIUM, LILIUM I AND II"
    line = [f") Tj {' '.join(f'1 0 0 1 {90 + 11 * i} 700 Tm ({c}) Tj' for i, c in enumerate('MEDIUM'))} ("]      # wide letters
    (tmp_path / "f.pdf").write_bytes(form((line, [tick("a", True, 72, 698)])))
    assert rasterizer.extract_pdf_lines(str(tmp_path / "f.pdf"), [1])[1]["boxes"][0]["label"].replace(" ", "") == "MEDIUM"


def test_a_question_with_yes_and_no(tmp_path):
    items = [(x, y, t) for y, q in ((700, "Is the pit dry?"), (680, "Is the power off?")) for x, t in ((72, q), (320, "Yes"), (400, "No"))]
    boxes = read(tmp_path, items, [tick("a", True, 302, 698), tick("b", False, 382, 698), tick("c", False, 302, 678), tick("d", True, 382, 678)])
    assert [(b["row"], b["label"], b["on"]) for b in boxes] == [
        ("Is the pit dry?", "Yes", True), ("Is the pit dry?", "No", False), ("Is the power off?", "Yes", False), ("Is the power off?", "No", True)]
    assert named(boxes, "Is the pit dry? Yes No\n\nIs the power off? Yes No") == ["Is the pit dry? ☒ Yes", "Is the power off? ☒ No"]


def test_boxes_in_columns_far_from_the_text_show_which_one_is_set(tmp_path):
    boxes = read(tmp_path, [(300, 720, "Yes"), (400, 720, "No"), (72, 690, "Is the pit dry?")], [tick("a", False, 302, 688), tick("b", True, 402, 688)])
    assert named(boxes, "Is the pit dry?") == ["Is the pit dry? ☐ ☒"]
    assert named(boxes, "<table><tr><th></th><th>Yes</th><th>No</th></tr><tr><td>Is the pit dry?</td><td></td><td>☒</td></tr></table>") == []


@pytest.mark.parametrize("flags", [2 | 4, 32 | 4])
def test_a_hidden_box_is_not_there(tmp_path, flags):
    assert read(tmp_path, [(90, 700, "Seal is dry")], [tick("a", True, 72, 698, flags=flags)]) == []


def test_a_box_without_a_size_or_outside_of_the_page_is_not_there(tmp_path):
    assert read(tmp_path, [(90, 700, "Seal is dry")], [tick("a", True, 72, 698, size=0), tick("b", True, 700, 698)]) == []


def test_a_page_without_a_set_box_has_no_list(tmp_path):
    assert read(tmp_path, [(90, 700, "Seal is dry")], [tick("a", False, 72, 698)]) == []


def test_a_box_without_text_beside_it_does_not_show_the_name_of_its_field(tmp_path):
    boxes = read(tmp_path, [(72, 740, "Sheet")], [tick("SecretName", True, 300, 300)])
    assert boxes[0]["label"] == "" and "SecretName" not in str(boxes)
    assert named(boxes, "Sheet") == ["☒"] and named(boxes, "Sheet\n\n☒") == []


def test_a_turned_page(tmp_path):
    line = [") Tj 0 1 -1 0 412 90 Tm (Seal is dry) Tj ("]
    (tmp_path / "f.pdf").write_bytes(form((line, [tick("a", True, 402, 72)]), page_extra="/Rotate 90"))
    boxes = rasterizer.extract_pdf_lines(str(tmp_path / "f.pdf"), [1])[1]["boxes"]
    assert [b["label"] for b in boxes] == ["Seal is dry"]


def test_a_page_full_of_boxes_does_not_take_long(tmp_path):
    n = 3000
    items = [(72 + 26 * (i % 20), 760 - 5 * (i // 20), f"b{i}") for i in range(n)]
    start = time.monotonic()
    boxes = read(tmp_path, items, [tick(f"f{i}", True, 60 + 26 * (i % 20), 760 - 5 * (i // 20), size=4) for i in range(n)])
    set_boxes.lost(boxes, "\n".join(f"b{i}" for i in range(n)))
    set_boxes.lost(boxes, "☒ b7 " * 20000)
    set_boxes.lost(boxes, " " * 200000 + "[" * 50000)
    assert time.monotonic() - start < 20


# --- is the mark in the answer? ------------------------------------------------------------------------------------

@pytest.mark.parametrize("answer", [
    "☒ Seal is dry", "☑ Seal is dry", "✓ Seal is dry", "✔ Seal is dry", "- [x] Seal is dry", "- [X] **Seal is dry**", "(x) Seal is dry", "\\[x\\] Seal is dry",
    "■ Seal is dry", "● Seal is dry", "$\\boxtimes$ Seal is dry", "$\\checkmark$ Seal is dry", "X Seal is dry", "Seal is dry X", "Seal is dry: ☒", "Seal is dry ☒",
    "<tr><td>☒</td><td>Seal is dry</td></tr>", "<tr><td>Seal is dry</td><td>x</td><td></td></tr>", "☒\n\nSeal is dry", "◉ Seal is dry", "☒ Seal is\ndry",
    "Oil ☐ Seal is dry ☒", "☐ Oil ☒ Seal is dry", "✗ Seal is dry", "&#9746; Seal is dry", '<input type="checkbox" checked> Seal is dry', "☒ SEAL IS DRY.",
])
def test_a_mark_in_a_usual_form_is_enough(answer):
    assert named([one()], answer) == []


@pytest.mark.parametrize("answer, said", [
    ("Seal is dry", "Seal is dry"), ("☐ Seal is dry", "☐ Seal is dry"), ("[ ] Seal is dry", "☐ Seal is dry"), ("$\\square$ Seal is dry", "☐ Seal is dry"),
    ("Seal is dry ☐", "☐ Seal is dry"), ("Oil ☒ Seal is dry ☐", "☐ Seal is dry"), ("Max flow. Seal is dry", "Seal is dry"),
    ("Oil is good ☒\n\nSeal is dry", "Seal is dry"),
])
def test_a_set_box_without_its_mark_is_named(answer, said):
    boxes = [one()] if "☒" not in answer else [one(), one("Oil"), one("Oil is good")]
    assert set_boxes.lost(boxes, answer)[0] == {"text": "☒ Seal is dry", "numbers": [{"file": "☒ Seal is dry", "answer": said}]}


def test_a_radio_button_has_a_round_mark():
    assert set_boxes.lost([one("Class B", radio=True)], "Class A\nClass B") == [
        {"text": "◉ Class B", "numbers": [{"file": "◉ Class B", "answer": "Class B"}]}]


def test_a_label_that_is_not_in_the_answer_has_no_text_of_the_answer():
    assert set_boxes.lost([one()], "Other text") == [{"text": "☒ Seal is dry"}]


def test_a_part_of_a_word_is_not_the_label():
    assert named([one("No")], "☒ Nozzle") == [] and named([one("No")], "Nozzle") == ["☒ No"]


def test_the_same_label_two_times_goes_by_the_place_or_by_the_number():
    pair = [one("Yes") | {"row": "Dry?"}, one("Yes", on=False) | {"row": "Safe?"}, one("Yes") | {"row": "Clean?"}]
    assert named(pair, "Dry? ☒ Yes\nSafe? ☐ Yes\nClean? ☒ Yes") == []
    assert named(pair, "Dry? ☒ Yes\nSafe? ☐ Yes\nClean? Yes") == ["Clean? ☒ Yes"]
    assert named(pair, "☒ Yes and ☒ Yes") == [] and named(pair, "☒ Yes") == ["☒ Yes"]


def test_as_many_marks_as_boxes_at_another_place_are_no_loss():
    assert named([one()], "Marked points: ☒\n\nList of points\n\nSeal is dry") == []


# --- the whole conversion ------------------------------------------------------------------------------------------

def test_the_answer_names_the_boxes_that_only_the_file_calls_set(tmp_path):
    items = [(72, 740, "PUMP CHECK SHEET"), (90, 700, "Seal is dry"), (90, 680, "Oil level is correct"), (90, 660, "Class B")]
    empty = {"states": {"Yes": b"q Q", "Off": b"q Q"}}
    boxes = [tick("a", True, 72, 698) | empty, tick("b", False, 72, 678), tick("c", True, 72, 658, radio=True) | empty]
    (tmp_path / "f.pdf").write_bytes(form((words(items), boxes)))
    answer = _convert(tmp_path / "f.pdf", tmp_path, Client(_reply(["PUMP CHECK SHEET", "Seal is dry", "Oil level is correct", "Class B"])))
    log = answer["processing_log"]
    assert log["missing_text"] == [
        {"page": 1, "text": "☒ Seal is dry", "added": False, "numbers": [{"file": "☒ Seal is dry", "answer": "Seal is dry"}]},
        {"page": 1, "text": "◉ Class B", "added": False, "numbers": [{"file": "◉ Class B", "answer": "Class B"}]}]
    assert log["missing_text_lines"] == 2 and "☒" not in answer["markdown"] and "◉" not in answer["markdown"]


@pytest.mark.parametrize("answer", ["Seal is dry: checked", "| Seal is dry | Selected |", "Seal is dry (ticked)", "Checked: Seal is dry", "- Seal is dry - **checked**"])
def test_a_state_that_is_written_as_a_word_is_a_mark(answer):
    assert set_boxes.lost([{"on": True, "radio": False, "label": "Seal is dry", "row": "", "marks": "", "line": 0}], answer) == []


@pytest.mark.parametrize("answer, said", [
    ("Seal is dry: unchecked", "☐ Seal is dry"), ("Seal is dry: not checked", "☐ Seal is dry"), ("Not selected: Seal is dry", "☐ Seal is dry"),
    ("Seal is dry checked by the works manager", "Seal is dry"), ("The list was checked. Seal is dry", "Seal is dry")])
def test_another_word_or_a_sentence_is_no_mark(answer, said):
    found = set_boxes.lost([{"on": True, "radio": False, "label": "Seal is dry", "row": "", "marks": "", "line": 0}], answer)
    assert found == [{"text": "☒ Seal is dry", "numbers": [{"file": "☒ Seal is dry", "answer": said}]}]
