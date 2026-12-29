"""Hard cases for the labels of check boxes and for their marks in an answer. All forms and labels are made up."""
import time

import pytest

from app import set_boxes
from app.structured_pipeline import _boxes_without_mark
from tests.test_set_boxes import named, one, read, tick, words


# A second, unlabelled set box makes the global number of marks smaller than
# the number of set boxes.  Thus a missing beside-the-label mark cannot be
# hidden by the "enough marks somewhere" fallback.  With one real mark, the
# careful result is just the unlabelled box's bare note.
def a_names(label, answer):
    return named([one(label), one("", on=True)], answer)


A_CASES = [
    pytest.param("Seal is dry", "- [x] Seal is dry", id="a_markdown_list"),
    pytest.param("Seal is dry", "- [X] **Seal is dry**", id="a_markdown_bold_list"),
    pytest.param("Seal is dry", "| [x] | Seal is dry |", id="a_gfm_mark_before"),
    pytest.param("Seal is dry", "| Seal is dry | [x] |", id="a_gfm_mark_behind"),
    pytest.param("Seal is dry", "| Mark | Label |\n| --- | --- |\n| [x] | Seal is dry |", id="a_gfm_header"),
    pytest.param("Seal is dry", "<table><thead><tr><th>Mark</th><th>Label</th></tr></thead><tbody><tr><td>[x]</td><td>Seal is dry</td></tr></tbody></table>", id="a_html_thead"),
    pytest.param("Seal is dry", "<table><tr><th colspan=\"2\">Choice</th></tr><tr><td>[x]</td><td>Seal is dry</td></tr></table>", id="a_html_colspan"),
    pytest.param("Seal is dry", "<table><tr><td rowspan=\"2\">[x]</td><td>Seal is dry</td></tr><tr><td>Notes</td></tr></table>", id="a_html_rowspan"),
    pytest.param("Seal is dry", "☒ Seal is dry", id="a_mark_in_front"),
    pytest.param("Seal is dry", "Seal is dry ☒", id="a_mark_behind"),
    pytest.param("Seal is dry", "☒\nSeal is dry", id="a_mark_line_above_own_line"),
    pytest.param("Seal is dry", "<table><tr><td>Seal is dry</td><td>☒</td></tr></table>", id="a_mark_own_html_column"),
    pytest.param("Seal is dry", "<table><tr><td>Seal is dry</td></tr><tr><td>☒</td></tr></table>", id="a_mark_own_column_next_row"),
    pytest.param("Seal is dry", "\\boxtimes Seal is dry", id="a_latex_boxtimes"),
    pytest.param("Seal is dry", "\\boxed{x} Seal is dry", id="a_latex_boxed_x"),
    pytest.param("Seal is dry", "<strong>☒</strong> <b>Seal is dry</b>", id="a_html_bold"),
    pytest.param("Seal is dry", "&#9746; Seal is dry", id="a_entity_decimal"),
    pytest.param("Seal is dry", "&#x2612; Seal is dry", id="a_entity_hex"),
    pytest.param("Seal is dry", "&check; Seal is dry", id="a_entity_named"),
    pytest.param("Seal is dry", "1. [x] Seal is dry", id="a_numbered_list_normal"),
    pytest.param("Seal is dry", "- [x] 1. Seal is dry", id="a_numbered_list_mark_before_number"),
    pytest.param("Seal is dry", "☒\n1. Seal is dry", id="a_numbered_list_mark_above"),
    pytest.param("Zone 42", "1. [x] Zone 42", id="a_label_with_number"),
    pytest.param("Seal is dry (12 mm)", "Seal is dry (12 mm) ☒", id="a_label_with_unit"),
    pytest.param("[Seal] is dry", "☒ [Seal] is dry", id="a_label_with_brackets"),
    pytest.param("\"Seal is dry\"", "☒ \"Seal is dry\"", id="a_label_with_quotes"),
    pytest.param("Seal-is-dry", "☒ Seal-is-dry", id="a_label_with_hyphen"),
    pytest.param("Café au lait", "☒ Café au lait", id="a_label_with_accent"),
    pytest.param("Café au lait", "☒ Cafe\u0301 au lait", id="a_label_with_decomposed_accent"),
    pytest.param("Зета", "☒ Зета", id="a_label_other_alphabet"),
    pytest.param("A", "☒ A", id="a_very_short_a"),
    pytest.param("1", "[x] 1", id="a_very_short_number"),
    pytest.param("No", "☒ No", id="a_very_short_no"),
]


@pytest.mark.parametrize("label,answer", A_CASES)
def test_a_right_mark_must_not_produce_a_false_note(label, answer):
    # The answer marks the named set box; the unlabelled set box is the only
    # note a careful reader should still receive.
    assert a_names(label, answer) == ["☒"]


@pytest.mark.parametrize("answer", [
    pytest.param("☒ Seal is dry | ☐ Notes\n☐ Oil is good", id="a_two_columns_target_first"),
    pytest.param("☐ Notes | ☒ Seal is dry | ☐ Other\n☐ Oil is good", id="a_three_columns_target_middle"),
])
def test_a_two_or_three_columns_of_boxes(answer):
    boxes = [one("Seal is dry"), one("Oil is good")]
    assert named(boxes, answer) == ["☒ Oil is good"]


@pytest.mark.parametrize("answer", [
    pytest.param("| ☒ | ☐ |\n| --- | --- |\n| Seal is dry | Oil is good |", id="a_gfm_marks_row_above_labels"),
    pytest.param("<table><tr><td>☒</td><td>☐</td></tr><tr><td>Seal is dry</td><td>Oil is good</td></tr></table>", id="a_html_marks_row_above_labels"),
])
def test_a_marks_and_labels_in_separate_table_rows(answer):
    # Which mark belongs to which label is not looked up: the rows have a set mark, so nothing is named.
    assert named([one("Seal is dry"), one("Oil is good", on=False)], answer) == []
    assert named([one("Seal is dry"), one("Oil is good")], answer.replace("☒", "☐")) == ["☒ Seal is dry", "☒ Oil is good"]


def test_a_labels_that_begin_with_the_same_words():
    # Seal is checked, while the longer Seal is dry label is empty.
    boxes = [one("Seal"), one("Seal is dry")]
    assert named(boxes, "☒ Seal\n☐ Seal is dry") == ["☒ Seal is dry"]


# --- losses which a reader should see ---------------------------------------------------------

@pytest.mark.parametrize("answer", [
    pytest.param("Seal is dry", id="b_no_mark"),
    pytest.param("[ ] Seal is dry", id="b_empty_markdown_box"),
    pytest.param("<input type=\"checkbox\"> Seal is dry", id="b_empty_html_input"),
    pytest.param("<input type=\"checkbox\" data-checked=\"false\"> Seal is dry", id="b_data_checked_false"),
    pytest.param("<input type=\"checkbox\" aria-checked=\"false\"> Seal is dry", id="b_aria_checked_false"),
    pytest.param("<input type=\"checkbox\" unchecked> Seal is dry", id="b_unchecked_attribute"),
])
def test_b_no_mark_or_an_empty_box_must_be_named(answer):
    assert named([one()], answer) == ["☒ Seal is dry"]


def test_b_mark_at_the_wrong_label_must_not_hide_the_set_box():
    boxes = [one(), one("Oil is good", on=False)]
    assert named(boxes, "☒ Oil is good") == ["☒ Seal is dry"] and named(boxes, "Seal is dry\n☒ Oil is good") == ["☒ Seal is dry"]


def test_b_shared_prefix_does_not_steal_the_long_labels_mark():
    # Only the longer label is checked; Seal itself is explicitly empty.
    boxes = [one("Seal"), one("Seal is dry")]
    assert named(boxes, "☒ Seal is dry\n☐ Seal") == ["☒ Seal"]


def test_b_three_far_columns_with_two_set_boxes():
    # labels() gives every box in this far-column row the same marks string.
    boxes = [{"on": on, "radio": False, "label": "", "row": "Choose", "marks": "☐ ☒ ☒"}
             for on in (False, True, True)]
    assert named(boxes, "Choose ☐ ☒ ☐") == ["Choose ☐ ☒ ☒"]
    assert set_boxes.lost(boxes, "Choose ☐ ☒ ☐")[0]["numbers"] == [{"file": "Choose ☐ ☒ ☒", "answer": "Choose ☐ ☒ ☐"}]
    assert named(boxes, "Choose ☐ ☒ ☒") == named(boxes, "<tr><td>Choose</td><td></td><td>x</td><td>x</td></tr>") == []


def test_b_the_mark_in_the_wrong_column():
    boxes = [{"on": on, "radio": False, "label": "", "row": "Is the pit dry?", "marks": "☐ ☒"} for on in (False, True)]
    assert named(boxes, "<tr><td>Is the pit dry?</td><td>☒</td><td>☐</td></tr>") == ["Is the pit dry? ☐ ☒"]
    assert named(boxes, "<tr><td>Is the pit dry?</td><td>☐</td><td>☒</td></tr>") == []


def test_c_tight_lines_do_not_mix(tmp_path):
    items = [(90, 700 - 9 * i, t) for i, t in enumerate(("Oil level", "Shaft play", "Filter fitted", "Grease applied"))]
    boxes = read(tmp_path, items, [tick(str(i), i == 2, 72, 696 - 9 * i, size=14) for i in range(4)])
    assert [b["label"] for b in boxes] == ["Oil level", "Shaft play", "Filter fitted", "Grease applied"]


# --- labels taken from the page ---------------------------------------------------------------

def test_c_label_at_the_left(tmp_path):
    boxes = read(tmp_path, [(72, 700, "Yes")], [tick("a", True, 96, 698)])
    assert [b["label"] for b in boxes] == ["Yes"]
    assert named(boxes, "Yes") == ["☒ Yes"]


def test_c_label_at_the_right(tmp_path):
    boxes = read(tmp_path, [(90, 700, "Seal is dry")], [tick("a", True, 72, 698)])
    assert [b["label"] for b in boxes] == ["Seal is dry"]
    assert named(boxes, "Seal is dry") == ["☒ Seal is dry"]


def test_c_two_boxes_in_one_line(tmp_path):
    boxes = read(tmp_path, [(90, 700, "Left choice"), (216, 700, "Right choice")],
                 [tick("a", True, 72, 698), tick("b", True, 198, 698)])
    assert [b["label"] for b in boxes] == ["Left choice", "Right choice"]
    assert named(boxes, "☒ Left choice\nRight choice") == ["☒ Right choice"]


def test_c_a_grid(tmp_path):
    items = [(90, 700, "North"), (318, 700, "East"),
             (90, 680, "South"), (318, 680, "West")]
    fields = [tick("n", True, 72, 698), tick("e", True, 300, 698),
              tick("s", False, 72, 678), tick("w", False, 300, 678)]
    boxes = read(tmp_path, items, fields)
    assert [b["label"] for b in boxes] == ["North", "East", "South", "West"]
    assert named(boxes, "North ☒\nEast ☐\nSouth ☐\nWest ☐") == ["☒ East"]


def test_c_a_small_box(tmp_path):
    boxes = read(tmp_path, [(90, 700, "Tiny")], [tick("a", True, 72, 700, size=4)])
    assert [b["label"] for b in boxes] == ["Tiny"]
    assert named(boxes, "Tiny") == ["☒ Tiny"]


def test_c_a_large_box(tmp_path):
    boxes = read(tmp_path, [(100, 700, "Large")], [tick("a", True, 72, 698, size=24)])
    assert [b["label"] for b in boxes] == ["Large"]
    assert named(boxes, "Large") == ["☒ Large"]


def test_c_mixed_left_and_right_labels(tmp_path):
    boxes = read(tmp_path, [(72, 700, "Left label"), (268, 700, "Right label")],
                 [tick("a", True, 140, 698), tick("b", True, 250, 698)])
    assert [b["label"] for b in boxes] == ["Left label", "Right label"]
    assert named(boxes, "Left label ☒\nRight label ☐") == ["☒ Right label"]


# --- speed, malformed-looking but possible answers, and integration --------------------------

def test_d_empty_input_has_no_boxes():
    assert named([], "") == []


def test_d_empty_answer_still_names_a_set_box():
    assert named([one()], "") == ["☒ Seal is dry"]


@pytest.mark.parametrize("answer", [
    pytest.param("x" * 200000 + " ☒ Seal is dry", id="d_very_long_word_line"),
    pytest.param("[" * 50000 + " ☒ Seal is dry", id="d_very_long_bracket_line"),
])
def test_d_very_long_lines(answer):
    start = time.monotonic()
    result = a_names("Seal is dry", answer)
    assert result == ["☒"]
    assert time.monotonic() - start < 5


def test_d_five_thousand_equal_labels_all_marked():
    boxes = [one("Same") for _ in range(5000)]
    answer = "\n".join("☒ Same" for _ in range(5000))
    start = time.monotonic()
    result = named(boxes, answer)
    assert time.monotonic() - start < 20
    assert len(result) == 0


def test_d_pipeline_uses_the_page_boxes():
    pr = {"page": 1, "ok": True, "data": {"semantic_chunks": [{"content": "Seal is dry"}]}}
    source = {1: {"boxes": [one()]}}
    assert _boxes_without_mark([pr], source) == [{
        "page": 1, "text": "☒ Seal is dry", "added": False,
        "numbers": [{"file": "☒ Seal is dry", "answer": "Seal is dry"}],
    }]
