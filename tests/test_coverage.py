"""Lines of the source that the model's page does not have. All text is made up."""

import pytest

from app.coverage import DOUBTFUL, MISSING, PRESENT, PageIndex, check_page, is_sound, single_margin_lines, text_lines

PAGE = PageIndex(
    "The supplier delivers twelve pumps to the harbor. Payment follows within 30 days.\n"
    "<table><tr><th>Item</th><th>Amount</th></tr><tr><td>Pump &amp; seal</td><td>1,250.50</td></tr></table>\n"
    "The contract ends on 4 March 2031. JOB AUTHORITY is given by the board. A memo follows.")


@pytest.mark.parametrize("line, state", [
    ("The supplier delivers twelve pumps to the harbor.", PRESENT),
    ("**The supplier** delivers _twelve_ pumps to the [harbor](https://example.com/h)", PRESENT),
    ("| Pump & seal | 1,250.50 |", PRESENT),
    ("| --- | --- |", PRESENT),
    ("", PRESENT),
    ("supplier deliv-", PRESENT),                                         # a word cut at the line end
    ("The completion date moves from 20 December to 28 February.", MISSING),
    ("Warranty", MISSING),
    ("The contract ends on 03/04/2031.", DOUBTFUL),                       # another form of the date
    ("Payment follows within 45 days.", DOUBTFUL),                        # another number
    ("The board is given twelve days.", DOUBTFUL),                        # known words, other order
    ("JOB AUTHORITY MEMO", DOUBTFUL),
])
def test_state_of_a_line(line, state):
    assert PAGE.state(line) == state


def _page(text):
    return {"semantic_chunks": [{"title": "Scope", "content": text}], "tables": [], "figures": []}


def _lines(*texts, kind="body"):
    return [{"text": t, "kind": kind} for t in texts]


def _missing(lines, data):
    found = check_page(lines, data)
    return [(line["text"], line["sure"]) for line in found.lines]


def test_check_page_gives_each_missing_line_once_and_in_order():
    lines = _lines("Scope", "Paint the fence blue.", "Clean the tank.", "Close every valve.", "Paint the fence blue.")
    assert _missing(lines, _page("Clean the tank.")) == [
        ("Paint the fence blue.", True), ("Close every valve.", True)]


def test_header_and_hidden_text_do_not_count_and_white_text_is_not_sure():
    lines = (_lines("Clean the tank.", "Scope") + _lines("Page 4 of 9", kind="margin")
             + _lines("old picture text", kind="hidden") + _lines("Approved copy only", kind="white"))
    assert _missing(lines, _page("Clean the tank.")) == [("Approved copy only", False)]


GOOD = [f"Step {n}: turn the wheel {n * 11} to the mark {n * 7} and close the valve." for n in range(1, 30)]


@pytest.mark.parametrize("lines", [
    ["(cid:12)(cid:7)(cid:44) (cid:9)(cid:31)", "(cid:88)(cid:2)(cid:3)"],                  # no letters
    ["\ufffd\ufffd\ufffd \ufffd\ufffd", "\ue012\ue044\ue031"],
    ["Wkh vxssolhu gholyhuv wzhoyh sxpsv wr wkh kduerxu. Sdbphqw iroorzv zlwklq wkluwb gdbv."],   # wrong character table
    ["Thesupplierdeliverstwelvepumpstotheharborandpaymentfollowswithinthirtydaysofdelivery"],  # no spaces
])
@pytest.mark.parametrize("answer", ["Clean the tank before the pressure test begins.", ""])
def test_broken_text_of_the_file_is_not_compared(lines, answer):
    assert not check_page(_lines(*lines), _page(answer) if answer else _page("") | {"semantic_chunks": []}).usable


@pytest.mark.parametrize("answer", [GOOD[0], "", "Another text that has nothing to do with this page at all."])
def test_good_text_and_a_poor_answer_is_incomplete(answer):
    data = {"semantic_chunks": [{"title": None, "content": answer}] if answer else [], "tables": [], "figures": []}
    found = check_page(_lines(*GOOD), data)
    assert found.usable and found.incomplete
    assert len(found.lines) >= 28


def test_a_good_answer_with_one_lost_line_is_not_incomplete():
    found = check_page(_lines(*GOOD, "The pump house is painted green."), _page("\n".join(GOOD)))
    assert found.usable and not found.incomplete
    assert [line["text"] for line in found.lines] == ["The pump house is painted green."]


def test_a_page_without_text_of_its_own_is_not_compared():
    assert not check_page([], _page("Clean the tank.")).usable


def test_margin_line_that_stands_on_one_page_only_is_doubtful():
    pages = {1: _lines("Clean the tank.") + _lines("Rev 4 approved for the harbor", "Plant A page 1", kind="margin"),
             2: _lines("Close it.") + _lines("Plant A page 2", kind="margin")}
    single_margin_lines(pages)
    assert [line["kind"] for line in pages[1]] == ["body", "once", "margin"]
    assert _missing(pages[1], _page("Clean the tank.")) == [("Rev 4 approved for the harbor", False)]


# ---- text files: a line of the source is not always a line of text

def _text_missing(block, answer):
    return [(line["text"], line["sure"]) for line in check_page(text_lines(block), _page(answer)).lines]


def test_a_link_address_on_a_line_of_its_own_is_not_missing():
    block = "Read the guide first.\n[Example forge](\nhttps://example.org/forge/pump)\nClose the valve."
    assert _text_missing(block, "Read the guide first. [Example forge](https://example.org/forge/pump) Close the valve.") == []


def test_a_written_line_break_can_be_a_real_one():
    block = "Read the text:\n'<!doctype html>\\n<html>\\n<title>Example pump</title>...'"
    assert _text_missing(block, "Read the text:\n'<!doctype html>\n<html>\n<title>Example pump</title>...'") == []


def test_html_code_over_two_lines_is_no_text():
    block = 'Close the valve.\n<a href="https://example.org/build"><img\n  alt="Build state"\n  src="https://example.org/a.svg"></a>'
    assert _text_missing(block, "Close the valve.") == []


def test_a_lost_line_of_a_text_file_is_given_as_it_stands_in_the_file():
    block = "Close the valve.\n\n## Spare parts\n\nSee the [parts list](https://example.org/parts) of the *red* pump."
    assert _text_missing(block, "Close the valve.") == [
        ("## Spare parts", True), ("See the [parts list](https://example.org/parts) of the *red* pump.", True)]


def test_the_marks_around_program_code_are_no_text():
    """An added "```shell" would open a code block at the end of the page."""
    block = "Install the pump tool:\n\n```shell\npip install example-pump\n```\n\n~~~ python\nrun()\n~~~"
    assert _text_missing(block, "Install the pump tool: pip install example-pump run()") == []


# ---- labels in pictures

def _placed(text, x0, y0, x1=None, kind="body"):
    return {"text": text, "kind": kind, "at": [x0, y0, x1 or x0 + 50, y0]}


def _with_figure(text, box):
    return _page(text) | {"figures": [{"caption": None, "description": None, "bbox": box}]}


@pytest.mark.parametrize("box", [[100, 400, 900, 800], [[100, 400], [900, 400], [900, 800], [100, 800]]])
def test_a_label_in_a_figure_is_no_lost_text(box):
    lines = [_placed("Clean the tank.", 100, 100), _placed("Pump P-4711", 300, 500), _placed("20 40 60 80", 120, 795),
             _placed("Weekly valve report", 100, 900)]
    found = check_page(lines, _with_figure("Clean the tank.", box))
    assert [(line["text"], line["sure"]) for line in found.lines] == [("Weekly valve report", True)]
    assert found.labels == ["Pump P-4711", "20 40 60 80"]


def test_a_drawing_is_not_incomplete():
    lines = [_placed(f"PMP-{n} 8\"-CW-{n * 3} VLV-{n + 1}", 200, 100 + n) for n in range(100, 140)]
    found = check_page(lines, _with_figure("A drawing of pumps.", [30, 80, 970, 920]))
    assert found.usable and not found.incomplete and found.lines == [] and len(found.labels) == 40


def test_a_page_of_sentences_that_the_model_calls_a_picture_is_incomplete():
    lines = [_placed(text, 100, 100 + 20 * n, 800) for n, text in enumerate(GOOD)]
    found = check_page(lines, _with_figure("A picture of a page.", [30, 80, 970, 920]))
    assert found.incomplete and len(found.lines) >= 28


def test_a_line_that_starts_in_the_figure_and_ends_outside_is_text():
    lines = [_placed("Clean the tank.", 100, 100), _placed("Weekly valve report", 300, 500, 980)]
    assert _missing(lines, _with_figure("Clean the tank.", [100, 400, 500, 800])) == [("Weekly valve report", True)]


@pytest.mark.parametrize("line", ["dk", "45", "Pdk", "i=1", "P-1"])
def test_a_few_letters_are_never_sure(line):
    """The answer can have "dk" as $d_k$."""
    assert [sure for _, sure in _missing(_lines("Clean the tank.", line), _page("Clean the tank."))] == [False]


@pytest.mark.parametrize("line", ["WBS A100", "9.3 Inputs", "39. Limits", "2031"])
def test_a_short_line_with_a_real_word_or_number_is_sure(line):
    assert _missing(_lines("Clean the tank.", line), _page("Clean the tank.")) == [(line, True)]


SHIFTED = "".join(chr(ord(c) - 29) if c.isalpha() else c for c in " ".join(GOOD[:3]))      # "7KH" for "The"


@pytest.mark.parametrize("text, sound", [
    (SHIFTED, False),
    ("Die Pumpen laufen seit zehn Wochen. Der Betriebsleiter schreibt die Anschlussdrücke in das Prüfprotokoll.", True),
    ("Pompy pracują od dziesięciu tygodni w elektrowni. Kierownik sprawdza ciśnienie i wpisuje wartości.", True),
    ("Насосы работают десять недель на станции. Начальник смены проверяет давление и пишет отчёт.", True),
    ("水泵在电站运行了十个星期。值班主管检查压力并填写报告。", True),
    (" ".join(f"PMP-{n} VLV-{n} TNK-{n}" for n in range(60)), True),
])
def test_text_that_can_be_read_is_sound_in_any_language(text, sound):
    assert is_sound(text) is sound
