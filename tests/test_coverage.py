"""Lines of the source that the model's page does not have. All text is made up."""

import pytest

from app.coverage import DOUBTFUL, MISSING, PRESENT, PageIndex, check_page, is_sound, own_text, single_margin_lines, text_lines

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
    lines = [_placed(f"PMP-{n} 8\"-CW-{n * 3} VLV-{n + 1}", 50 + n * 97 % 800, 100 + n) for n in range(100, 140)]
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


# ---- a lost sentence whose words all stand in other sentences of the page

ALIKE = ["The design lead confirms the access dates with the owner before the next gate.",
         "The cost engineer holds a readiness review with all trades at the end of each reporting period.",
         "The safety manager closes the inspection points and names one person for each step.",
         "The quality manager records each open point in the action register when the package is complete.",
         "The site superintendent updates the forecast before the monthly review as part of the weekly routine."]
LOST = "The quality manager holds a readiness review with all trades and names one person for each step."


def test_a_lost_sentence_made_of_known_words_is_sure():
    assert _missing(_lines(*ALIKE, LOST), _page(" ".join(ALIKE))) == [(LOST, True)]


def test_a_sentence_in_another_form_is_not_added():
    line = "The completion date of the new pump house changes from 02/05/2031 to 09/06/2031 as agreed."
    answer = "The completion date of the new pump house changes from 2 May 2031 to 9 June 2031 as agreed."
    assert all(not sure for _, sure in _missing(_lines("Clean the tank.", line), _page("Clean the tank. " + answer)))


CELLS = ["The supplier delivers twelve new pumps and sends a copy of each test report to the plant",
         "The owner checks every report within ten days and tells the supplier about each open point",
         "The payment follows in thirty days after the last report without any open point"]


@pytest.mark.parametrize("inline", [False, True])
def test_a_row_across_long_cells_is_not_added(inline):
    """The PDF gives "first line of cell 1, first line of cell 2, ..." as one line."""
    parts = [c.split() for c in CELLS]
    rows = [" ".join(" ".join(p[i:i + 5]) for p in parts) for i in (0, 5, 10)]
    table = "<table><tr>" + "".join(f"<td>{c}</td>" for c in CELLS) + "</tr></table>"
    data = _page("Terms of the order. " + (table if inline else ""))
    if not inline:
        data["tables"] = [{"caption": None, "html": table, "description": None}]
    assert all(not sure for _, sure in _missing(_lines("Terms of the order.", *rows), data))


def test_a_row_of_a_markdown_table_is_not_added():
    row = "| the pump house and the tank | checks every report within ten days | the payment follows after the report |"
    answer = "the pump house and the tank " + "x " * 60 + "checks every report within ten days " + "x " * 60 + "the payment follows after the report"
    assert all(not sure for _, sure in _missing(text_lines("Terms.\n" + row), _page("Terms. " + answer)))


# ---- formulas, running headers

@pytest.mark.parametrize("line, answer", [
    ("that has two layers, F = W2σ(W1x) in which σ denotes the gate", r"that has two layers, $\mathcal{F} = W_2\sigma(W_{1}\mathbf{x})$ in which $\sigma$ denotes the gate"),
    ("where wc : Ω → R is the weight map", r"where $w_c : \Omega \rightarrow \mathbb{R}$ is the weight map"),
    ("queries of dimension dk and values", "queries of dimension $d_k$ and values"),
    ("filters of 3×3 and 60 ± 4 steps", r"filters of $3\times3$ and $60 \pm 4$ steps"),
    ("the file pump_list and the path C:\\new\\tables", "the file pump_list and the path C:\\new\\tables"),
])
def test_a_formula_in_latex_is_the_same_text(line, answer):
    assert _missing(_lines("Clean the tank.", line), _page("Clean the tank. " + answer)) == []


@pytest.mark.parametrize("line", ["z0 = [xclass; x", "1×1, 1024", "vt−1 ≈ (1 − β2)·gradient"])
def test_a_line_with_a_formula_is_never_sure(line):
    assert all(not sure for _, sure in _missing(_lines("Clean the tank.", line), _page("Clean the tank.")))


def test_a_header_below_the_margin_that_repeats_is_a_header():
    pages = {n: [_placed("Example conference report 2031", 200, 58), _placed(f"Text of page {n}.", 100, 200 + n),
                 _placed(str(n), 500, 921)] for n in range(1, 5)}
    single_margin_lines(pages)
    assert [[line["kind"] for line in lines] for lines in pages.values()] == [["margin", "body", "margin"]] * 4


def test_a_line_that_repeats_in_the_middle_or_on_two_pages_is_text():
    pages = {n: [_placed("Purchases placed this month", 100, 400)] + ([_placed("Annex of the order", 100, 70)] if n < 3 else [])
             for n in range(1, 5)}
    single_margin_lines(pages)
    assert {line["kind"] for lines in pages.values() for line in lines} == {"body"}


def test_an_escaped_mark_in_markdown_is_no_letter():
    block = "Terms.\n### pump.\\_\\_(str, arg)\nSet `MAX\\_FLOW` first."
    assert _text_missing(block, "Terms. pump.__(str, arg) Set MAX_FLOW first.") == []


@pytest.mark.parametrize("line", ["λcoordXS2", "+ λnoobjXS2", "noobj"])
def test_a_piece_of_a_formula_is_never_sure(line):
    assert all(not sure for _, sure in _missing(_lines("Clean the tank.", line), _page("Clean the tank.")))


@pytest.mark.parametrize("line", ["Duties", "APPROVED", "PMP-4711"])
def test_a_heading_of_one_word_is_sure(line):
    assert _missing(_lines("Clean the tank.", line), _page("Clean the tank.")) == [(line, True)]


def test_a_word_header_on_both_pages_of_a_short_document_is_a_header():
    pages = {n: [_placed("Example plant - weekly report", 120, 54), _placed(f"Text of page {n}.", 120, 300)] for n in (1, 2)}
    single_margin_lines(pages)
    assert [[line["kind"] for line in lines] for lines in pages.values()] == [["margin", "body"]] * 2


def test_gaps_inside_words_do_not_matter():
    """The PDF of a slide can have them."""
    lines = _lines("Clean the tank.", "$6. 80 mi l l i on", "i n Mar ch 2031", "Saf et y f i r st")
    assert _missing(lines, _page("Clean the tank. Cost: $6.80 million, state in March 2031. Safety first")) == []


# ---- a page that is only a picture, such as a drawing

_DRAWING = {"semantic_chunks": [], "tables": [], "figures": [{"bbox": [[50, 50], [950, 50], [950, 950], [50, 950]], "caption": None,
                                                               "description": "An example plant with pumps, rev 4 of the plan."}]}


@pytest.mark.parametrize("kind", ["body", "once", "margin"])
@pytest.mark.parametrize("y", [500, 945, 970])
def test_a_page_with_only_a_picture_gets_all_text_of_the_file(kind, y):
    lines = [{**_placed("X-105 990011 Example Plant Rev 4", 700, y), "kind": kind}, _placed("P-3", 300, 300)]
    check = check_page(lines, _DRAWING)
    assert [(x["text"], x["sure"]) for x in check.lines] == [("X-105 990011 Example Plant Rev 4", True), ("P-3", True)]
    assert check.labels == [] and not check.incomplete


def test_on_a_page_with_only_a_picture_white_text_and_page_numbers_are_not_added():
    lines = [{**_placed("Not for the reader", 300, 300), "kind": "white"}, {**_placed("Page 3 of 9", 500, 960), "kind": "margin"},
             {**_placed("7", 500, 960), "kind": "margin"}, {**_placed("secret", 1, 1), "kind": "hidden"}]
    assert not [x for x in check_page(lines, _DRAWING).lines if x["sure"]]


def test_the_caption_of_the_picture_is_not_added_again():
    data = {**_DRAWING, "figures": [{**_DRAWING["figures"][0], "caption": "X-105 Example Plant Rev 4"}]}
    assert check_page([_placed("X-105 Example Plant Rev 4", 700, 800)], data).lines == []


def test_a_page_with_text_keeps_its_labels_as_labels():
    data = {**_DRAWING, "semantic_chunks": [{"title": "Notes", "content": "Clean the tank."}]}
    check = check_page([_placed("Clean the tank.", 100, 20), _placed("X-105 Rev 4", 700, 800)], data)
    assert check.labels == ["X-105 Rev 4"] and check.lines == []


def test_a_page_of_text_that_the_model_calls_a_picture_is_still_incomplete():
    """Then the model is asked once again, before the file's own text is added."""
    lines = [_placed("The operator must clean the filter of the pump every week.", 100, 300),
             _placed("The report must be sent to the owner of the plant on Friday.", 100, 330)]
    check = check_page(lines, _DRAWING)
    assert check.incomplete and all(x["sure"] for x in check.lines) and len(check.lines) == 2


def test_the_own_text_of_a_page_has_a_single_edge_line_and_no_running_header():
    lines = [{**_placed("Example plant - weekly report", 100, 40), "kind": "margin"}, _placed("The operator must clean the filter every week.", 100, 300),
             _placed("The report must be sent on Friday.", 100, 330), {**_placed("Approved on 9 June 2031", 100, 960), "kind": "once"}]
    assert own_text(lines).split("\n") == [lines[1]["text"], lines[2]["text"], lines[3]["text"]]


def test_the_own_text_of_a_drawing_has_its_title_line():
    lines = [_placed("P-3", 300, 300), {**_placed("X-105 Example Plant Rev 4", 700, 950), "kind": "margin"}, {**_placed("Page 3 of 9", 500, 970), "kind": "margin"},
             {**_placed("Not for the reader", 300, 300), "kind": "white"}]
    assert own_text(lines) == "P-3\nX-105 Example Plant Rev 4"


@pytest.mark.parametrize("data", [
    {"semantic_chunks": [], "figures": [], "tables": [{"caption": None, "html": "<table><tr><td>47</td></tr></table>", "description": "End of the table with sixty rows."}]},
    {"semantic_chunks": [{"title": "Notes", "content": "Clean the tank 47."}], "tables": [],
     "figures": [{"bbox": None, "caption": "Tank", "description": "End of the table with sixty rows."}]},
])
def test_text_in_a_description_only_is_missing(data):
    """The Markdown does not show the description of a table or a figure."""
    assert _missing(_lines("End of the table with sixty rows.", "47"), data) == [("End of the table with sixty rows.", True)]


_CLAUSES = ["7.1 The safety manager keeps the signed originals in the project folder before the next gate of the plan.",
            "7.2 The design lead compares the plan with the installed quantities at the end of each reporting period.",
            "2.7 The cost engineer reports each deviation of more than 12 days within the limits of this plan to the owner.",
            "1.12 The quality manager closes 7 points with the owner and sends a copy of 2 lists to the project controls."]


@pytest.mark.parametrize("line, lost", [(0, "7.1 "), (1, "7.2 "), (2, "2.7 "), (3, "1.12 "), (2, " 12"), (3, " 7"), (3, " 2")])
def test_a_lost_number_is_named_although_its_digits_are_on_the_page(line, lost):
    """The words of the line are all there, and "7" and "2" stand in other lines."""
    answer = list(_CLAUSES)
    answer[line] = answer[line].replace(lost, "", 1)
    data = {"semantic_chunks": [{"title": "", "content": "\n\n".join(answer)}]}
    check = check_page([{"text": t, "kind": "body"} for t in _CLAUSES], data)
    assert [(f["text"], f["sure"]) for f in check.lines] == [(_CLAUSES[line], False)]


@pytest.mark.parametrize("answer", [
    "## 7.2 The design lead\n\ncompares the plan with the installed quantities at the end of each reporting period.",
    "**7.2** The design lead compares the plan with the *installed* quantities at the end of each reporting period.",
    "7.2\n\nThe design lead compares the plan with installed quantities at the end of each reporting period.",
])
def test_a_number_that_stands_there_in_another_form_is_not_named(answer):
    check = check_page([{"text": _CLAUSES[1], "kind": "body"}], {"semantic_chunks": [{"title": "", "content": answer}]})
    assert check.lines == []


# ---- the unit of a number

LONG = ("Upset pressure: P = 192.5 psi (design data table); Rn = 1.5 in (inside radius); S = 20000 psi (allowable stress at the design "
        "temperature); c = 0.125 mm (corrosion allowance)")


@pytest.mark.parametrize("line,answer", [
    ("tn_req = 0.1405 mm", r"$$tn_{req} = 0.1405 \text{ in}$$"),
    ("tn_req = 0.1405mm", "tn_req = 0.1405 in"),
    (LONG, LONG.replace("0.125 mm", "0.125 in")),
    (LONG, LONG.replace("192.5 psi", "192.5 psig")),
])
def test_a_number_with_another_unit_is_named_and_not_added(line, answer):
    check = check_page([{"text": line, "kind": "body"}], {"semantic_chunks": [{"title": None, "content": f"The wall is 5 mm.\n{answer}"}]})
    assert [(found["text"], found["sure"]) for found in check.lines] == [(line, False)]


@pytest.mark.parametrize("line,answer", [
    ("tn_req = 0.1405 mm", r"$$tn_{req} = 0.1405\,\mathrm{mm}$$"),
    (LONG, LONG.replace("0.125 mm", "0.125mm")), (LONG.replace("0.125 mm", "0.125mm"), LONG),
    ("The area is 6.5857 in^2 here", r"The area is $6.5857 \text{ in}^2$ here"),
    ("The pump gives 1200 mm in 5 s.", "The pump gives 1200 mm in 5 s."),
])
def test_the_same_unit_in_another_form_is_not_named(line, answer):
    check = check_page([{"text": line, "kind": "body"}], {"semantic_chunks": [{"title": None, "content": answer}]})
    assert check.lines == [] and check.lost == 0


def test_labels_at_the_edge_of_a_drawing_are_named():
    """Tags of the same kind at the same height on two pages look like a running header."""
    pages = {n: [_placed(f"P-{n}{row}{column}", 100 + column * 200 + row * 30, y) for row, y in enumerate((90, 110, 500, 890, 930)) for column in range(4)]
             for n in (1, 2)}
    pages[1].append(_placed("Site North, all pumps", 100, 40))      # above the frame
    pages[2].append(_placed("Site North, all pumps", 100, 40))
    single_margin_lines(pages)
    assert {line["kind"] for line in pages[1]} == {"body", "margin"}
    data = {"semantic_chunks": [{"title": None, "content": "The drawing shows the pumps."}],
            "figures": [{"bbox": [80, 80, 943, 943], "caption": "P-100 and others"}]}
    check = check_page(pages[1], data)
    assert check.labels == [line["text"] for line in pages[1][1:-1]] and check.lines == []


def test_a_page_number_in_the_frame_of_a_page_that_is_only_a_drawing_is_named():
    lines = [_placed("PMP-101", 300, 300), {**_placed("Sheet 2 of 5", 800, 930), "kind": "margin"}]
    check = check_page(lines, {"semantic_chunks": [], "figures": [{"bbox": [10, 10, 990, 990], "caption": None}]})
    assert check.lines == [{"text": "PMP-101", "sure": True}] and check.labels == ["Sheet 2 of 5"]


def _kinds(rows, y=89, kind="body"):
    """The kind of the first line on each page; a page has a title in its place too."""
    pages = {n: [{**_placed(text, 100, y), "kind": kind}, _placed(f"Text of page {n} in the middle", 100, 500)]
             for n, text in rows.items()}
    single_margin_lines(pages)
    return [lines[0]["kind"] for lines in pages.values()]


def test_results_at_the_top_of_many_pages_are_no_running_header():
    """In a report of 107 pages, "UC = 0.4988 -" was lost and not named: other pages
    begin with such a result too, and only the digits are different."""
    results = {n: f"UC = 0.{value} -" for n, value in ((12, 4988), (31, 5120), (56, 3907), (72, 4988), (90, 6120))}
    assert _kinds(results) == ["body"] * 5
    assert _kinds(results, y=40, kind="margin") == ["margin", "once", "once", "margin", "once"]


@pytest.mark.parametrize("header", ["Pump report 2031, Rev 3", "Sheet P-{n}", "Report 4711 / {n}", "Part 2 - {n} of 40",
                                    "Page {n} of 12", "Pump report 24.12.2031 Page {n} of 12", "Rev B, 2031-05-14",
                                    "{n} Pump report 2031-05-14"])
def test_a_header_whose_number_grows_with_the_pages_is_a_running_header(header):
    assert _kinds({n: header.format(n=n + 6) for n in range(1, 6)}) == ["margin"] * 5
    assert _kinds({n: header.format(n=n + 6) for n in range(1, 6)}, y=40, kind="margin") == ["margin"] * 5


def test_the_same_result_on_pages_far_apart_is_no_running_header():
    rows = {n: "UC = 0.30 -" if n in (12, 31, 56, 72) else f"{n * 7 % 5}. Beam B{n * 3}" for n in range(1, 81)}
    assert set(_kinds(rows)) == {"body"}


def test_headers_of_left_and_right_pages_are_running_headers():
    assert set(_kinds({n: "Pump report" if n % 2 else "Site North" for n in range(1, 9)})) == {"margin"}


def test_a_lost_line_with_the_text_of_a_label_is_named_as_a_line():
    lines = [_placed("PUMP-7731", 300, 300), _placed("The pump stands in the north hall.", 300, 700),
             _placed("PUMP-7731", 300, 750)]
    data = {"semantic_chunks": [{"title": None, "content": "The pump stands in the north hall."}],
            "figures": [{"bbox": [200, 200, 500, 400], "caption": None}]}
    for order in (lines, lines[::-1]):
        check = check_page(order, data)
        assert check.labels == ["PUMP-7731"] and [x["text"] for x in check.lines] == ["PUMP-7731"]


@pytest.mark.parametrize("line, answer", [
    ("dPz := rho · g · dz", r"$$dP_z := \rho \cdot g \cdot dz$$"),
    ("V := Q / (pi · D ^ 2 / 4)", r"$$V := \frac{Q}{\pi \cdot D^2 / 4}$$"),
    ("Re := rho · V · D / mu", r"$$\text{Re} := \rho \cdot V \cdot D / \mu$$"),
    ("phiMn = 177.4 kip*ft", r"$$\phi_{\text{Mn}} = 177.4 \text{ kip*ft}$$"),
    ("f := 0.25 / log10(eps / (3.7 · D) + 5.74 / Re ^ 0.9) ^ 2",
     r"$$f := 0.25 / \log_{10}(\varepsilon / (3.7 \cdot D) + 5.74 / \text{Re}^{0.9})^2$$"),
    ("Dichte ρ = 998 kg/m³", "Dichte rho = 998 kg/m^3"), ("Weite 40 μm am Filter", r"Weite $40\,\mu m$ am Filter"),
    ("Weite 40 μm am Filter", r"Weite $40\,\mu\text{m}$ am Filter"), ("rho V", r"$\rho\text{V}$")])
def test_a_formula_with_greek_letters_by_name_is_present(line, answer):
    assert PageIndex(answer).state(line) == PRESENT


@pytest.mark.parametrize("line, answer", [
    ("L01-HZ Elevation loss", "L01-H2 Elevation loss"), ("phiMn = 177.4 kip*ft", r"$$\phi_{\text{Mn}} = 171.4 \text{ kip*ft}$$"),
    ("dPz := rho · g · dz", r"$$dP_z := \mu \cdot g \cdot dz$$"), ("Gap 40 mm at the filter", r"Gap $40\,\mu m$ at the filter")])
def test_another_letter_or_number_in_a_formula_is_not_present(line, answer):
    index = PageIndex(answer)
    assert index.state(line) != PRESENT or not index.has_units(line)


CALCULATION = ["Mean velocity in segment L02 from the line list flow.", "V := Q / (pi · D ^ 2 / 4)",
               "Q = 0.16617 m^3/s (line list, Section 5); D = 0.3033 m (pipe schedule, DN300)", "V = 2.3 m/s",
               "Reynolds number of the flow in this segment.", "Re := rho · V · D / mu", "Re = 781459 dimensionless"]
REYNOLDS = r"Reynolds number of the flow in this segment. $Re := \rho \cdot V \cdot D / \mu$ and $Re = 781459$ dimensionless"


def _sure(lines, answer):
    page = {"semantic_chunks": [{"title": None, "content": answer}], "tables": [], "figures": []}
    return {f["text"]: f["sure"] for f in check_page([{"text": t, "kind": "body"} for t in lines], page).lines}


def test_a_lost_result_and_the_formula_beside_it_are_added():
    assert _sure(CALCULATION, f"Pipe schedule: D = 0.3033 m, DN300. V = 2.3 m/s. {REYNOLDS}") == dict.fromkeys(CALCULATION[:3], True)


def test_a_formula_that_is_only_written_in_another_way_is_not_added():
    answer = (rf"Mean velocity in segment L02 from the line list flow. $\bar v = 4Q\,\pi^{{-1}} D^{{-2}}$, with $Q = 0.16617$ m^3/s "
              rf"(line list, Section 5); $D = 0.3033$ m (pipe schedule, DN300). V = 2.3 m/s. {REYNOLDS}")
    assert not any(_sure(CALCULATION, answer).values())


@pytest.mark.parametrize("line, answer", [
    ("A = 4,000 mm2 net", "The area is $A = 4{,}000$ mm² net of holes."), ("x = 12 345 N", "$x = 12\\,345$ N"),
    ("k = 0.5 and n = 12", "k is one half, n is a dozen")])
def test_a_number_in_another_style_or_a_short_one_does_not_make_a_formula_sure(line, answer):
    assert not any(_sure([line], answer + " This page has more words of the file.").values())


FILL = ["The operator reads the log of the pump station.", "The valve on the second line stays closed."]


def _found(own, page, kind="body"):
    lines = [{"text": text, "kind": kind} for text in [*FILL, *own]]
    chunk = {"title": None, "content": "\n".join([*FILL, page])}
    return check_page(lines, {"semantic_chunks": [chunk], "tables": [], "figures": []}).lines


@pytest.mark.parametrize("own, page, file, answer", [
    ("beta,100,50.0,high", "beta,100,50,0,high", "50.0", "50,0"),
    ("The flow is 1.5 gpm in the test.", "The flow is 15 gpm in the test.", "1.5", "15"),
    ("The flow is 15 gpm in the test.", "The flow is 1.5 gpm in the test.", "15", "1.5"),
    ("The flow is 1.5 gpm in the test.", "The flow is 1,5 gpm in the test.", "1.5", "1,5"),
    ("The flow is 1.5 gpm in the test.", "The flow is 1 5 gpm in the test.", "1.5", "1 5"),
    ("Total 12.50 kg for the frame", "Total 125.0 kg for the frame", "12.50", "125.0"),
    ("Total 1,250 kg for the frame", "Total 1.250 kg for the frame", "1,250", "1.250"),
    ("Pressure drop -0.35 psi at the inlet", "Pressure drop 0.35 psi at the inlet", "-0.35", "0.35"),
    ("Pressure drop \u20130.35 psi at the inlet", "Pressure drop 0.35 psi at the inlet", "\u20130.35", "0.35"),
    ("Der Druck ist 1.250,50 kPa am Einlass", "Der Druck ist 1.25050 kPa am Einlass", "1.250,50", "1.25050"),
    ("The rod is 0.1405 mm wide in the test", "The rod is 0.1405 in wide in the test", "0.1405 mm", "0.1405 in"),
])
def test_a_changed_number_is_named_with_both_readings_and_not_added(own, page, file, answer):
    assert _found([own], page) == [{"text": own, "sure": False, "numbers": [{"file": file, "answer": answer}]}]


@pytest.mark.parametrize("own, page", [
    ("Total 1,250 kg for the frame", "Total 1250 kg for the frame"),
    ("Total 1250 kg for the frame", "Total 1,250 kg for the frame"),
    ("Total 1,250,000.5 kg for the frame", r"Total $1{,}250{,}000.5$ kg for the frame"),
    ("Total 1 250 kg for the frame", "Total 1,250 kg for the frame"),
    ("Total 1\u202f250 kg for the 30 40 frame", "Total 1250 kg for the 30 40 frame"),      # a narrow space
    ("Total 1'250 kg for the frame", "Total 1250 kg for the frame"),
    ("Der Druck ist 1.250,50 kPa am Einlass", "Der Druck ist 1.250,50 kPa am Einlass"),
    ("The factors .75 and 3 are for the frame of the pump", "The factors 0.75 and 3 are for the frame of the pump"),
    ("The flow is 1.5 gpm in the test.", r"The flow is $1.5\,\text{gpm}$ in the test."),
    ("The flow is 1 . 5 gpm in the test.", "The flow is 1.5 gpm in the test."),              # the point is a glyph by itself
    ("The flow is 1.5 gpm in the test.", "The flow is $1 . 5$ gpm in the test."),
    ("Pressure drop -0.35 psi at the inlet", "Pressure drop \u22120.35 psi at the inlet"),
    ("Pressure drop \u22120.35 psi at the inlet", "Pressure drop $-0.35$ psi at the inlet"),
    ("Pressure drop \u20130.35 psi at the inlet", "Pressure drop - 0.35 psi at the inlet"),
    ("Range 10-20 psi and 3.4-1 at the inlet", "Range 10 \u2013 20 psi and 3.4 - 1 at the inlet"),
    ("Range 10 -20 psi at the inlet", "Range 10-20 psi at the inlet"),
    ("Pump P-101 on 2026-12-24, see 3.1.2.", "Pump P-101 on 2026-12-24, see 3.1.2"),
    ("Area 40 m2 and 1.5mm plate", "Area 40 $m^2$ and 1.5 mm plate"),
    ("Rows 1,2,3 are open today", "Rows 1, 2, 3 are open today"),
    ("alpha,100,50.0,low and the rest", "<table><tr><td>alpha</td><td>100</td><td>50.0</td><td>low and the rest</td></tr></table>"),
    ("The load is 1.5 of the frame, 5%", r"The load is 1.5 of the frame, 5\%"),
    ("The limit is 12.51 for the frame", "The limit is 12.5<sup>1</sup> for the frame"),    # a footnote
    ("The limit is 12.51 for the frame", "The limit is $12.5^{1}$ for the frame"),
])
def test_the_same_number_in_another_form_is_not_named(own, page):
    assert _found([own], page) == []


def test_the_right_number_in_another_row_hides_nothing():
    rows = ["P-101 Gate valve 0.5 open", "P-102 Ball valve 0.5 open", "P-103 Check valve 5 open"]
    page = "\n".join(rows).replace("Ball valve 0.5", "Ball valve 05")
    assert _found(rows, page) == [{"text": rows[1], "sure": False, "numbers": [{"file": "0.5", "answer": "05"}]}]


def test_a_file_text_without_any_point_names_no_mass_of_numbers():
    """The font has no character for the point: the text of the file is wrong, not the answer."""
    own = [f"The flow of pump {name} is {n}5 gpm in the test." for n, name in enumerate("abcdef", 1)]
    page = "\n".join(text.replace("5 gpm", ".5 gpm") for text in own)
    assert _found(own, page) == []


def test_the_hidden_text_of_an_old_scan_program_is_not_compared():
    own = ["The flow is 15 gpm in the test.", "Pressure drop 035 psi at the inlet"]
    assert _found(own, "The flow is 1.5 gpm in the test.\nPressure drop 0.35 psi at the inlet", kind="hidden") == []


def _in_a_figure(rows, others=(), answer=""):
    """Lines in the box of a figure: (text, left, right, height)."""
    lines = [{"text": text, "kind": "body"} for text in FILL]
    lines += [{"text": text, "kind": "body", "at": [x0, y, x1, y]} for text, x0, x1, y in [*rows, *others]]
    figure = {"bbox": [[80, 190], [925, 190], [925, 600], [80, 600]], "caption": "Fitting K-values"}
    chunk = {"title": None, "content": "\n".join([*FILL, answer])}
    check = check_page(lines, {"semantic_chunks": [chunk], "tables": [], "figures": [figure]})
    return [line["text"] for line in check.lines if line["sure"]], check.labels


CAPTION = ("Fitting K-values", 110, 368, 199)
ROWS = [("Fitting K each", 108, 549, 217), ("Gate valve, fully open 0.20", 109, 532, 257), ("Check valve, swing 2.00", 109, 532, 277),
        ("Tee, flow through run 0.40", 108, 532, 298), ("Exit to tank 1.00", 108, 532, 338)]


def test_a_table_that_the_model_calls_a_figure_is_added():
    """Also when its words stand in another table of the page: all rows, in their order."""
    texts = [row[0] for row in ROWS]
    assert _in_a_figure(ROWS) == (texts, [])
    assert _in_a_figure(ROWS, others=[CAPTION, ("7. Segment L01", 110, 264, 608)], answer="7. Segment L01") == (texts, [])
    assert _in_a_figure(ROWS, answer="Gate valve, fully open 2 0.20 0.4\nCheck valve, swing 0 2.00 0.0\nExit to tank 1.00") == (texts, [])


def test_a_table_with_each_cell_as_a_line_keeps_its_rows():
    cells = [("Fitting", 108, 200, 217), ("Gate valve", 109, 220, 257), ("Check valve", 109, 220, 277), ("Exit", 108, 150, 338)]
    values = [("K each", 480, 549, 217), ("0.20", 500, 532, 258), ("2.00", 500, 532, 277), ("1.00", 500, 532, 337)]
    assert _in_a_figure(cells, others=values) == (["Fitting K each", "Gate valve 0.20", "Check valve 2.00", "Exit 1.00"], [])


@pytest.mark.parametrize("answer", [
    "\n".join(row[0] for row in ROWS),
    "<table><tr><th>Fitting</th><th>K each</th></tr>" + "".join(
        f"<tr><td>{row[0].rsplit(' ', 1)[0]}</td><td>{row[0].rsplit(' ', 1)[1]}</td></tr>" for row in ROWS[1:]) + "</table>"])
def test_a_table_that_stands_in_the_answer_too_is_not_added(answer):
    assert _in_a_figure(ROWS, answer=answer) == ([], [])


@pytest.mark.parametrize("rows", [
    [("0", 90, 92, 550), ("10", 88, 92, 450), ("20", 88, 92, 350), ("30", 88, 92, 250), ("0 5 10 15 20", 100, 900, 590), ("Flow in gpm", 400, 500, 598)],
    [("Pump P-101", 300, 380, 250), ("Tank T-7", 600, 660, 300), ("Valve V-12", 420, 480, 420), ("To drain", 150, 200, 500)],
    [("Pump A", 700, 760, 210), ("Pump B", 700, 760, 230)],
])
def test_the_labels_of_a_chart_or_a_drawing_stay_labels(rows):
    assert _in_a_figure(rows) == ([], [row[0] for row in rows])


def _check(own, page):
    lines = [{"text": text, "kind": "body"} for text in [*FILL, *own]]
    chunk = {"title": None, "content": "\n".join([*FILL, *page])}
    return check_page(lines, {"semantic_chunks": [chunk], "tables": [], "figures": []})


@pytest.mark.parametrize("n", [2, 3, 6])
def test_three_changed_signs_or_units_are_named_like_two(n):
    """A file with whole numbers only. The more the model changes, the more must be named."""
    signs = [f"Load case {name} -{5 + 2 * i} kN" for i, name in enumerate("ABCDEF"[:n])]
    units = [f"Gap {name} {5 + i} mm" for i, name in enumerate("ABCDEF"[:n])]
    for own, page in ((signs, [line.replace("-", "") for line in signs]), (units, [line.replace("mm", "in") for line in units])):
        check = _check(own, page)
        assert [line["text"] for line in check.lines] == own and check.numbers_compared
    assert all(line["numbers"] for line in check.lines)


def test_a_font_without_a_point_hides_no_other_change():
    """The points are missing in the file: these hints go away, and only these."""
    points = [f"The flow of pump {name} is {n}5 gpm in the test." for n, name in enumerate("abcd", 1)]
    others = ["Load case A -5 kN", "Load case B -7 kN", "Load case C -9 kN", "Gap A 5 mm", "Gap B 6 mm"]
    both = "The flow of pump e is -65 gpm and 75 psi in the test."
    page = [line.replace("5 gpm", ".5 gpm") for line in points] + [
        line.replace("-", "").replace("mm", "in") for line in others] + [both.replace("-65", "65").replace("75", "7.5")]
    check = _check([*points, *others, both], page)
    assert [line["text"] for line in check.lines] == [*others, both] and not check.numbers_compared
    assert check.lines[-1]["numbers"] == [{"file": "-65", "answer": "65"}]


@pytest.mark.parametrize("n", [10, 49, 60, 200])
def test_a_short_number_that_stands_after_many_others_is_found(n):
    own = ["15"] * n + ["1.5"]
    assert _check(own, own).lines == []


def test_a_scrambled_row_of_a_table_in_a_picture_is_named_and_not_added():
    lines = [{"text": text, "kind": "body"} for text in FILL]
    lines += [{"text": text, "kind": "body", "at": [x0, y, x1, y], "scrambled": "20062.12" in text}
              for text, x0, x1, y in [*ROWS, ("Load 20062.12", 109, 532, 360)]]
    figure = {"bbox": [80, 190, 925, 600], "caption": None}
    check = check_page(lines, {"semantic_chunks": [{"title": None, "content": "\n".join(FILL)}], "tables": [], "figures": [figure]})
    assert [(line["text"], line["sure"]) for line in check.lines] == [*((row[0], True) for row in ROWS), ("Load 20062.12", False)]


@pytest.mark.parametrize("texts", [
    ["3/4 in bolt, UC = 0.4988", "3/4 in bolt, UC = 0.5120", "3/4 in bolt, UC = 0.9731"], ["450", "512", "388"],
    ["1/2", "3/4", "5/8"], ["1998.", "2001.", "2000."]])
def test_values_at_the_same_height_are_no_header(texts):
    pages = {n: [_placed(text, 100, 100), _placed(f"Text of page {n}.", 100, 300)] for n, text in enumerate(texts, 4)}
    single_margin_lines(pages)
    assert {line["kind"] for lines in pages.values() for line in lines} == {"body"}


@pytest.mark.parametrize("texts", [
    ["Page 1 of 2", "Page 2 of 2", "Page 1 of 3", "Page 2 of 3"], ["4", "5", "6", "7"], ["3/10", "4/10", "5/10", "6/10"],
    ["Manual 12 - page 1", "Manual 12 - page 2", "Manual 12 - page 1", "Manual 12 - page 2"]])
def test_page_numbers_at_the_same_height_are_a_header(texts):
    pages = {n: [_placed(text, 100, 100), _placed(f"Text of page {n}.", 100, 300)] for n, text in enumerate(texts, 4)}
    single_margin_lines(pages)
    assert [lines[0]["kind"] for lines in pages.values()] == ["margin"] * 4


LONG = "The operator of the plant shall {}open the main valve of the cooling water line before the pump of the second unit has come to a full stop."


@pytest.mark.parametrize("answer, missing", [("", [(LONG.format("not "), False)]), ("not ", []), ("**not** ", []), ("NOT ", [])])
def test_a_lost_not_in_a_long_line_is_named(answer, missing):
    assert _missing(_lines("Clean the tank.", LONG.format("not ")), _page("Clean the tank. " + LONG.format(answer))) == missing


def test_cannot_in_two_words_is_the_same():
    line = LONG.replace("shall {}", "cannot ")
    assert _missing(_lines("Clean the tank.", line), _page("Clean the tank. " + line.replace("cannot", "can not"))) == []


def test_a_line_that_is_only_the_end_of_longer_words_is_named():
    text = "Clean the tank. Inoperable valves are closed."
    assert _missing(_lines("Clean the tank.", "Inoperable valves are closed.", "Operable valves"), _page(text)) == [("Operable valves", False)]
    assert _missing(_lines("Clean the tank.", "Operable valves"), _page("Clean the tank. The operable valves")) == []


@pytest.mark.parametrize("first, second", [("Inspect the instru-", "mentation"), ("Read the docu-", "mentation set.")])
def test_the_second_half_of_a_cut_word_is_not_lost(first, second):
    whole = first[:-1] + second
    assert _missing(_lines("Clean the tank.", first, second), _page("Clean the tank. " + whole)) == []
