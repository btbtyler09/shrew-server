"""Sentences in capitals and in other scripts, in the box of a figure that the model put over them. All text is made up."""
import pytest

from app.coverage import check_page, own_text

ANSWER = "The separate report remains in the answer."


def _lines(rows, x=150, step=18):
    return [{"text": text, "kind": "body", "at": [x, 200 + step * n, 850, 200 + step * n]} for n, text in enumerate(rows)]


def _check(lines, answer=ANSWER, picture=False):
    data = {"semantic_chunks": [{"title": None, "content": answer}], "tables": [], "figures": [{"bbox": [100, 100, 900, 900], "caption": None}]}
    return check_page([{"text": ANSWER, "kind": "body", "at": [150, 50, 850, 50]}, *lines], data, picture=picture)


PROSE = {
    "warning": ["WARNING: CLOSE THE MAIN VALVE BEFORE THE PUMP IS STARTED.", "THE PRESSURE MUST STAY BELOW THE LIMIT MARKED ON THE GAUGE."],
    "short last line": ["THE RECIPIENT SHALL KEEP THE ORIGINAL CERTIFICATE WITH", "THE ORDER."],
    "one line": ["DO NOT OPEN THE COVER WHILE THE PUMP IS RUNNING!"],
    "Greek": ["Η ΑΝΤΛΙΑ ΠΡΕΠΕΙ ΝΑ ΣΤΑΜΑΤΗΣΕΙ ΠΡΙΝ ΑΠΟ ΤΗΝ ΕΡΓΑΣΙΑ.", "ΤΟ ΝΕΡΟ ΠΡΕΠΕΙ ΝΑ ΡΕΥΣΕΙ ΜΕΣΑ ΑΠΟ ΤΟ ΣΩΛΗΝΑ."],
    "Cyrillic": ["Закройте главный клапан перед запуском насоса и", "проверьте давление."],
    "Arabic": ["أغلق الصمام الرئيسي قبل تشغيل المضخة في المحطة.", "يجب أن يبقى الضغط أقل من الحد المحدد."],
    "Chinese": ["警告：在启动泵之前关闭主阀门。", "压力不应超过仪表上标出的限值。"],
    "Japanese": ["ポンプを始動する前に主弁を閉じてください。", "圧力は制限を超えないでください。"]}


@pytest.mark.parametrize("rows", PROSE.values(), ids=PROSE)
def test_a_paragraph_below_a_wrong_figure_box_is_missing(rows):
    found = _check(_lines(rows))
    assert [(line["text"], line["sure"]) for line in found.lines] == [(row, True) for row in rows] and found.labels == []


def test_two_paragraphs_side_by_side():
    left, right = _lines(PROSE["warning"], 110), _lines(PROSE["short last line"], 500)
    for a, b in zip(left, right):
        a["at"][2] = 480
        b["at"][1] = b["at"][3] = a["at"][1] + 2
    assert len(_check([line for pair in zip(left, right) for line in pair]).lines) == 4


LABELS = [["PUMP P-101"], ["SECTION A-A"], ["NOTE 3"], ["120.5 MM"], ["DRAWING NO. 47"], ["PROJECT ALPHA REV. 4", "SHEET 2 OF 9"],
          ["MAIN COOLING WATER SUPPLY LINE TO THE PUMP HOUSE"],             # a long label has no full stop
          ["PUMP HOUSE, VALVE PIT, TANK FARM, ETC.", "PUMP P-101"], ["PUMP HOUSE.", "VALVE PIT."], ["ПЛАН НАСОСНОЙ", "РАЗРЕЗ А-А"], ["泵房", "主阀门"], ["警告：关闭阀门。"]]


@pytest.mark.parametrize("rows", LABELS, ids=lambda rows: rows[0])
def test_the_labels_of_a_drawing_stay_labels(rows):
    found = _check(_lines(rows))
    assert found.lines == [] and found.labels == rows


def test_labels_with_much_space_between_them_are_no_paragraph():
    rows = ["MAIN COOLING WATER PUMP HOUSE", "SPARE COOLING WATER PUMP HOUSE."]
    assert _check(_lines(rows, step=90)).labels == rows


def test_the_text_on_a_scan_with_many_sentences_in_capitals_is_no_stamp():
    rows = [f"THE PRESSURE MUST STAY BELOW THE LIMIT NUMBER {n} ON THE GAUGE." for n in range(12)]
    other = "Completely different words in this one."
    assert _check(_lines(rows), other, picture=True).incomplete
    assert not _check(_lines(rows[:2]), other, picture=True).incomplete


def test_a_header_beside_a_text_in_capitals_is_left_out():
    lines = [{"text": "MANUAL OF THE PUMP", "kind": "margin", "at": [150, 20, 850, 20]}, *_lines(PROSE["warning"])]
    assert own_text(lines) == "\n".join(PROSE["warning"])
