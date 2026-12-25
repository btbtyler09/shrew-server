"""A table stands in the text where it stands on the page, when the file proves the place. Else it stays at the end."""

import pytest

from app import table_place
from app.assembly import assemble_document
from app.structured_pipeline import synthesize_markdown

ROWS = "<table><tr><th>Column</th><th>Rule</th></tr><tr><td>band</td><td>low below 10</td></tr></table>"


def _line(text, y, x0=90, x1=700, kind="body"):
    return {"text": text, "kind": kind, "at": [x0, y, x1, y]}


def _table(top, bottom, left=90, right=910, html=ROWS, caption=None):
    return {"bbox": [[left, top], [right, top], [right, bottom], [left, bottom]], "html": html, "caption": caption}


def _markdown(chunks, tables, lines, figures=()):
    data = {"metadata": {}, "summary": None, "figures": list(figures), "tables": tables,
            "semantic_chunks": [{"title": t, "content": c, "keywords": [], "section_type": "other"} for t, c in chunks]}
    table_place.mark(data, lines)
    doc = assemble_document("d", "a.pdf", "a.pdf", [{"page": 1, "ok": True, "data": data}])
    return synthesize_markdown(doc)


LINES = [_line("The export has these parts.", 100), _line("2. Columns", 250), _line("Column Rule", 290), _line("band low below 10", 400),
         _line("3. Order", 450), _line("Highest value first. Counters with the same value are in the", 480), _line("order of their names.", 500)]
CHUNKS = [("Overview", "The export has these parts."),
          ("Column definitions", "## 2. Columns\n\n## 3. Order\n\nHighest value first. Counters with the same value are in the order of their names.")]


def _in_order(text, *parts):
    places = [text.index(p) for p in parts]
    return places == sorted(places) and all(text.count(p) == 1 for p in parts)


def test_a_table_stands_between_the_lines_around_it():
    text = _markdown(CHUNKS, [_table(280, 420)], LINES)
    assert _in_order(text, "## 2. Columns", ROWS, "## 3. Order", "Highest value first.")


def test_between_two_chunks_it_stands_before_the_title_of_the_next():
    chunks = [("Columns", "## 2. Columns"), ("Sorting", "## 3. Order\n\nHighest value first.")]
    assert _in_order(_markdown(chunks, [_table(280, 420)], LINES), "## 2. Columns", ROWS, "## Sorting", "## 3. Order")


def test_two_tables_one_after_the_other_keep_their_order():
    second = ROWS.replace("band", "share")
    lines = [*LINES[:4], _line("Column Rule", 425), _line("share low below 10", 440), *LINES[4:]]
    text = _markdown(CHUNKS, [_table(280, 420), _table(422, 445, html=second)], lines)
    assert _in_order(text, "## 2. Columns", ROWS, second, "## 3. Order")


def test_a_table_at_the_top_of_the_page_stands_first():
    chunks = [("Sorting", "## 3. Order\n\nHighest value first. Counters with the same value are in the order of their names.")]
    assert _in_order(_markdown(chunks, [_table(280, 420)], LINES[2:]), ROWS, "## Sorting")


def test_a_caption_that_only_the_table_has_does_not_hide_the_place():
    lines = [*LINES[:2], _line("Table 1: The columns", 270), *LINES[2:]]
    text = _markdown(CHUNKS, [_table(280, 420, caption="Table 1: The columns")], lines)
    assert _in_order(text, "## 2. Columns", "Table 1: The columns", ROWS, "## 3. Order")


_END = {
    "the line above is not in the answer": (CHUNKS, [_line("4. Another heading", 250), *LINES[2:]], _table(280, 420)),
    "the line below is not in the answer": (CHUNKS, [*LINES[:4], _line("5. Not there", 450)], _table(280, 420)),
    "other text stands between them": ([("C", "## 2. Columns\n\nA note.\n\n## 3. Order")], LINES, _table(280, 420)),
    "the two lines stand there twice": ([("C", "## 2. Columns\n\n## 3. Order\n\n## 2. Columns\n\n## 3. Order")], LINES, _table(280, 420)),
    "it is the last thing on the page": (CHUNKS[:1], LINES[:4], _table(280, 420)),
    "there is no box": (CHUNKS, LINES, {**_table(280, 420), "bbox": None}),
    "the file has no text": (CHUNKS, [], _table(280, 420)),
    "the text of the file is hidden": (CHUNKS, [{**line, "kind": "hidden"} for line in LINES], _table(280, 420)),
    "the place is inside a block of code": ([("C", "```\n2. Columns\n3. Order\n```")], LINES, _table(280, 420)),
}


@pytest.mark.parametrize("why", _END)
def test_without_proof_it_stays_at_the_end(why):
    chunks, lines, table = _END[why]
    text = _markdown(chunks, [table], lines)
    assert text.count(ROWS) == 1 and text.endswith(f"{ROWS}\n</page 1>")


PUMP = [_line("The pump runs all day.", 200), _line("Column Rule", 300), _line("band low below 10", 400), _line("The values are good.", 450)]
PARTS = [("Scope", "The pump runs all day."), ("Results", "The values are good.")]


@pytest.mark.parametrize("kind", ["white", "margin"])
@pytest.mark.parametrize("before", [True, False], ids=["after a line", "at the top of the page"])
def test_a_table_never_goes_before_its_own_heading(kind, before):
    """The heading stands in white letters on a coloured band, or counts as a repeated one."""
    lines = [*PUMP[:before], _line("Results", 250, kind=kind), *PUMP[1:]]
    text = _markdown(PARTS if before else PARTS[1:], [_table(280, 420)], lines)
    assert text.endswith(f"{ROWS}\n</page 1>")


@pytest.mark.parametrize("y, top", [(270, 280), (250, 240)], ids=["its words are in the table too", "it lies inside the box"])
def test_a_heading_beside_the_box_is_not_taken_for_a_row(y, top):
    lines = [PUMP[0], _line("Band", y), *PUMP[1:]]
    text = _markdown([PARTS[0], ("Band", "The values are good.")], [_table(top, 420)], lines)
    assert text.index("## Band") < text.index(ROWS)


def test_a_white_line_below_the_table_is_no_proof_either():
    lines = [*PUMP[:3], _line("Remarks", 435, kind="white"), PUMP[3]]
    assert _markdown(PARTS, [_table(280, 420)], lines).endswith(f"{ROWS}\n</page 1>")


def test_a_running_header_does_not_hide_the_place():
    lines = [_line("Report B8 revision 5", 30, kind="margin"), *PUMP[1:], _line("Page 3 of 9", 980, kind="margin")]
    assert _in_order(_markdown(PARTS[1:], [_table(280, 420)], lines), ROWS, "## Results", "The values are good.")


def test_a_caption_that_is_text_of_the_page_stands_beside_its_table():
    chunks = [("Scope", "The pump runs all day.\n\nTable 1: The columns"), ("Results", "The values are good.")]
    lines = [PUMP[0], _line("Table 1: The columns", 270), *PUMP[1:]]
    text = _markdown(chunks, [_table(280, 420, caption="Table 1: The columns")], lines)
    assert _in_order(text, "The pump runs all day.", "Table 1: The columns", ROWS, "## Results")


@pytest.mark.parametrize("formula", ["$$\n2. Columns\n3. Order\n$$", "\\[\n2. Columns\n3. Order\n\\]"])
def test_a_table_never_stands_inside_a_formula(formula):
    assert _markdown([("C", formula)], [_table(280, 420)], LINES).endswith(f"{ROWS}\n</page 1>")
    after = _markdown([("C", f"$$\nx = 1\n$$\n\n{CHUNKS[1][1]}")], [_table(280, 420)], LINES)
    assert _in_order(after, "x = 1", "## 2. Columns", ROWS, "## 3. Order")


@pytest.mark.parametrize("value", ["no", 7, ["2", "columns"], [["2", "columns"], ["3", "order"]]])
def test_the_place_never_comes_from_the_answer_of_the_model(value):
    assert _markdown(CHUNKS, [{**_table(280, 420), "between": value}], []).endswith(f"{ROWS}\n</page 1>")
    data = {"metadata": {}, "summary": None, "figures": [], "tables": [{**_table(280, 420), "between": value}],
            "semantic_chunks": [{"title": None, "content": CHUNKS[1][1], "keywords": [], "section_type": "other"}]}
    doc = assemble_document("d", "a.pdf", "a.pdf", [{"page": 1, "ok": True, "data": data}])      # without mark()
    assert synthesize_markdown(doc).endswith(f"{ROWS}\n</page 1>")


def test_a_table_that_was_joined_over_two_pages_stays_at_the_end():
    pages = []
    for page, rows, box in ((1, ROWS, _table(280, 990)), (2, ROWS.replace("band", "share"), _table(20, 420))):
        data = {"metadata": {}, "summary": None, "figures": [], "tables": [{**box, "html": rows}],
                "semantic_chunks": [{"title": None, "content": CHUNKS[1][1], "keywords": [], "section_type": "other"}]}
        table_place.mark(data, LINES if page == 1 else LINES[4:])
        pages.append({"page": page, "ok": True, "data": data})
    doc = assemble_document("d", "a.pdf", "a.pdf", pages)
    if len(doc["tables"]) == 1:
        assert "share" in synthesize_markdown(doc).split("</page 1>")[0].split("their names.")[1]
