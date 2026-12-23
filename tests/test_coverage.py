"""Lines of the source that the model's page does not have. All text is made up."""

import pytest

from app.coverage import DOUBTFUL, MISSING, PRESENT, PageIndex, compare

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


def test_compare_gives_each_missing_line_once_and_in_order():
    data = {"semantic_chunks": [{"title": "Scope", "content": "Clean the tank."}], "tables": [], "figures": []}
    source = "Scope\nPaint the fence blue.\nClean the tank.\nClose every valve.\nPaint the fence blue."
    assert compare(source, data) == {"missing": ["Paint the fence blue.", "Close every valve."], "doubtful": []}
