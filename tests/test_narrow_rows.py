"""`tables[].rows_narrower_than_head`: a sign that values can stand under a wrong heading."""
import pytest

from app import assembly as asm
from app.structured_pipeline import build_structured_json

HEAD = "<tr><th>Pump</th><th>Flow</th><th>Unit</th><th>Head</th></tr>"


def _row(*cells):
    return "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


def _table(*rows, head=HEAD):
    return f"<table>{head}{''.join(rows)}</table>"


FULL, SHORT = _row("P-1", "400", "GPM", "25"), _row("P-2", "400", "25")


@pytest.mark.parametrize("html,expect", [
    (_table(FULL, FULL), False),
    (_table(SHORT, SHORT, FULL), True),
    (_table(SHORT, FULL), False),                                        # half is not most
    (_table(_row("P-1", "400", "", ""), _row("P-2", "", "", "")), False),  # empty places are places
    (_table('<tr><td>P-1</td><td>4</td><td>m</td><td rowspan="4">see page 2</td></tr>',
            *[_row(p, "4", "m") for p in ("P-2", "P-3", "P-4")]), False),  # the last cell goes down
    (_table('<tr><td colspan="4">Rented pumps</td></tr>', '<tr><td colspan="4">Own pumps</td></tr>', FULL), False),
    (_table(FULL, _row("", "", ""), _row("", ""), _row("")), False),     # rows without a value do not count
    (_table(FULL, FULL, head='<tr><th colspan="9">Pumps of the plant</th></tr>' + HEAD), False),  # a wide title
    # A line of one cell names the rows below it, and does not count, with or without colspan.
    (_table(_row("Part A"), FULL, _row("Part B")), False),
    (_table('<tr><td colspan="4">Part A</td></tr>', '<tr><td colspan="4">Part B</td></tr>', SHORT), True),
    (_table(_row("Part A"), _row("Part B")), None),
    # The two cells above go down, so the one cell of the row is the value of its last column.
    (_table('<tr><td rowspan="3">P-1</td><td rowspan="3">4</td><td>a</td></tr>', _row("b"), _row("c")), True),
    # With two headings, one cell can also be a row without its value.
    (_table(_row("P-1"), _row("P-2"), _row("P-3", "4"), head="<tr><th>Pump</th><th>Flow</th></tr>"), True),
    (_table(SHORT, SHORT, head=""), None),                               # no head
    (_table(), None),                                                    # no row under the head
    ("", None),
])
def test_most_rows_narrower_than_the_head(html, expect):
    assert asm.rows_narrower_than_head(html) is expect


def _doc(source="model", html=_table(SHORT, SHORT)):
    page = {"page": 1, "ok": True, "data": {
        "metadata": {}, "summary": "s", "semantic_chunks": [], "figures": [],
        "tables": [{"bbox": None, "caption": None, "html": html}]}}
    if source:
        page["source"] = source
    return asm.assemble_document("d", "/x.pdf", "pdf", [page])


@pytest.mark.parametrize("source,expect", [("model", True), (None, True), ("cells", None)])
def test_only_a_table_that_the_model_wrote_is_checked(source, expect):
    """The cells of a workbook come from the file, so their places are right."""
    table = build_structured_json(_doc(source), 1, "v0.6")["tables"][0]
    assert table["rows_narrower_than_head"] is expect


def test_the_table_itself_does_not_change():
    html = _table(SHORT, SHORT)
    table = build_structured_json(_doc(html=html), 1, "v0.6")["tables"][0]
    assert table["html"] == html and table["flat_text"] == asm.table_flat_text(html, None)


def test_the_v04_answer_has_no_new_field():
    assert "rows_narrower_than_head" not in build_structured_json(_doc(), 1, "v0.4")["tables"][0]
    assert "rows_narrower_than_head" in build_structured_json(_doc(), 1, "v0.5")["tables"][0]
