"""The last look: all text of the pages is in the finished document."""
import copy

import pytest

from app import last_look
from app.assembly import assemble_document

HEAD = "<tr><th>Item</th><th>Flow</th></tr>"


def _row(name, value):
    return f"<tr><td>{name}</td><td>{value}</td></tr>"


def _page(n, chunks=(), tables=(), figures=(), source="document"):
    return {"page": n, "ok": True, "source": "model", "status": "ok", "data": {
        "metadata": {}, "summary": "", "figures": list(figures), "tables": list(tables),
        "semantic_chunks": [{"title": t, "title_source": source, "content": c, "keywords": [], "section_type": "other"}
                            for t, c in chunks]}}


def _table(rows, y0, y1, caption=None, head=HEAD):
    return {"html": f"<table>{head}{''.join(rows)}</table>", "bbox": [50, y0, 950, y1], "caption": caption}


def _two_pages(caption=None, first=None):
    return [_page(1, [("Pumps", "The list follows.")], [_table([_row("P-101", 40), _row("Gate valve", "0.20")], 300, 980, first)]),
            _page(2, [("Notes", "End of the list.")], [_table([_row("P-102", 55), _row("Gate valve", "0.20")], 30, 400, caption)])]


def _document(pages, refine=None):
    return assemble_document("d", "a.pdf", "pdf", copy.deepcopy(pages), table_refiner=refine)


def test_a_joined_table_without_a_loss_is_quiet():
    pages = _two_pages()
    doc = _document(pages)
    assert [t["pages"] for t in doc["tables"]] == [[1, 2]]
    assert last_look.lost(pages, doc) == []


def test_a_row_that_the_join_loses_is_found_also_when_the_same_row_stands_there_once():
    pages = _two_pages()
    doc = _document(pages, lambda prev, nxt: (prev["html"], None))
    assert last_look.lost(pages, doc) == [{"page": 2, "text": "P-102 | 55"}, {"page": 2, "text": "Gate valve | 0.20"}]


def test_a_row_over_the_page_break_that_is_whole_again_is_no_loss():
    pages = _two_pages()
    pages[1]["data"]["tables"][0]["html"] = f"<table>{HEAD}{_row('with a check valve', '')}{_row('P-102', 55)}</table>"
    whole = f"<table>{HEAD}{_row('P-101', 40)}{_row('Gate valve with a check valve', '0.20')}{_row('P-102', 55)}</table>"
    assert last_look.lost(pages, _document(pages, lambda prev, nxt: (whole, None))) == []


def test_the_caption_of_the_second_part_is_found():
    pages = _two_pages("Flow at 60 Hz")
    doc = _document(pages)
    assert [t["pages"] for t in doc["tables"]] == [[1, 2]]
    assert last_look.lost(pages, doc) == [{"page": 2, "text": "Flow at 60 Hz"}]


@pytest.mark.parametrize("caption", ["Table 3. Pumps (continued)", "Pumps, cont'd", "Table 3 (concluded)"])
def test_the_same_caption_again_is_no_loss(caption):
    pages = _two_pages(caption, first="Table 3. Pumps")
    assert last_look.lost(pages, _document(pages)) == []


def test_a_lost_paragraph_and_a_lost_title_are_found():
    pages = _two_pages()
    doc = _document(pages)
    doc["chunks"] = [c for c in doc["chunks"] if c["title"] != "Notes"]
    assert last_look.lost(pages, doc) == [{"page": 2, "text": "Notes"}, {"page": 2, "text": "End of the list."}]


def test_a_failed_page_and_a_dropped_figure_are_no_loss():
    pages = [_page(1, [("A", "One.")], figures=[{"caption": "Logo of the firm", "bbox": None}]),
             {"page": 2, "ok": False, "data": None, "status": "transport_error"}]
    doc = _document(pages)
    doc["figures"] = []
    assert last_look.lost(pages, doc, dropped=["Logo of the firm"]) == []
    assert last_look.lost(pages, doc) == [{"page": 1, "text": "Logo of the firm"}]


def test_words_joined_over_a_page_break_and_latex_marks_are_no_loss():
    pages = [_page(1, [("A", "The pump has a flow of")]), _page(2, [(None, "40 gpm and \\frac{a}{b} more.")])]
    doc = _document(pages)
    assert len(doc["chunks"]) == 1
    doc["chunks"][0]["content"] = doc["chunks"][0]["content"].replace("\\frac{a}{b}", "$\\frac{a}{b}$")
    assert last_look.lost(pages, doc) == []


def test_a_repeated_head_in_several_joined_tables_is_no_loss():
    pages = []
    for n in range(1, 9, 2):
        pages += [_page(n, tables=[_table([_row(f"P-{n}", n)], 300, 980, f"Table {n}. Pumps")]),
                  _page(n + 1, tables=[_table([_row(f"P-{n + 1}", n + 1)], 30, 400)])]
    doc = _document(pages)
    assert [t["pages"] for t in doc["tables"]] == [[1, 2], [3, 4], [5, 6], [7, 8]]
    assert last_look.lost(pages, doc) == []
    doc["tables"][2]["html"] = doc["tables"][2]["html"].replace(_row("P-6", 6), "")
    assert last_look.lost(pages, doc) == [{"page": 6, "text": "P-6 | 6"}]


def test_a_head_that_is_really_lost_is_named():
    pages = _two_pages()
    doc = _document(pages)
    doc["tables"][0]["html"] = doc["tables"][0]["html"].replace(HEAD, "")      # joined, and no head is left
    assert last_look.lost(pages, doc) == [{"page": 1, "text": "Item | Flow"}, {"page": 2, "text": "Item | Flow"}]


@pytest.mark.parametrize("gone", [0, 1])
def test_two_tables_with_the_same_head_need_it_two_times(gone):
    pages = [_page(1, tables=[_table([_row("P-1", 1)], 100, 300, "Table 1. Pumps")]),
             _page(2, tables=[_table([_row("P-2", 2)], 400, 600, "Table 2. Fans")])]
    doc = _document(pages)
    assert [t["pages"] for t in doc["tables"]] == [[1], [2]]
    doc["tables"][gone]["html"] = doc["tables"][gone]["html"].replace(HEAD, "")
    assert [piece["text"] for piece in last_look.lost(pages, doc)] == ["Item | Flow"]


def test_a_lost_head_beside_a_joined_table_is_named():
    pages = [*_two_pages(), _page(3, tables=[_table([_row("P-3", 3)], 400, 600, "Table 2. Fans")])]
    doc = _document(pages)
    assert [t["pages"] for t in doc["tables"]] == [[1, 2], [3]]
    doc["tables"][1]["html"] = doc["tables"][1]["html"].replace(HEAD, "")
    assert last_look.lost(pages, doc) == [{"page": 3, "text": "Item | Flow"}]


@pytest.mark.parametrize("source, named", [("document", ["Fan data"]), ("model", []), ("not_checked", [])])
def test_only_a_title_of_the_document_counts(source, named):
    """A paragraph over the page break keeps the title of its first part."""
    pages = [_page(1, [("Pumps", "The pump has a flow of")]), _page(2, [("Fan data", "40 gpm in the test.")], source=source)]
    doc = _document(pages)
    assert len(doc["chunks"]) == 1
    assert [piece["text"] for piece in last_look.lost(pages, doc)] == named
