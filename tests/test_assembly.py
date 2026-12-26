from pathlib import Path

import pytest
from PIL import Image

from app.assembly import (
    aggregate_metadata,
    join_doc_summary,
    assemble_document,
    crop_bbox,
    stitch_pages,
    table_flat_text,
)


def _page(page, chunks=(), summary="s", meta=None, figures=(), tables=()):
    return {"page": page, "ok": True, "data": {
        "metadata": meta or {"title": None, "authors": [], "organization": None,
                             "year": None, "doc_type": None},
        "summary": summary, "semantic_chunks": list(chunks),
        "figures": list(figures), "tables": list(tables)}}


def test_metadata_first_non_null_and_doctype_majority():
    metas = [
        {"title": None, "authors": [], "organization": None, "year": None, "doc_type": "report"},
        {"title": "T", "authors": ["A"], "organization": None, "year": "2019", "doc_type": "paper"},
        {"title": "X", "authors": [], "organization": "Org", "year": None, "doc_type": "paper"},
    ]
    m = aggregate_metadata(metas)
    assert m["title"] == "T" and m["authors"] == ["A"]
    assert m["organization"] == "Org" and m["year"] == "2019"
    assert m["doc_type"] == "paper"          # majority 2-1


def test_doctype_tie_breaks_to_earliest_page():
    metas = [{"doc_type": "report"}, {"doc_type": "paper"}]
    assert aggregate_metadata(metas)["doc_type"] == "report"


def test_doc_summary_joins_non_null_in_order():
    assert join_doc_summary(["a", None, "b"]) == "a\nb"


def test_chunk_ids_and_provenance():
    doc = assemble_document("d1", "/f.pdf", "arxiv", [
        _page(1, chunks=[{"chunk_id": "1", "title": "t", "content": "Alpha.",
                          "keywords": [], "section_type": "introduction"}]),
        _page(2, chunks=[{"chunk_id": "1", "title": "u", "content": "Beta.",
                          "keywords": [], "section_type": "results"}]),
    ], stitch=False)
    assert [c["chunk_id"] for c in doc["chunks"]] == ["p1_c1", "p2_c1"]
    assert doc["chunks"][1]["pages"] == [2]


def test_failed_page_listed_but_contributes_nothing():
    doc = assemble_document("d1", "/f.pdf", "arxiv",
                            [_page(1), {"page": 2, "ok": False, "data": None}], stitch=False)
    assert doc["pages"][1] == {"page": 2, "page_summary": None, "hires_px": None, "ok": False}
    assert all(c["pages"] == [1] for c in doc["chunks"])


def test_stitch_merges_midsentence_prose():
    doc = assemble_document("d", "/f.pdf", "arxiv", [
        _page(1, chunks=[{"chunk_id": "1", "title": "t", "keywords": ["k1"],
                          "section_type": "technical_content",
                          "content": "The reactor operates at a pressure of"}]),
        _page(2, chunks=[{"chunk_id": "1", "title": "", "keywords": ["k2"],
                          "section_type": "technical_content",
                          "content": "155 bar under normal conditions."}]),
    ])
    assert len(doc["chunks"]) == 1
    c = doc["chunks"][0]
    assert c["chunk_id"] == "p1_c1" and c["pages"] == [1, 2]
    assert c["content"] == "The reactor operates at a pressure of 155 bar under normal conditions."
    assert c["keywords"] == ["k1", "k2"]


def test_no_stitch_when_terminal_punctuation():
    doc = assemble_document("d", "/f.pdf", "arxiv", [
        _page(1, chunks=[{"chunk_id": "1", "title": "t", "keywords": [],
                          "section_type": "results", "content": "It ends here."}]),
        _page(2, chunks=[{"chunk_id": "1", "title": "u", "keywords": [],
                          "section_type": "results", "content": "and continues"}]),
    ])
    assert len(doc["chunks"]) == 2


def test_no_stitch_when_next_starts_uppercase():
    # prev mid-sentence ("...pressure of") but next starts "The result..." -> no merge
    doc = assemble_document("d", "/f.pdf", "arxiv", [
        _page(1, chunks=[{"chunk_id": "1", "title": "t", "keywords": [],
                          "section_type": "technical_content",
                          "content": "The reactor operates at a pressure of"}]),
        _page(2, chunks=[{"chunk_id": "1", "title": "u", "keywords": [],
                          "section_type": "technical_content",
                          "content": "The result was catastrophic."}]),
    ])
    assert len(doc["chunks"]) == 2


def test_no_stitch_across_failed_page_gap():
    # pages 1 and 3 present (page 2 failed) -> no merge even if texts line up
    doc = assemble_document("d", "/f.pdf", "arxiv", [
        _page(1, chunks=[{"chunk_id": "1", "title": "t", "keywords": [],
                          "section_type": "technical_content",
                          "content": "The reactor operates at a pressure of"}]),
        {"page": 2, "ok": False, "data": None},
        _page(3, chunks=[{"chunk_id": "1", "title": "u", "keywords": [],
                          "section_type": "technical_content",
                          "content": "155 bar under normal conditions."}]),
    ])
    assert len(doc["chunks"]) == 2


def test_no_stitch_when_list_like():
    # next content = "1. item one\n2. item two\n3. item three" -> digit-led list
    # head is a digit (clears _starts_like_continuation) but _is_prose still
    # rejects it (>=2 list-line matches) -> no merge
    doc = assemble_document("d", "/f.pdf", "arxiv", [
        _page(1, chunks=[{"chunk_id": "1", "title": "t", "keywords": [],
                          "section_type": "technical_content",
                          "content": "The reactor operates at a pressure of"}]),
        _page(2, chunks=[{"chunk_id": "1", "title": "u", "keywords": [],
                          "section_type": "technical_content",
                          "content": "1. item one\n2. item two\n3. item three"}]),
    ])
    assert len(doc["chunks"]) == 2


def test_crop_scales_from_hires_dims():
    img = Image.new("RGB", (2000, 1000))
    out = crop_bbox(img, [100, 200, 600, 700])
    assert out.size == (1000, 500)          # (600-100)/1000*2000, (700-200)/1000*1000


def test_crop_clamps_out_of_bounds():
    img = Image.new("RGB", (1000, 1000))
    out = crop_bbox(img, [-50, 0, 1200, 500])
    assert out.size == (1000, 500)


def test_crop_drops_degenerate_and_tiny():
    img = Image.new("RGB", (1000, 1000))
    assert crop_bbox(img, [500, 500, 400, 600]) is None      # x1 < x0
    assert crop_bbox(img, [0, 0, 30, 30]) is None            # 0.09% area


def test_flat_text_linearizes_rows():
    html = "<table><tr><th>Name</th><th>Qty</th></tr><tr><td>bolt</td><td>4</td></tr></table>"
    assert table_flat_text(html, "Parts list") == "Parts list\nName | Qty\nbolt | 4"


# ── a joined cell keeps its places, so each value stays under its heading ────

def _flat(*rows):
    return table_flat_text("<table>" + "".join(f"<tr>{r}</tr>" for r in rows) + "</table>", None).split("\n")


HEAD4 = "<th>Code</th><th>Name</th><th>North</th><th>South</th>"


def test_flat_text_cell_over_two_columns():
    assert _flat(HEAD4, '<td colspan="2">Subtotal</td><td>21</td><td>22</td>') == [
        "Code | Name | North | South", "Subtotal |  | 21 | 22"]


def test_flat_text_cell_over_two_rows():
    assert _flat(HEAD4, '<td rowspan="2">B1</td><td>Valve</td><td>31</td><td>32</td>',
                 "<td>Tank</td><td>41</td><td>42</td>", "<td>C1</td><td>Pipe</td><td>51</td><td>52</td>")[1:] == [
        "B1 | Valve | 31 | 32", " | Tank | 41 | 42", "C1 | Pipe | 51 | 52"]


def test_flat_text_cell_over_two_columns_and_two_rows():
    assert _flat(HEAD4, '<td>A1</td><td colspan="2" rowspan="2">closed</td><td>12</td>',
                 "<td>A2</td><td>22</td>", "<td>A3</td><td>x</td><td>31</td><td>32</td>")[1:] == [
        "A1 | closed |  | 12", "A2 |  |  | 22", "A3 | x | 31 | 32"]


def test_flat_text_two_joined_cells_above_one_row():
    assert _flat('<th rowspan="2">Part</th><th colspan="2">Flow</th><th rowspan="2">Note</th>',
                 "<th>min</th><th>max</th>", "<td>P1</td><td>3</td><td>4</td><td>ok</td>") == [
        "Part | Flow |  | Note", " | min | max", "P1 | 3 | 4 | ok"]


def test_flat_text_joined_cell_at_the_end_adds_nothing():
    assert _flat(HEAD4, '<td colspan="4">Pumps</td>', '<td>A1</td><td>Pump</td><td colspan="2">none</td>')[1:] == [
        "Pumps", "A1 | Pump | none"]


def test_flat_text_empty_cells_stay():
    assert _flat(HEAD4, "<td>C1</td><td></td><td></td><td>52</td>", "<td>C2</td><td>x</td><td></td><td></td>")[1:] == [
        "C1 |  |  | 52", "C2 | x |  | "]


def test_flat_text_joined_head_does_not_reach_into_the_body():
    html = ('<table><thead><tr><th rowspan="3">Part</th><th>Qty</th></tr></thead>'
            "<tbody><tr><td>bolt</td><td>4</td></tr></tbody></table>")
    assert table_flat_text(html, None) == "Part | Qty\nbolt | 4"


@pytest.mark.parametrize("number", ["0", "-2", "", "two", "²", "1.5", "2;3"])
def test_flat_text_a_span_that_is_no_number_is_one(number):
    assert _flat(HEAD4, f'<td colspan="{number}" rowspan="{number}">A1</td><td>Pump</td><td>11</td><td>12</td>',
                 "<td>A2</td><td>Tank</td><td>21</td><td>22</td>")[1:] == ["A1 | Pump | 11 | 12", "A2 | Tank | 21 | 22"]


def test_flat_text_a_large_span_does_not_make_a_large_text():
    big = "9" * 5000
    assert _flat(f'<td colspan="{big}" rowspan="{big}">A</td><td>B</td>', "<td>C</td>") == [
        "A" + " | " * 100 + "B", " | " * 100 + "C"]
    row = f'<td colspan="{big}" rowspan="{big}">x</td>' * 300
    lines = _flat(row, *["<td>y</td>"] * 300)
    assert max(map(len, lines)) < 1500 and lines[0].count("x") == 300 and lines[-1].endswith("y")


def test_assemble_document_produces_crops_and_hires_px(tmp_path):
    hires_path = tmp_path / "p1.png"
    Image.new("RGB", (2000, 1000)).save(hires_path)

    doc = assemble_document(
        "d1", "/f.pdf", "arxiv",
        [_page(1,
               tables=[{"bbox": [100, 200, 600, 700], "caption": "Parts list",
                        "html": "<table><tr><th>Name</th><th>Qty</th></tr>"
                                "<tr><td>bolt</td><td>4</td></tr></table>"}],
               figures=[{"bbox": [100, 200, 600, 700], "caption": "A figure"}])],
        hires_images={1: str(hires_path)},
        crops_dir=str(tmp_path),
        stitch=False,
    )

    assert doc["pages"][0]["hires_px"] == [2000, 1000]

    table = doc["tables"][0]
    assert table["flat_text"] == "Parts list\nName | Qty\nbolt | 4"
    assert table["crop_path"] == str(tmp_path / f"{table['table_id']}.png")
    assert Path(table["crop_path"]).is_file()

    figure = doc["figures"][0]
    assert figure["crop_path"] == str(tmp_path / f"{figure['figure_id']}.png")
    assert Path(figure["crop_path"]).is_file()


# ── cross-page table stitching ──────────────────────────────────────────────
# Thresholds calibrated on the GT test split: 29 hand-labeled consecutive-page
# table pairs, 9 true continuations / 20 not; should_stitch_tables scores
# perfectly on all 29 (see assembly.py comment for the evidence).

from app.assembly import should_stitch_tables, stitch_tables

H2 = "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>"


def _tbl(page, y0=0, y1=1000, html=H2, caption=None, tid=None):
    return {"table_id": tid or f"d_p{page}_t1", "page": page, "pages": [page],
            "bbox": [100, y0, 900, y1], "caption": caption, "html": html,
            "flat_text": "", "crop_path": None}


def test_true_continuation_merges_rows_and_pages():
    prev = _tbl(1, y1=1000)
    nxt = _tbl(2, y0=0, html="<table><tr><td>3</td><td>4</td></tr></table>")
    out = stitch_tables([prev, nxt])
    assert len(out) == 1
    t = out[0]
    assert t["pages"] == [1, 2] and t["page"] == 1
    assert t["table_id"] == "d_p1_t1"
    assert "<td>3</td>" in t["html"] and "<td>1</td>" in t["html"]
    assert "3 | 4" in t["flat_text"]


def test_joined_cell_at_the_page_break_keeps_its_places():
    prev = _tbl(1, html="<table><tr><th>Code</th><th>Name</th><th>Qty</th></tr>"
                        '<tr><td colspan="2">Subtotal</td><td>5</td></tr></table>')
    nxt = _tbl(2, html='<table><tr><td colspan="2">Total</td><td>9</td></tr></table>')
    out = stitch_tables([prev, nxt])
    assert len(out) == 1
    assert out[0]["flat_text"].split("\n") == ["Code | Name | Qty", "Subtotal |  | 5", "Total |  | 9"]


# ── a joined cell at the end of a piece does not move the rows of the next page ──

def _joined(first, second, sections=False):
    """The rows of two pieces, joined by the server: (html, lines of flat_text)."""
    head = "<tr><th>Group</th><th>Part</th><th>Flow</th></tr>"
    one = f"<thead>{head}</thead><tbody>{first}</tbody>" if sections else head + first
    out = stitch_tables([_tbl(1, html=f"<table>{one}</table>"), _tbl(2, html=f"<table>{second}</table>")])
    assert len(out) == 1
    return out[0]["html"], out[0]["flat_text"].split("\n")[1:]


def _tr(*cells):
    return "<tr>" + "".join(c if c.startswith("<") else f"<td>{c}</td>" for c in cells) + "</tr>"


def _over(rows, text="A", columns=1):
    return f'<td rowspan="{rows}"' + (f' colspan="{columns}"' if columns > 1 else "") + f">{text}</td>"


@pytest.mark.parametrize("sections", [False, True])
@pytest.mark.parametrize("rows", ["3", "4", "99999999"])
def test_cell_that_reaches_over_the_end_is_cut_before_the_joining(rows, sections):
    html, lines = _joined(_tr(_over(rows), "P1", "1") + _tr("P2", "2"), _tr("B", "P3", "3") + _tr("B", "P4", "4"), sections)
    assert lines == ["A | P1 | 1", " | P2 | 2", "B | P3 | 3", "B | P4 | 4"]
    assert '<td rowspan="2">A</td>' in html


def test_cell_of_the_last_row_is_cut_to_one_row():
    html, lines = _joined(_tr(_over(2), "P1", "1"), _tr("B", "P3", "3"))
    assert lines == ["A | P1 | 1", "B | P3 | 3"] and "rowspan" not in html


def test_cell_that_really_goes_on_keeps_its_rows():
    html, lines = _joined(_tr(_over(4), "P1", "1") + _tr("P2", "2"), _tr("P3", "3") + _tr("P4", "4") + _tr("B", "P5", "5"))
    assert lines == ["A | P1 | 1", " | P2 | 2", " | P3 | 3", " | P4 | 4", "B | P5 | 5"]
    assert '<td rowspan="4">A</td>' in html


def test_cell_that_goes_on_is_cut_at_the_first_complete_row():
    html, lines = _joined(_tr(_over(9), "P1", "1"), _tr("P2", "2") + _tr("B", "P3", "3") + _tr("B", "P4", "4"))
    assert lines == ["A | P1 | 1", " | P2 | 2", "B | P3 | 3", "B | P4 | 4"]
    assert '<td rowspan="2">A</td>' in html


def test_cell_over_two_columns_goes_on_only_where_two_places_are_missing():
    first = _tr(_over(3, columns=2), "1")
    assert _joined(first, _tr("2") + _tr("B", "P3", "3"))[1] == ["A |  | 1", " |  | 2", "B | P3 | 3"]
    assert _joined(first, _tr("P2", "2") + _tr("B", "P3", "3"))[1] == ["A |  | 1", "P2 | 2", "B | P3 | 3"]


def test_page_with_one_column_less_everywhere_is_not_moved_in_its_first_row_only():
    assert _joined(_tr(_over(2), "P1", "1"), _tr("P2", "2") + _tr("P3", "3") + _tr("P4", "4"))[1] == [
        "A | P1 | 1", "P2 | 2", "P3 | 3", "P4 | 4"]


def test_whole_page_below_a_cell_that_goes_on():
    assert _joined(_tr(_over(3), "P1", "1"), _tr("P2", "2") + _tr("P3", "3"))[1] == [
        "A | P1 | 1", " | P2 | 2", " | P3 | 3"]


def test_joined_cell_inside_a_piece_stays_as_it_is():
    first = _tr(_over(2), "P1", "1") + _tr("P2", "2")
    html, lines = _joined(first, _tr(_over(2, "B"), "P3", "3") + _tr("P4", "4"))
    assert lines == ["A | P1 | 1", " | P2 | 2", "B | P3 | 3", " | P4 | 4"] and html.count('rowspan="2"') == 2


@pytest.mark.parametrize("last", ["tbody", "tfoot"])
def test_rows_of_the_next_page_stand_after_the_last_part_of_the_table(last):
    head = "<thead><tr><th>Group</th><th>Part</th><th>Flow</th></tr></thead>"
    one = f"<table>{head}<tbody>{_tr('A', 'P1', '1')}</tbody><{last}>{_tr(_over(3), 'P2', '2')}</{last}></table>"
    out = stitch_tables([_tbl(1, html=one), _tbl(2, html="<table>" + _tr("B", "P3", "3") + _tr("B", "P4", "4") + "</table>")])
    assert out[0]["flat_text"].split("\n")[1:] == ["A | P1 | 1", "A | P2 | 2", "B | P3 | 3", "B | P4 | 4"]


def test_rows_of_the_next_page_do_not_go_into_the_head():
    for one in ("<table><thead><tr><th>Part</th><th>Flow</th></tr></thead></table>",
                "<table><thead><tr><th>Part</th><th>Flow</th></tr></thead><tbody></tbody></table>"):
        out = stitch_tables([_tbl(1, html=one), _tbl(2, html="<table>" + _tr("P1", "1") + "</table>")])
        assert out[0]["html"].index("</thead>") < out[0]["html"].index("P1")


def test_each_table_is_read_once_while_pages_are_joined(monkeypatch):
    from app import assembly
    read = []
    real = assembly.BeautifulSoup
    monkeypatch.setattr(assembly, "BeautifulSoup", lambda html, kind: read.append(html) or real(html, kind))
    rows = "".join(_tr("A", f"P{i}", str(i)) for i in range(9))
    out = stitch_tables([_tbl(p, html=f"<table>{rows}</table>") for p in range(1, 31)])
    assert len(out) == 10 and sum("P8" in html for html in read) == 30


def test_first_piece_without_a_row_takes_the_rows_of_the_next():
    from app.assembly import _rowappend_html
    for empty in ("<table></table>", "<table><tbody></tbody></table>", "<table><thead></thead></table>"):
        html = _rowappend_html({"html": empty}, {"html": "<table>" + _tr("P1", "1") + "</table>"})
        assert table_flat_text(html, None) == "P1 | 1"


@pytest.mark.parametrize("second, kept", [
    ("<tr><th>min</th><th>max.</th></tr>", False), ("<tr><th>Min:</th><th>MAX</th></tr>", False),
    ("<tr><td>min</td><td>max.</td></tr>", False), ("<tr><th>min</th><th>mean</th></tr>", True),
    ("<tr><th>-min</th><th>max</th></tr>", True), ("<tr><th>min max</th></tr>", True)])
def test_repeated_second_head_row_that_is_read_with_another_full_stop(second, kept):
    top = '<tr><th rowspan="2">Part</th><th colspan="2">Flow</th></tr>'
    one = f"<table>{top}<tr><th>min</th><th>max</th></tr>{_tr('P1', '3', '4')}</table>"
    lines = stitch_tables([_tbl(1, html=one), _tbl(2, html=f"<table>{top}{second}{_tr('P9', '7', '8')}</table>")])[0]["flat_text"].split("\n")
    assert lines[:3] == ["Part | Flow", " | min | max", "P1 | 3 | 4"] and lines[-1] == "P9 | 7 | 8"
    assert len(lines) == (5 if kept else 4)


def test_cut_holds_over_three_pages():
    page = [_tbl(1, html="<table><tr><th>Group</th><th>Part</th></tr>" + _tr(_over(5), "P1") + "</table>"),
            _tbl(2, html="<table>" + _tr("B", "P2") + _tr(_over(7, "C"), "P3") + "</table>"),
            _tbl(3, html="<table>" + _tr("D", "P4") + _tr("D", "P5") + "</table>")]
    out = stitch_tables(page)
    assert len(out) == 1 and "rowspan" not in out[0]["html"]
    assert out[0]["flat_text"].split("\n")[1:] == ["A | P1", "B | P2", "C | P3", "D | P4", "D | P5"]


def test_repeated_header_row_is_dropped():
    prev = _tbl(1, y1=1000)
    nxt = _tbl(2, y0=0, html=H2)  # same header + same data row
    out = stitch_tables([prev, nxt])
    assert len(out) == 1
    assert out[0]["html"].count("<th>A</th>") == 1, "header must not repeat"


def test_mid_page_tables_do_not_merge():
    # The NASA/AEDC trap: identical headers every page, but mid-page geometry.
    assert not should_stitch_tables(_tbl(1, y1=551), _tbl(2, y0=382))
    assert not should_stitch_tables(_tbl(1, y1=634), _tbl(2, y0=0))   # TABLE 6->7 case
    assert not should_stitch_tables(_tbl(1, y1=1000), _tbl(2, y0=357))


def test_column_structure_change_blocks_merge():
    # The Atachment-0006 trap: y1=942/y0=113 passes... but 2 cols vs 5 cols.
    five = "<table><tr><th>a</th><th>b</th><th>c</th><th>d</th><th>e</th></tr></table>"
    assert not should_stitch_tables(_tbl(1, y1=942), _tbl(2, y0=90, html=five))


def test_fresh_table_caption_blocks_merge_but_continued_allows():
    assert not should_stitch_tables(
        _tbl(1, y1=1000), _tbl(2, y0=0, caption="Table 8-5. More results"))
    assert should_stitch_tables(
        _tbl(1, y1=1000), _tbl(2, y0=0, caption="Table 8-4 (continued)"))
    # A stray fragment caption that is not a fresh "Table N." heading is fine
    # (DTIC_ADB028240's "Row Location (see Fig. 6)").
    assert should_stitch_tables(
        _tbl(1, y1=1000), _tbl(2, y0=0, caption="Row Location (see Fig. 6)"))


def test_null_bbox_blocks_merge():
    a, b = _tbl(1), _tbl(2)
    a["bbox"] = None
    assert not should_stitch_tables(a, b)


def test_three_page_chain_merges_into_one():
    p1 = _tbl(1, y1=1000)
    p2 = _tbl(2, y0=0, y1=1000, html="<table><tr><td>3</td><td>4</td></tr></table>")
    p3 = _tbl(3, y0=0, html="<table><tr><td>5</td><td>6</td></tr></table>")
    out = stitch_tables([p1, p2, p3])
    assert len(out) == 1
    assert out[0]["pages"] == [1, 2, 3]
    assert "5 | 6" in out[0]["flat_text"]


def test_no_stitch_across_a_page_gap():
    # Page 2 failed (no tables from it) -> pages 1 and 3 are not adjacent.
    out = stitch_tables([_tbl(1, y1=1000), _tbl(3, y0=0)])
    assert len(out) == 2


def test_only_first_table_of_next_page_can_continue():
    prev = _tbl(1, y1=1000)
    first = _tbl(2, y0=0, html="<table><tr><td>3</td><td>4</td></tr></table>")
    second = _tbl(2, y0=500, y1=800, tid="d_p2_t2")
    out = stitch_tables([prev, first, second])
    assert len(out) == 2
    assert out[0]["pages"] == [1, 2]
    assert out[1]["table_id"] == "d_p2_t2" and out[1]["pages"] == [2]


def test_assemble_document_stitches_tables_when_stitch_true():
    doc = assemble_document("d", "/f.pdf", "arxiv", [
        _page(1, tables=[{"bbox": [100, 800, 900, 1000], "caption": "Parts",
                          "html": H2}]),
        _page(2, tables=[{"bbox": [100, 0, 900, 200], "caption": None,
                          "html": "<table><tr><td>3</td><td>4</td></tr></table>"}]),
    ])
    assert len(doc["tables"]) == 1
    assert doc["tables"][0]["pages"] == [1, 2]
    assert doc["tables"][0]["caption"] == "Parts"


def test_pad_bbox_expands_and_clamps():
    from app.assembly import pad_bbox
    assert pad_bbox([100, 700, 900, 960], 40) == [60, 660, 940, 1000]
    assert pad_bbox([10, 0, 995, 1000], 40) == [0, 0, 1000, 1000]


def test_composite_crops_are_bbox_padded():
    """The fragment crops must be larger than the raw bboxes dictate — a tight
    crop can clip the header row, and the re-extraction can't recover content
    that never made it into the composite."""
    from app.assembly import build_table_composite
    a = Image.new("RGB", (1000, 1000), "white")
    # paint a black border just OUTSIDE the bbox: visible only if padded
    px = a.load()
    for x in range(80, 920):
        px[x, 680] = (0, 0, 0)   # 20 units above bbox y0=700
    b = Image.new("RGB", (1000, 1000), "white")
    comp = build_table_composite(a, [100, 700, 900, 960], b, [100, 0, 900, 100])
    assert comp is not None
    # margin(50) + the padded strip should contain the black line
    from PIL import ImageOps
    assert comp.convert("L").getextrema()[0] == 0, "padded content missing from crop"


# ── page-capped stitching: <=3-page segments, linked both directions ───────


def _cap_tbl(page, y0=0, y1=1000, rows=3, tid=None):
    from app.assembly import table_flat_text
    body = "".join(f"<tr><td>p{page}r{i}a</td><td>p{page}r{i}b</td></tr>"
                   for i in range(rows))
    html = f"<table><tr><th>Col1</th><th>Col2</th></tr>{body}</table>"
    return {"table_id": tid or f"d_p{page}_t1", "page": page, "pages": [page],
            "bbox": [100, y0, 900, y1], "caption": None, "html": html,
            "flat_text": table_flat_text(html, None), "crop_path": None}


def _chain(n_pages):
    """n consecutive pages, each fully covered by one table fragment."""
    return [_cap_tbl(p, y0=0, y1=1000) for p in range(1, n_pages + 1)]


def test_three_pages_merge_into_one_segment():
    out = stitch_tables(_chain(3))
    assert len(out) == 1
    assert out[0]["pages"] == [1, 2, 3]
    assert "continues" not in out[0] and "continued_by" not in out[0]


def test_fourth_page_starts_a_linked_segment():
    out = stitch_tables(_chain(4))
    assert len(out) == 2
    seg1, seg2 = out
    assert seg1["pages"] == [1, 2, 3] and seg2["pages"] == [4]
    # Linked both directions.
    assert seg1["continued_by"] == "d_p4_t1"
    assert seg2["continues"] == "d_p1_t1"
    # The new segment keeps header semantics (already repeated here -> once).
    assert seg2["html"].count("<th>Col1</th>") == 1
    assert seg2["flat_text"].startswith("Col1 | Col2")


def test_seven_page_chain_makes_three_segments():
    out = stitch_tables(_chain(7))
    assert [t["pages"] for t in out] == [[1, 2, 3], [4, 5, 6], [7]]
    assert out[0]["continued_by"] == out[1]["table_id"]
    assert out[1]["continues"] == out[0]["table_id"]
    assert out[1]["continued_by"] == out[2]["table_id"]
    assert out[2]["continues"] == out[1]["table_id"]
    assert "continued_by" not in out[2]


def test_segment_without_repeated_header_gets_one_injected():
    from app.assembly import _inject_header_row
    t1 = _cap_tbl(1)
    t2 = {"table_id": "d_p2_t1", "page": 2, "pages": [2],
          "bbox": [100, 0, 900, 1000], "caption": None,
          "html": "<table><tr><td>x</td><td>y</td></tr></table>",
          "flat_text": "x | y", "crop_path": None}
    _inject_header_row(t1, t2)
    assert t2["html"].count("<th>Col1</th>") == 1
    assert t2["flat_text"].startswith("Col1 | Col2")


TWO_ROW_HEAD = ('<tr><th rowspan="2">Part</th><th colspan="2">Flow</th></tr>', "<tr><th>min</th><th>max</th></tr>")


@pytest.mark.parametrize("table", ["<table>{0}{1}{2}</table>", "<table><thead>{0}{1}</thead><tbody>{2}</tbody></table>",
                                   "<table>{0}{1}</table>"])
def test_injected_head_brings_the_rows_that_its_joined_cells_reach(table):
    from app.assembly import _inject_header_row
    t1 = {"html": table.format(*TWO_ROW_HEAD, "<tr><td>P1</td><td>3</td><td>4</td></tr>"), "caption": None}
    t2 = {"html": "<table><tr><td>P9</td><td>7</td><td>8</td></tr></table>", "caption": None}
    _inject_header_row(t1, t2)
    assert t2["html"] == "<table>" + "".join(TWO_ROW_HEAD) + "<tr><td>P9</td><td>7</td><td>8</td></tr></table>"
    assert t2["flat_text"].split("\n") == ["Part | Flow", " | min | max", "P9 | 7 | 8"]


@pytest.mark.parametrize("number", ["2", "3", "99999999"])
def test_injected_head_does_not_reach_into_the_data(number):
    from app.assembly import _inject_header_row
    t1 = {"html": f'<table><tr><th rowspan="{number}">Part</th><th>Qty</th></tr><tr><td>bolt</td><td>4</td></tr></table>',
          "caption": None}
    t2 = {"html": "<table><tr><td>nut</td><td>9</td></tr></table>", "caption": None}
    _inject_header_row(t1, t2)
    assert t2["html"] == "<table><tr><th>Part</th><th>Qty</th></tr><tr><td>nut</td><td>9</td></tr></table>"
    assert "bolt" not in t2["flat_text"]


@pytest.mark.parametrize("cell", ["th", "td"])
def test_repeated_head_is_left_out_when_the_next_page_has_other_space_between_the_cells(cell):
    from app.assembly import _rowappend_html
    head = f"<tr><{cell}>Part</{cell}><{cell}>Qty</{cell}></tr>"
    prev = {"html": f"<table>{head}<tr><td>bolt</td><td>4</td></tr></table>"}
    nxt = {"html": f"<table>\n{head.replace('><', '> <')}\n<tr> <td>nut</td> <td>9</td> </tr></table>"}
    assert table_flat_text(_rowappend_html(prev, nxt), None) == "Part | Qty\nbolt | 4\nnut | 9"


@pytest.mark.parametrize("first, again", [
    ("<td>Legend</td><td></td>", "<td>Legend</td>"),
    ("<td>Legend</td>", "<td>Legend</td><td></td>"),
    ("<th></th><th>at 50 Hz</th><th>at 60 Hz</th>", "<th>at 50 Hz</th><th>at 60 Hz</th>"),
    ("<th>at 50 Hz</th><th>at 60 Hz</th>", "<td></td><td>at 50 Hz</td><td>at 60 Hz</td>"),
])
def test_an_empty_cell_does_not_make_another_head(first, again):
    from app.assembly import _rowappend_html
    prev = {"html": f"<table><tr>{first}</tr><tr><td>bolt</td><td>4</td></tr></table>"}
    nxt = {"html": f"<table><tr>{again}</tr><tr><td>nut</td><td>9</td></tr></table>"}
    assert _rowappend_html(prev, nxt).count("<tr>") == 3


def test_a_value_in_another_column_is_not_a_repeated_head():
    from app.assembly import _rowappend_html
    prev = {"html": "<table><tr><td>1</td><td></td><td>3</td></tr><tr><td>4</td><td>5</td><td>6</td></tr></table>"}
    nxt = {"html": "<table><tr><td>1</td><td>3</td><td></td></tr><tr><td>7</td><td>8</td><td>9</td></tr></table>"}
    assert _rowappend_html(prev, nxt).count("<tr>") == 4


def test_a_row_with_the_same_letters_in_other_cells_is_not_a_repeated_head():
    from app.assembly import _rowappend_html
    prev = {"html": "<table><tr><td>1</td><td>23</td></tr><tr><td>4</td><td>5</td></tr></table>"}
    nxt = {"html": "<table><tr><td>12</td><td>3</td></tr><tr><td>6</td><td>7</td></tr></table>"}
    assert table_flat_text(_rowappend_html(prev, nxt), None) == "1 | 23\n4 | 5\n12 | 3\n6 | 7"


@pytest.mark.parametrize("again", ["<th>Part</th> <th>Qty</th>", "<th></th><th>Part</th><th>Qty</th>"])
def test_a_new_segment_does_not_get_a_head_that_it_has(again):
    from app.assembly import _inject_header_row
    html = f"<table><tr>{again}</tr><tr><td>nut</td><td>9</td></tr></table>"
    nxt = {"html": html, "caption": None}
    _inject_header_row({"html": "<table><tr><th>Part</th><th>Qty</th></tr></table>"}, nxt)
    assert nxt["html"] == html


def test_header_not_duplicated_when_it_is_read_with_another_full_stop():
    from app.assembly import _inject_header_row
    html = "<table><tr><th>Part.</th><th>qty</th></tr><tr><td>nut</td><td>9</td></tr></table>"
    t2 = {"html": html, "caption": None}
    _inject_header_row({"html": "<table><tr><th>Part</th><th>Qty</th></tr><tr><td>bolt</td><td>4</td></tr></table>"}, t2)
    assert t2["html"] == html


def test_injected_head_follows_a_joined_cell_of_its_second_row():
    from app.assembly import _inject_header_row
    head = ('<tr><th rowspan="2">Part</th><th colspan="2">Flow</th></tr>'
            '<tr><th rowspan="2">min</th><th>max</th></tr><tr><th>No.</th><th>l/s</th></tr>')
    t2 = {"html": "<table><tr><td>P9</td><td>7</td><td>8</td></tr></table>", "caption": None}
    _inject_header_row({"html": f"<table>{head}<tr><td>P1</td><td>3</td><td>4</td></tr></table>", "caption": None}, t2)
    assert t2["html"] == f"<table>{head}<tr><td>P9</td><td>7</td><td>8</td></tr></table>"


def test_header_not_duplicated_when_continuation_already_repeats_it():
    from app.assembly import _inject_header_row
    t1 = _cap_tbl(1, rows=3)
    t2 = _cap_tbl(2, rows=3)  # same header already present
    _inject_header_row(t1, t2)
    assert t2["html"].count("<th>Col1</th>") == 1


@pytest.mark.parametrize("last, joined", [
    ("Figure 1: Flow of four pumps", False), ("Fig. 2-3 Flow of four pumps", True), ("Table 4. Costs of the pumps", False),
    ("**Figure A-7** - Flow of four pumps", False), ("Figure A-7: Flow of four pumps", False),
    ("Figure 2.5 shows that the flow of the pumps", True), ("The pumps of the plant", True),
])
def test_text_of_the_next_page_is_not_attached_to_a_caption(last, joined):
    def chunk(page, content):
        return {"chunk_id": f"p{page}_c1", "page": page, "title": "T", "content": content, "keywords": [], "section_type": "body"}
    out = stitch_pages([(1, [chunk(1, last)]), (2, [chunk(2, "goes on with 3 pumps.")])])
    assert (len(out) == 1) is joined
    assert " ".join(c["content"] for c in out) == last + " goes on with 3 pumps."


def test_the_plain_text_keeps_the_text_beside_a_caption():
    from app.structured_pipeline import _beyond_caption, _caption_placeholders
    caption = "Figure 1: Flow of four pumps"
    doc = {"figures": [{"caption": caption}], "tables": [{"caption": "Table 2: Costs"}], "chunks": [
        {"chunk_id": "a", "title": caption, "content": "Pump P-3 had the lowest flow."}, {"chunk_id": "b", "title": "Figure 1", "content": caption},
        {"chunk_id": "c", "title": "Table 2: Costs", "content": "All costs are in dollars."}, {"chunk_id": "d", "title": "End", "content": "Done."}]}
    assert _caption_placeholders(doc) == {"a": "Pump P-3 had the lowest flow.", "b": "", "c": "All costs are in dollars."}
    assert _beyond_caption("figure 1:  Flow of\nfour pumps.", caption) == ""
    assert _beyond_caption("Figure 1: Flow of four pumps 3. Next week", caption) == "3. Next week"
