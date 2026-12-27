"""Faults of the second review: each was seen on the code before."""
import pytest


def _page(n, chunks, figures=(), tables=()):
    return {"page": n, "ok": True, "data": {"metadata": {}, "summary": "", "figures": list(figures), "tables": list(tables), "semantic_chunks": [
        {"title": None, "keywords": [], "section_type": "other", **c} for c in chunks]}}


@pytest.mark.parametrize("title,table,body,whole", [
    ("Test", "component", "", True), ("Component", "", "", True), ("Test", "", " Each component is new.", True), ("Test", "", "", False)])
def test_a_cut_word_is_joined_and_never_lost(title, table, body, whole):
    import copy
    from app import assembly, last_look
    tables = [{"caption": "", "html": f"<table><tr><td>{table}</td><td>4</td></tr></table>", "bbox": [100, 300, 900, 500]}] if table else []
    pages = [_page(1, [{"title": title, "content": "Before the test starts we look at the main compo-"}]),
             _page(2, [{"content": "nent is tested." + body}], tables=tables)]
    doc = assembly.assemble_document("d", "f.pdf", "s", copy.deepcopy(pages), None)
    assert ("main component is tested" if whole else "main compo-nent is tested") in doc["chunks"][0]["content"]
    assert last_look.lost(copy.deepcopy(pages), doc) == []


def test_a_hyphen_that_stays_is_not_lost_when_the_word_comes_in_later():
    from app import assembly, last_look
    pages = [_page(1, [{"content": "We look at the main compo-"}]), _page(2, [{"content": "nent is tested."}])]
    doc = assembly.assemble_document("d", "f.pdf", "s", pages, None)
    doc["chunks"].append({"chunk_id": "x", "title": None, "content": "Each component is new.", "page": 2, "pages": [2], "keywords": [], "section_type": "other"})
    assert last_look.lost(pages, doc) == []


def test_the_answer_names_the_unsure_pages():
    from app import server
    from app.pipeline import PipelineResult
    named = [{"page": 3, "reason": "repeated_text"}]
    result = PipelineResult(clean_markdown="x", structured_json={}, processing_log={"unsure_pages": named})
    assert server._build_response(result, True)["processing_log"]["unsure_pages"] == named
