"""Where the title of each chunk comes from. All names are made up."""
import json

import pytest

from app import titles
from tests.test_missing_text import BODY, Client, TextClient, _convert, _pdf, _reply, _text_file, production_contract  # noqa: F401


def words(*lines):
    return [w for line in lines for w in titles._words(line)]


@pytest.mark.parametrize("title, page, source", [
    ("Parts and prices", ["3 Parts and Prices", "The pump has 5 bolts."], "document"),
    ("**Parts and prices**", ["PARTS AND PRICES"], "document"),
    ("Parts and their prices", ["3 Parts and", "their prices"], "document"),            # over two lines
    ("Purchase Order Header and Project Details", ["Purchase Order PO-1", "Project Details"], "model"),
    ("Maintenance of the pmup", ["Maintenance of the pump"], "model"),                  # two letters: not surely a reading error
    ("Maintenance of the pumq", ["Maintenance of the pump"], "document"),
    ("Pump 5", ["Pump 6"], "model"),
    ("Order 7788 of May", ["Order 7789 of May"], "model"),                              # a number is never "nearly the same"
    ("Summary report", ["S ummary report"], "document"),
])
def test_a_title_is_from_the_document_only_when_the_page_has_its_words(title, page, source):
    assert titles.source_of(title, words(*page)) == source


def convert(tmp_path, title, pdf=True, scan=False):
    answer = json.loads(_reply(BODY))
    answer["semantic_chunks"][0]["title"] = title
    client = (Client if pdf else TextClient)(json.dumps(answer))
    lines = [] if scan else ["Work on the valve", *BODY]
    path = _pdf(tmp_path / "a.pdf", [lines], footer=not scan) if pdf else _text_file(tmp_path, lines)
    return _convert(path, tmp_path, client)


@pytest.mark.parametrize("title, pdf, source", [
    ("Work on the valve", True, "document"), ("Valve Procedures and Roles", True, "model"),
    ("Work on the valve", False, "document"), ("Valve Procedures and Roles", False, "model")])
def test_the_answer_names_the_titles_that_the_model_made(tmp_path, title, pdf, source):
    result = convert(tmp_path, title, pdf)
    # In a text file, a line before the part with this title is a chunk of its own, without a title.
    assert [c["title_source"] for c in result["semantic_chunks"] if c["title"] == title] == [source]
    assert f"## {title}" in result["markdown"]                      # the markdown stays as it is
    assert result["processing_log"]["titles"] == {
        "not_in_document": [{"page": 1, "title": title}] if source == "model" else [], "not_checked_pages": []}


def test_a_page_without_text_is_not_checked(tmp_path):
    result = convert(tmp_path, "Work on the valve", scan=True)
    assert result["semantic_chunks"][0]["title_source"] == "not_checked"
    assert result["processing_log"]["titles"] == {"not_in_document": [], "not_checked_pages": [1]}


def test_when_the_text_check_is_off_nothing_counts_as_checked(tmp_path, monkeypatch):
    monkeypatch.setenv("SHREW_MISSING_TEXT", "0")
    result = convert(tmp_path, "Work on the valve")
    assert result["semantic_chunks"][0]["title_source"] == "not_checked"


def test_a_chunk_that_the_server_adds_says_so(tmp_path):
    lost = "The test pressure of the valve is 7.5 bar on 14 May."
    result = _convert(_pdf(tmp_path / "a.pdf", [[*BODY[:3], lost, *BODY[3:]]]), tmp_path, Client(_reply(BODY)))
    assert result["semantic_chunks"][-1]["title_source"] == "added"
