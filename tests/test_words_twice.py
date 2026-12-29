"""A line that has the same words twice, and an answer that has them once: a column of the table is lost."""
import time

import pytest

from app import coverage
from tests.test_missing_text import Client, _convert, _reply

MONTHS = "Jun Jul Aug Sep Oct Nov Dec Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec Jan Feb Mar Apr"


def head(text):
    return "<table><tr>" + "".join(f"<th>{word}</th>" for word in text.split()) + "</tr></table>"


def named(line, answer):
    lines = [{"text": line, "kind": "body"}]
    return [entry for found in coverage.check_page(lines, {"tables": [{"html": answer}]} if answer.startswith("<table") else
                                                   {"semantic_chunks": [{"content": answer}]}).lines for entry in found.get("numbers", [])]


def twice(text):
    return {"file": f"{text} (2 times)", "answer": f"{text} (1 time)"}


def test_the_heads_that_are_lost_are_named():
    assert named(MONTHS, head(MONTHS)) == []
    assert named(MONTHS, head(MONTHS.removesuffix(" Jan Feb Mar Apr") + " Apr")) == [twice("Jan Feb Mar")]
    assert named(MONTHS, head(MONTHS.removesuffix(" Apr"))) == [twice("Apr")]


@pytest.mark.parametrize("line, answer, entry", [
    # The same words in another place of the page do not hide the loss.
    ("Item Min Max Unit Item Min Max Unit", "The Max of each pump stands in the list that the works manager keeps in the office.\n\nItem Min Max Unit Item Min Unit", twice("Max")),
    ("Mo Tu We Mo Tu We Mo Tu We", "Mo Tu We Mo Tu We", {"file": "Mo Tu We (3 times)", "answer": "Mo Tu We (2 times)"}),
])
def test_what_is_named(line, answer, entry):
    assert named(line, answer) == [entry]


@pytest.mark.parametrize("line, answer, entry", [
    ("Pump 0.0 1.2 0.0 0.0", "Pump 0.0 1.2 0.0", {"file": "0.0 (3 times)", "answer": "0.0 (2 times)"}),
    ("Price 1,250 and 1,250 net", "Price 1,250 and net", twice("1,250")),
    ("Bolt 12-3 or 12-3 long", "Bolt 12-3 or long", twice("12-3")),
])
def test_a_number_is_named_as_it_is_printed(line, answer, entry):
    assert coverage.PageIndex(answer).fewer_times(line) == [entry]


@pytest.mark.parametrize("line, answer", [
    ("Price 1,250 and 1,250 net", "Price 1250 and 1,250 net"), ("Bolt 12-3 or 12-3 long", "Bolt 12\u20133 or 12-3 long"),
    ("Price 1,250 and 1,250 net", "Price 1 250 and 1 250 net")])
def test_the_same_number_in_another_form_is_not_named(line, answer):
    assert coverage.PageIndex(answer).fewer_times(line) == []


def test_a_very_large_page_ends_in_a_short_time_and_says_so(caplog):
    """5,000 lines with a word twice, and an answer of 60,000 words."""
    lines = [f"Row {i} Min Max Unit{i} Min Max" for i in range(5000)]
    index = coverage.PageIndex("\n".join(f"Row {i} Min Max Unit{i} Min and more words of the page" for i in range(5000)))
    start = time.monotonic()
    with caplog.at_level("INFO"):
        found = [index.fewer_times(line) for line in lines]
    assert time.monotonic() - start < 12
    assert found[0] and found[-1] == [] and len([r for r in caplog.records if "very large" in r.message]) == 1


def test_a_number_that_is_lost_from_a_row_is_named_with_its_line():
    line = "Rate 1.5 2.5 3.5 5.0 5.0 5.0 7.2"
    page = coverage.check_page([{"text": line, "kind": "body"}], {"semantic_chunks": [{"content": "Rate 1.5 2.5 3.5 5.0 5.0 7.2"}]})
    assert [found["text"] for found in page.lines] == [line]


@pytest.mark.parametrize("line, answer", [
    ("by conv3 1, conv4 1, and conv5 1", "by conv3_1, conv4_1, and conv5_1"),           # "1" is a part of the word before it
    ("the pump and the valve and the tank", "**the pump** and the valve <br> and the tank"),
    ("Yes No Yes No", "| Yes | No |\n|---|---|\n| Yes | No |"),
    ("a <b> and a <b> tag", "a <b> and a <b> tag"),
    ("sub task and sub task", "sub-task and subtask"),
])
def test_the_same_words_in_another_form_are_not_named(line, answer):
    assert named(line, answer) == []


def test_a_line_with_very_many_words_ends_in_a_short_time():
    line = " ".join(f"w{i} w{i}" for i in range(4500))
    assert len(named(line, " ".join(f"w{i}" for i in range(4500)) + " " + line[:40000])) <= 100


def test_the_answer_of_the_server_names_it_and_adds_nothing(tmp_path):
    from tests.form_files import FONT, _pdf
    text = f"BT /F1 9 Tf 40 700 Td (Work plan of the pump station with the months of two years) Tj 0 -20 Td ({MONTHS}) Tj ET"
    (tmp_path / "a.pdf").write_bytes(_pdf([
        "<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [4 0 R] /Count 1 >>", FONT,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>", ("", text.encode())]))
    said = ["Work plan of the pump station with the months of two years", MONTHS.removesuffix(" Jan Feb Mar Apr") + " Apr"]
    answer = _convert(tmp_path / "a.pdf", tmp_path, Client(_reply(said)))
    assert answer["processing_log"]["missing_text"] == [{"page": 1, "text": MONTHS, "added": False, "numbers": [twice("Jan Feb Mar")]}]
    assert coverage.ADDED_TITLE not in answer["markdown"]
