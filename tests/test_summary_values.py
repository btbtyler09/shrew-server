"""A value in a summary that the document does not have: the page is asked again, and no sentence is thrown away."""
import json
import threading

import pytest
from PIL import Image

from app import summary_values as sv
from app.models import PipelineConfig
from app.structured_page import DecodePolicy
from app.structured_pipeline import run_structured_pipeline

TEXT = ("The pump station has two pumps. More than 94 million tons were moved, about 35 percent of 268 million tons. "
        "Contract 77123456REM000021 was signed in 1991.")
WRONG = "The report says that 94% of the 268 million tons were moved."
RIGHT = "The report says that about 35 percent of the 268 million tons were moved."


@pytest.mark.parametrize("summary, missing", [
    (WRONG, ["94%"]),
    (RIGHT, []),
    ("Contract 777123456REM000021 was signed.", ["777123456REM000021"]),
    ("The report covers the period from 1991 to 1992.", ["1992"]),
    ("The report has no value.", []),
])
def test_a_value_that_the_page_does_not_have_is_found(summary, missing):
    assert [v.replace("from ", "") for v in sv.not_found(summary, TEXT, lambda: TEXT)] == missing


def test_the_whole_document_is_read_only_for_what_the_page_does_not_have():
    def document():
        pytest.fail("the document was read")
    assert sv.not_found(RIGHT, TEXT, document) == []
    assert sv.not_found("It costs $4,250.", TEXT, lambda: TEXT + "\nTotal: $4,250") == []
    assert sv.not_found("It costs $4,250.", TEXT, lambda: TEXT) == ["$4,250"]


def test_a_fault_of_the_check_and_a_huge_document_give_no_alarm(monkeypatch):
    assert sv.not_found(WRONG, TEXT, lambda: "x " * sv.MOST_CHARS) == []
    monkeypatch.setattr(sv, "check_summary", lambda *a: 1 / 0)
    assert sv.not_found(WRONG, TEXT, lambda: TEXT) == []


class Client:
    """Streams one answer for each call. ``again``: the answers for a page that is asked again."""
    model = "m"

    def __init__(self, summaries, again=(), text=TEXT):
        self.pages, self.again, self.text = list(summaries), list(again), text
        self.new, self.lock = [], threading.Lock()

    def chat_completion_stream(self, messages, *, on_delta=None, max_tokens=None, extra_params=None, **more):
        with self.lock:
            again = max_tokens == sv.MOST_TOKENS
            reply = (self.again if again else self.pages).pop(0)
            if again:
                self.new.append(extra_params)
        if isinstance(reply, Exception):
            raise reply
        answer, end = reply if isinstance(reply, tuple) else (json.dumps({
            "metadata": {"title": None, "authors": [], "organization": None, "year": None, "doc_type": "report"}, "summary": reply,
            "semantic_chunks": [{"chunk_id": "1", "title": None, "content": self.text, "keywords": [], "section_type": "body"}],
            "figures": [], "tables": []}), "stop")
        sent = ""
        for at in range(0, len(answer), 9):
            sent += answer[at:at + 9]
            if on_delta and (stopped := on_delta(answer[at:at + 9], sent)):
                end = stopped
                break
        return {"choices": [{"message": {"content": sent}, "finish_reason": end}], "usage": None}


def _run(tmp_path, client, pages=1, **more):
    images = [Image.new("RGB", (850, 1100), "white") for _ in range(pages)]
    images[0].save(tmp_path / "a.pdf", save_all=True, append_images=images[1:])
    result = run_structured_pipeline(str(tmp_path / "a.pdf"), str(tmp_path / "out"), PipelineConfig(vlm_url="http://u", vlm_model="m", vlm_concurrency=1),
                                     client=client, decode=DecodePolicy(contract="v0.6", figure_check=False, heading_fix=False), **more)
    return result.structured_json, result.processing_log["doc_summary"], result.clean_markdown


def test_no_alarm_no_call(tmp_path):
    client = Client([RIGHT, "The second page has a drawing."])
    answer, log, _ = _run(tmp_path, client, 2)
    assert RIGHT in answer["summary"] and not client.new and "values_not_found" not in log and "pages_asked_again" not in log


@pytest.mark.parametrize("pages", [1, 2])
def test_the_first_new_summary_without_an_alarm_takes_the_place(tmp_path, pages):
    client = Client([WRONG, "The second page has a drawing."][:pages], again=["It says 81% were moved.", RIGHT])
    answer, log, _ = _run(tmp_path, client, pages)
    assert RIGHT in answer["summary"] and "94%" not in answer["summary"] and "81%" not in answer["summary"]
    assert log["pages_asked_again"] == [1] and "values_not_found" not in log
    assert len(client.new) == 2 and client.new[0]["seed"] != client.new[1]["seed"]


def test_without_a_clean_summary_the_old_one_stays_and_its_value_is_named(tmp_path):
    client = Client([WRONG], again=[WRONG, "It says 81% were moved."])
    answer, log, markdown = _run(tmp_path, client)
    assert answer["summary"] == WRONG and log["values_not_found"] == ["94%"] and len(client.new) == 2
    assert "not_found" not in markdown and "94%" not in markdown


@pytest.mark.parametrize("bad, calls", [
    (ConnectionError("away"), 1),                                                       # no second call to a server that is away
    (('{"metadata": {}, "summary": "The report says that', "length"), 2),
    (('{"metadata": {}, "summary": "The report says that', "repetition"), 2),
    (('{"metadata": {}, "summary": null, "semantic_chunks": []}', "stop"), 2),
])
def test_a_failed_or_cut_answer_is_never_used(tmp_path, bad, calls):
    client = Client([WRONG], again=[bad, bad])
    answer, log, _ = _run(tmp_path, client)
    assert answer["summary"] == WRONG and log["values_not_found"] == ["94%"] and 2 - len(client.again) == calls


def test_a_cancelled_document_asks_nothing(tmp_path):
    client = Client([WRONG], again=[RIGHT])
    pages = [{"page": 1, "ok": True, "page_summary": WRONG}]
    doc = {"pages": pages, "doc_summary": WRONG}
    log = sv.apply(doc, lambda: {"status": "single_page"}, lambda *a: pytest.fail("asked"), lambda page: TEXT, lambda: TEXT, lambda: True)
    assert log["values_not_found"] == ["94%"] and doc["doc_summary"] == WRONG and not client.new


def test_a_summary_that_a_model_wrote_from_all_pages_is_only_looked_at():
    doc = {"pages": [{"page": 1, "ok": True, "page_summary": "A."}, {"page": 2, "ok": True, "page_summary": "B."}], "doc_summary": WRONG}
    composed = []
    log = sv.apply(doc, lambda: composed.append(1) or {"status": "ok", "mode_used": "model"}, lambda *a: pytest.fail("asked"), lambda page: "", lambda: TEXT)
    assert log["values_not_found"] == ["94%"] and composed == [1]


def test_a_text_file_is_asked_with_its_own_text(tmp_path):
    (tmp_path / "a.txt").write_text(TEXT)
    client = Client([WRONG], again=[RIGHT])
    result = run_structured_pipeline(str(tmp_path / "a.txt"), str(tmp_path / "out"), PipelineConfig(vlm_url="http://u", vlm_model="m"), client=client,
                                     decode=DecodePolicy(contract="v0.6", figure_check=False, heading_fix=False))
    assert result.structured_json["summary"] == RIGHT and len(client.new) == 1


def _table(rows, caption="", heads=("State", "Fresh", "Total"), above=""):
    """A table like one that goes over a whole page: the total is far below its heading."""
    body = [(f"Place {n}", f"{n * 3},100", f"{n * 7},300") for n in range(1, 56)] + rows
    return (f"{above}\n\n<table>\n" + f"<caption>{caption}</caption>\n" * bool(caption) + "<thead>\n<tr>\n" + "".join(f"<th>{h}</th>\n" for h in heads)
            + "</tr>\n</thead>\n<tbody>\n" + "".join("<tr>\n" + "".join(f"<td>{c}</td>\n" for c in row) + "</tr>\n" for row in body) + "</tbody>\n</table>\n")


WATER = "Table 4. Water that was taken, 2031, in million gallons per day."


@pytest.mark.parametrize("summary, text", [
    ("The total is 871,300 million gallons.", _table([("TOTAL", "640,900", "871,300")], WATER)),
    ("The total is 871,300 million gallons.", _table([("TOTAL", "640,900", "871,300")], above=WATER)),
    ("The total is 844,000 thousand acre-feet.", _table([("TOTAL", "640,900", "844,000")], "Table 3. Water, in thousand acre-feet per year.")),
    ("The need is $818,211.4 million.", _table([("Total", "$132,117.9", "$818,211.4")], "Table 2. The need, in millions of dollars.")),
    ("The total is 871,300 million gallons.", _table([("TOTAL", "640,900", "871,300")], heads=("State", "Fresh", "Total, million gallons per day"))),
    ("The total is 871,300 million gallons.", _table([("Million gallons per day, all places", "640,900", "871,300")])),
])
def test_the_unit_in_the_heading_of_a_long_table_counts(summary, text):
    assert sv.not_found(summary, text, lambda: text) == []


@pytest.mark.parametrize("summary, text, value", [
    ("The total is 871,300 million cubic feet.", _table([("TOTAL", "640,900", "871,300")], "Table 4. Water that was taken, 2031."), "871,300 million cubic feet"),
    ("The total is 871,300 million gallons.", _table([], WATER) + "\nThe roads were repaired.\n" + _table([("TOTAL", "640,900", "871,300")], "Table 5. Roads."),
     "871,300 million gallons"),
    ("It says that 94% were moved.", _table([("TOTAL", "268 million tons", "94 million tons")], "Table 6. What was moved, in percent."), "94%"),
    ("The total is 871,300 million gallons.", _table([("TOTAL", "640,900", "871,300")], WATER, heads=("State", "Fresh", "Cost in dollars")), "871,300 million gallons"),
    ("The total is 871,300 million gallons.", _table([("TOTAL", "640,900", "871,300")], above="The city used a million gallons."), "871,300 million gallons"),
    ("The total is 871,300 million gallons.", _table([("TOTAL", "640,900", "1,871,300")], WATER), "871,300 million gallons"),
])
def test_a_unit_that_the_table_does_not_have_stays_an_alarm(summary, text, value):
    assert sv.not_found(summary, text, lambda: text) == [value]


def test_the_number_of_an_exhibit_with_a_point_is_a_label():
    page = "## Exhibit 4.8: What the new pipes are made of"
    assert sv.not_found("It shows Exhibit 4.8, the new pipes.", page, lambda: page) == []
    assert sv.not_found("It shows Exhibit 4.9, the new pipes.", page, lambda: page) == ["Exhibit 4.9"]
