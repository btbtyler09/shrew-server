"""The answer for a workbook or a CSV: built from the cells, one model call.

All values in this file are made up.
"""

import json

import openpyxl
import pytest

from app import spreadsheet_extract as se
from app.models import PipelineConfig
from app.server import _build_response
from app.structured_pipeline import run_structured_pipeline

SUMMARY = json.dumps({
    "metadata": {"title": "Made-up plan", "authors": [], "organization": "Example Co",
                 "year": None, "doc_type": "report"},
    "summary": "A made-up cost plan.", "semantic_chunks": [], "figures": [], "tables": []})


@pytest.fixture(autouse=True)
def production_contract(monkeypatch):
    monkeypatch.setenv("SHREW_CONTRACT", "v0.6")


class Client:
    model = "shrew-test"

    def __init__(self, text):
        self.text, self.calls = text, []

    def chat_completion(self, messages, **kwargs):
        self.calls.append(messages)
        if isinstance(self.text, Exception):
            raise self.text
        return {"choices": [{"finish_reason": "stop", "message": {"content": self.text}}]}


def _convert(path, tmp_path, client, page_range=None, **kwargs):
    cfg = PipelineConfig(vlm_url="http://unused", vlm_model="shrew-test", page_range=page_range)
    result = run_structured_pipeline(str(path), str(tmp_path / "out"), cfg, client=client, **kwargs)
    return _build_response(result, skip_stage3=False)


@pytest.fixture
def book(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "R&D <plan>"
    ws.append(["Made-up plan"])
    ws.append(["Task", "Owner", "Cost"])
    for i in range(900):
        ws.append([f"Task {i}", f"Team {i % 7}", 1000 + i])
    rates = wb.create_sheet("Rates")
    rates.append(["Grade", "Rate"])
    rates.append(["A", 41.5])
    rates.sheet_state = "hidden"
    wb.create_sheet("Blank")
    path = tmp_path / "plan.xlsx"
    wb.save(path)
    return path


def test_one_model_call_gives_summary_and_metadata(book, tmp_path):
    client = Client(SUMMARY)
    answer = _convert(book, tmp_path, client)
    assert len(client.calls) == 1
    assert answer["summary"] == "A made-up cost plan."
    assert answer["metadata"]["title"] == "Made-up plan"
    assert answer["processing_log"]["doc_summary"]["mode_used"] == "model_extract"


def test_tables_are_linked_pages_of_a_sheet_with_the_heading_on_each(book, tmp_path):
    answer = _convert(book, tmp_path, Client(SUMMARY))
    log = answer["processing_log"]
    parts = [t for t in answer["tables"] if t["caption"] == "Sheet: R&D <plan>"]
    assert len(parts) > 1
    for before, after in zip(parts, parts[1:]):
        assert before["continued_by"] == after["table_id"]
        assert after["continues"] == before["table_id"]
    for part in parts:
        lines = part["flat_text"].split("\n")
        assert lines[:3] == ["Sheet: R&D <plan>", "Made-up plan |  | ", "Task | Owner | Cost"]
        assert "<th>Task</th>" in part["html"]
    # Every data row once, in the order of the sheet.
    rows = [line for p in parts for line in p["flat_text"].split("\n")[3:]]
    assert rows == [f"Task {i} | Team {i % 7} | {1000 + i}" for i in range(900)]
    assert answer["tables"][-1]["caption"] == "Sheet: Rates (hidden)"

    sheets = log["workbook"]["sheets"]
    assert [(s["name"], s["hidden"], s["rows"], s["columns"]) for s in sheets] == [
        ("R&D <plan>", False, 902, 3), ("Rates", True, 2, 2), ("Blank", False, 0, 0)]
    assert sheets[0]["pages"] == [1, len(parts)]
    assert sheets[-1]["pages"] == [log["total_pages"]] * 2


def test_every_page_is_good_and_comes_from_the_cells(book, tmp_path):
    log = _convert(book, tmp_path, Client(SUMMARY))["processing_log"]
    assert log["failed_pages"] == 0 and log["failed_page_numbers"] == []
    assert log["gates"]["fallback_pages"] == 0
    assert log["content_cut"] == []
    assert {(p["ok"], p["source"]) for p in log["pages"]} == {(True, "cells")}


def test_one_chunk_for_each_sheet_and_no_table_in_a_chunk(book, tmp_path):
    answer = _convert(book, tmp_path, Client(SUMMARY))
    texts = [c["content"] for c in answer["semantic_chunks"]]
    assert texts == [
        "Sheet: R&D <plan>. 902 rows and 3 columns with a value. Columns: Task, Owner, Cost.",
        "Sheet: Rates (hidden). 2 rows and 2 columns with a value. Columns: Grade, Rate.",
        "Sheet: Blank. No cell has a value."]


@pytest.mark.parametrize("reply", ["<td>0.00</td>" * 2000, "", ConnectionError("down")])
def test_failed_summary_call_loses_no_cell_and_is_named(book, tmp_path, reply):
    answer = _convert(book, tmp_path, Client(reply))
    assert "Task 899" in answer["markdown"]
    assert answer["summary"] == ("No summary was made. List of the sheets: R&D <plan>: 902 rows; "
                                 "Rates (hidden): 2 rows; Blank: 0 rows.")
    report = answer["processing_log"]["doc_summary"]
    assert report["mode_used"] == "sheet_list" and report["error"]


def test_summary_settings_of_the_request_are_followed(book, tmp_path):
    answer = _convert(book, tmp_path, Client(SUMMARY), summary_mode="off")
    assert answer["summary"] is None
    answer = _convert(book, tmp_path, Client(""), summary_max_chars=200)
    assert len(answer["summary"]) <= 200


def test_page_range_keeps_the_page_numbers(book, tmp_path):
    answer = _convert(book, tmp_path, Client(SUMMARY), page_range=(2, 2))
    assert [t["page"] for t in answer["tables"]] == [2]
    assert answer["processing_log"]["total_pages"] > 2


def test_cut_rows_are_in_the_log_and_in_the_text(book, tmp_path, monkeypatch):
    monkeypatch.setattr(se, "SPREADSHEET_MAX_ROWS", 100)
    answer = _convert(book, tmp_path, Client(SUMMARY))
    assert answer["processing_log"]["content_cut"] == [
        {"sheet": "R&D <plan>", "what": "rows", "kept": 100, "total": 902}]
    note = answer["markdown"].index("only the first 100 of 902 rows are in this text.")
    assert note < answer["markdown"].index("<table>")       # who reads only the start must know it


def test_chart_data_is_a_table_with_the_chart_title(tmp_path):
    from openpyxl.chart import BarChart, Reference
    wb = openpyxl.Workbook()
    ws = wb.active
    for row in (["Month", "Cost"], ["Jan", 11], ["Feb", 12]):
        ws.append(row)
    chart = BarChart()
    chart.title = "Cost by month"
    chart.add_data(Reference(ws, min_col=2, min_row=1, max_row=3), titles_from_data=True)
    ws.add_chart(chart, "E2")
    path = tmp_path / "chart.xlsx"
    wb.save(path)
    table = _convert(path, tmp_path, Client(SUMMARY))["tables"][-1]
    assert table["caption"].startswith("Chart (bar): Cost by month")
    assert table["flat_text"].split("\n")[1:] == ["Cost", "11", "12"]


def test_wide_rows_are_never_split(tmp_path):
    path = tmp_path / "wide.csv"
    rows = [[f"r{r}c{c}-" + "x" * 90 for c in range(200)] for r in range(3)]
    path.write_text("\n".join(",".join(r) for r in rows))
    answer = _convert(path, tmp_path, Client(SUMMARY))
    assert [t["flat_text"] for t in answer["tables"]] == [" | ".join(r) for r in rows]


def test_file_without_any_value_says_so_and_asks_no_model(tmp_path):
    book, table = tmp_path / "blank.xlsx", tmp_path / "blank.csv"
    openpyxl.Workbook().save(book)
    table.write_text("\n , \n")
    for path, text in ((book, "Sheet: Sheet. No cell has a value."), (table, "Table. No cell has a value.")):
        client = Client(SUMMARY)
        assert text in _convert(path, tmp_path, client)["markdown"]
        assert client.calls == []
