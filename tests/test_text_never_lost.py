"""Text that the server holds is never lost.

A workbook, a CSV or a text file is read exactly before any model call. When
the model then fails on a block of that text, the block must still be in the
answer, and the answer must name the page.

All values in this file are made up.
"""

import re

import openpyxl
import pytest

from app.models import PipelineConfig
from app.server import _build_response
from app.structured_pipeline import run_structured_pipeline


@pytest.fixture(autouse=True)
def production_contract(monkeypatch):
    monkeypatch.setenv("SHREW_CONTRACT", "v0.6")


class LoopingClient:
    """A model that repeats itself on every call, as on wide number tables."""

    model = "shrew-test"

    def __init__(self):
        self.calls = []

    def chat_completion(self, messages, max_tokens=8192, temperature=0.2,
                        timeout=None, extra_params=None):
        self.calls.append(messages)
        return {"choices": [{"finish_reason": "stop",
                             "message": {"content": "<td>0.00</td>" * 2000}}]}


def _convert(path, tmp_path, client):
    cfg = PipelineConfig(vlm_url="http://unused", vlm_model="shrew-test")
    result = run_structured_pipeline(str(path), str(tmp_path / "out"), cfg, client=client)
    return _build_response(result, skip_stage3=False)


def _amounts(sheet_no, rows, cols):
    """Distinct made-up amounts, so each cell can be looked up on its own."""
    return [[sheet_no * 1_000_000 + r * 1_000 + c + 0.25 for c in range(cols)]
            for r in range(rows)]


@pytest.fixture
def cost_export(tmp_path):
    """A wide cost export: 2 sheets, 60 rows, 26 month columns."""
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    facts = []
    for n, name in enumerate(("Labor", "Material"), start=1):
        ws = wb.create_sheet(name)
        ws.append(["Task"] + [f"Month {m}" for m in range(1, 27)])
        for i, row in enumerate(_amounts(n, 60, 26)):
            ws.append([f"{name} task {i}"] + row)
            facts += [f"{name} task {i}"] + [str(v) for v in row]
    path = tmp_path / "export.xlsx"
    wb.save(path)
    return path, facts


def _missing(facts, text):
    words = set(re.split(r"\s*(?:[|\n]|</?\w[^>]*>)\s*", text))
    return [f for f in facts if f not in words]


def test_workbook_cells_are_all_in_the_markdown_when_the_model_loops(cost_export, tmp_path):
    path, facts = cost_export
    answer = _convert(path, tmp_path, LoopingClient())
    missing = _missing(facts, answer["markdown"])
    assert not missing, f"{len(missing)} of {len(facts)} cells are not in the markdown"


def test_workbook_cells_are_all_in_the_tables_when_the_model_loops(cost_export, tmp_path):
    path, facts = cost_export
    answer = _convert(path, tmp_path, LoopingClient())
    flat = "\n".join(t["flat_text"] for t in answer["tables"])
    missing = _missing(facts, flat)
    assert not missing, f"{len(missing)} of {len(facts)} cells are not in the tables"


def test_csv_cells_are_all_in_the_answer_when_the_model_loops(tmp_path):
    rows = _amounts(3, 200, 12)
    path = tmp_path / "export.csv"
    path.write_text("\n".join([",".join(f"Col {c}" for c in range(12))]
                              + [",".join(map(str, r)) for r in rows]))
    answer = _convert(path, tmp_path, LoopingClient())
    facts = [str(v) for r in rows for v in r]
    missing = _missing(facts, answer["markdown"])
    assert not missing, f"{len(missing)} of {len(facts)} cells are not in the markdown"


@pytest.mark.parametrize("suffix", [".txt", ".md", ".html"])
def test_text_block_is_in_the_answer_when_the_model_loops(tmp_path, suffix):
    lines = [f"Clause {i}: the made-up supplier delivers item {i * 7} on day {i * 3}."
             for i in range(400)]
    path = tmp_path / f"terms{suffix}"
    body = "\n\n".join(lines)
    if suffix == ".html":
        body = "<html><body>" + "".join(f"<p>{line}</p>" for line in lines) + "</body></html>"
    path.write_text(body)
    answer = _convert(path, tmp_path, LoopingClient())
    missing = [line for line in lines if line not in answer["markdown"]]
    assert not missing, f"{len(missing)} of {len(lines)} lines are not in the markdown"
    chunks = "\n".join(c["content"] for c in answer["semantic_chunks"])
    assert not [line for line in lines if line not in chunks]
