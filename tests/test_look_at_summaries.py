"""The look at stored summaries: which one has a value that an old version cut?"""
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "look_at_summaries.py"


def _run(tmp_path, content):
    path = tmp_path / "stored.json"
    path.write_text(content, encoding="utf-8")
    return subprocess.run([sys.executable, str(SCRIPT), str(path)], capture_output=True, text=True, timeout=20)


def _found(tmp_path, summary, text=None):
    result = _run(tmp_path, json.dumps({"id": "a", "summary": summary, **({"text": text} if text else {})}))
    assert result.returncode == 0, result.stderr
    return bool(result.stdout)


@pytest.mark.parametrize("summary, text", [
    ("The rate rose to 53.", "The rate rose to 53.9% in May."),
    ("The cost was $472. 6 billion.", "The cost was $472.6 billion."),
    ("The part is in section 4. The pump runs.", "See section 4.2.1. The pump runs."),
    ("See www. The office is closed.", "See www.example.org for the times. The office is closed."),
    ("It was sold by the U. Department of Examples.", "Sold by the U.S. Department of Examples."),
    ("It was sold by the U. Department of Examples.", "U. S. DEPARTMENT OF EXAMPLES\nPlan U. 5"),
])
def test_a_cut_value_is_found(tmp_path, summary, text):
    assert _found(tmp_path, summary, text)


@pytest.mark.parametrize("summary, text", [
    ("The rate rose to 53.9%.", "The rate rose to 53.9% in May."),
    ("It has 53. The pump runs.", "It has 53 parts and a rate of 53.9%."),
    ("The plan was drawn by R. Example.", "DRAWN BY R. EXAMPLE, U.S. OFFICE"),
    ("The plan was drawn by R. Example.", "Drawn by: Example, R."),
    ("The pump runs. The valve is shut.", "The pump runs. The valve is shut."),
    ("In 2020. 5 pumps were built.", "Built in 2020: 5 pumps."),
])
def test_a_whole_summary_is_not_found(tmp_path, summary, text):
    assert not _found(tmp_path, summary, text)


@pytest.mark.parametrize("summary, found", [
    ("The cost was $472. 6 billion.", True), ("It was sold by the U. Department.", True), ("The rate rose to 53.", False), ("", False), (None, False)])
def test_without_the_text_only_signs_in_the_summary_count(tmp_path, summary, found):
    assert _found(tmp_path, summary) == found


def test_an_answer_of_the_server_and_many_lines(tmp_path):
    bad = {"summary": "The rate rose to 53.", "markdown": "The rate rose to 53.9%."}
    assert "stored.json\t" in _run(tmp_path, json.dumps(bad, indent=1)).stdout
    result = _run(tmp_path, "\n".join(json.dumps({"id": f"doc-{n}", **bad, **({"summary": "Good."} if n == 2 else {})}) for n in (1, 2, 3)))
    assert [line.split("\t")[0] for line in result.stdout.splitlines()] == ["doc-1", "doc-3"]
    assert "2 of 3" in result.stderr


def test_a_long_summary_is_fast(tmp_path):
    start = time.perf_counter()
    _found(tmp_path, "1." * 100_000 + " x" * 50_000, "word 4.5 " * 50_000)
    assert time.perf_counter() - start < 10
