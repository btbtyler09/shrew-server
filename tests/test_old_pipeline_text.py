"""The multi-stage pipeline (pipeline_mode=vlm): picture numbers, repeated text, lost sections."""
import pytest
from PIL import Image

import app.pipeline as pl
from app import structured
from app.vlm_client import VLMClient


def test_picture_numbers_of_a_page_are_changed_once():
    page = "![a](img:0) text ![b](img:1)\n![c](img:2) and (img:7)"
    assert pl.number_images(page, 3, 1) == "![a](img:1) text ![b](img:2)\n![c](img:3) and (img:7)"
    assert pl.number_images(page, 3, 0) == page


@pytest.mark.parametrize("answer,text", [
    ("```markdown\n# A\ntext\n```", "# A\ntext"), ("```\n# A\n```", "# A"), ("```md\n# A", "# A"),
    ("```python\nx = 1\n```\n\nText", "```python\nx = 1\n```\n\nText"),
    ("Text\n\n```python\nx = 1\n```", "Text\n\n```python\nx = 1\n```"),
    ("```python\nx = 1\n```", "```python\nx = 1\n```"),
    ("```\na\n```\ntext\n```\nb\n```", "```\na\n```\ntext\n```\nb\n```"),
    ("```markdown\n# A\n```python\nx\n```\n```", "# A\n```python\nx\n```"),
    ("  plain  ", "plain"),
])
def test_only_a_fence_around_the_whole_answer_is_removed(answer, text):
    assert pl.without_wrapper(answer) == text


LOOP = "| 1 | same row of the form with the same text |\n" * 1200


@pytest.fixture
def page(tmp_path, monkeypatch):
    Image.new("RGB", (100, 100), "white").save(tmp_path / "p.png")
    monkeypatch.setattr(pl, "_METRICS_PATH", tmp_path / "metrics.json")
    monkeypatch.setattr(pl.time, "sleep", lambda s: None)

    def run(answers, metrics=None):
        calls = []

        def answer(*args, timeout=None, **more):
            calls.append(timeout)
            text, seconds = answers[len(calls) - 1]
            if text is None or timeout and seconds > timeout:
                raise pl.VLMTranscriptionError("Read timed out", seconds)
            return text, seconds
        monkeypatch.setattr(pl, "_vlm_transcribe_one_page", answer)
        notes = {}
        config = pl.PipelineConfig(vlm_url="http://unused", vlm_model="m")
        _, text, _, failed = pl._process_one_page(3, tmp_path / "p.png", tmp_path / "p.png", (612, 792), 5, config, None,
                                                  str(tmp_path / "out"), metrics=metrics, notes=notes)
        return text, failed, notes, calls
    return run


def test_a_repeated_text_is_not_confirmed_by_a_second_one(page):
    assert pl._has_repetition_loop(LOOP)
    metrics = pl.PageMetrics()
    text, failed, notes, _ = page([(LOOP, 5), (LOOP[:-3000], 5)], metrics)
    assert notes == {3: "repeated_text"} and len(text) < len(LOOP) and not failed
    assert metrics._session_sizes == []


def test_a_good_second_answer_replaces_repeated_text_at_each_length(page):
    good = "\n".join(f"Row {i} has the value {i * 7} and the note {i * i}" for i in range(2000))
    assert not pl._has_repetition_loop(good) and len(good) > len(LOOP)
    text, _, notes, _ = page([(LOOP, 5), (good, 5)])
    assert text == good and notes == {}


def test_a_page_that_needs_more_time_gets_it_and_the_limit_learns(page):
    metrics = pl.PageMetrics()
    metrics.docs_processed, metrics.max_time_s, metrics.max_chars = 10, 5.0, 3000
    assert metrics.timeout == 30
    text, failed, _, calls = page([("dense", 150)] * 3, metrics)
    assert (text, failed) == ("dense", False) and calls[-1] == pl.PageMetrics.INITIAL_TIMEOUT
    metrics.finish_document()
    assert metrics.timeout == 225


class _Answer(VLMClient):
    def __init__(self, content, reason, reasoning=None):
        super().__init__(base_url="http://unused", model="m")
        self.answer = {"choices": [{"finish_reason": reason, "message": {"content": content, "reasoning": reasoning}}]}

    def chat_completion(self, *args, **more):
        return self.answer


def test_the_reasoning_of_a_cut_answer_is_not_the_answer():
    with pytest.raises(ValueError, match="max_tokens"):
        _Answer(None, "length", "The user wants me to").simple_completion("s", "u")
    with pytest.raises(ValueError, match="repeated"):
        _Answer(None, "repetition", "The user wants me to").simple_completion("s", "u")
    assert _Answer(None, "stop", "42").simple_completion("s", "u") == "42"


def test_an_answer_that_is_cut_is_known():
    client = _Answer("first part", "length")
    assert client.simple_completion("s", "u") == "first part" and client.last_finish_reason == "length"


@pytest.mark.parametrize("reason, note", [("length", "cut_at_max_tokens"), ("repetition", "repeated_text"), ("stop", None)])
def test_a_page_that_is_cut_is_named(tmp_path, monkeypatch, reason, note):
    Image.new("RGB", (10, 10)).save(tmp_path / "p.png")
    monkeypatch.setattr(pl, "VLMClient", lambda **k: _Answer("first part", reason))
    notes = {}
    text, _ = pl._vlm_transcribe_one_page(4, tmp_path / "p.png", 5, pl.PipelineConfig(vlm_url="http://u", vlm_model="m"), notes=notes)
    assert text == "first part" and notes == ({4: note} if note else {})


@pytest.mark.parametrize("chunks,number", [([], 1), ([{"content": "x"}], 1)])
def test_a_section_that_the_model_cannot_divide_stays(monkeypatch, chunks, number):
    def answer(*args):
        if chunks:
            return [dict(c) for c in chunks]
        raise ValueError("no JSON")
    monkeypatch.setattr(structured, "_call_chunk_vlm", answer)
    section = {"content": "<page 4>\n## 4 Limits\nThe limit is 40 bar.\n</page 4>", "token_count": 20}
    found, after, last = structured.chunk_one_section(section, True, None, 7, VLMClient(base_url="http://u", model="m"),
                                                      pipeline=structured.load_chunk_pipeline())
    assert len(found) == number and after == 8 and found[0]["chunk_id"] == "7"
    if not chunks:
        assert found[0]["content"] == "## 4 Limits\nThe limit is 40 bar." and found[0]["title"] is None and last == found[0]["content"]


def test_an_empty_section_gives_no_chunk(monkeypatch):
    monkeypatch.setattr(structured, "_call_chunk_vlm", lambda *a: [])
    assert structured.chunk_one_section({"content": "<page 1>\n\n</page 1>\n"}, True, None, 1, VLMClient(base_url="http://u", model="m"),
                                        pipeline=structured.load_chunk_pipeline())[0] == []


def test_a_second_answer_that_repeats_itself_does_not_replace_a_good_one(page):
    good = "\n".join(f"Row {i} has the value {i * 7} and the note {i * i}" for i in range(4000))
    metrics = pl.PageMetrics()
    metrics.is_outlier = lambda size: size > 50_000
    assert len(good) > 100_000 and pl._has_repetition_loop(LOOP) and len(LOOP) < 0.7 * len(good)
    text, failed, notes, _ = page([(good, 5), (LOOP, 5)], metrics)
    assert text == good and not failed and notes == {}


@pytest.mark.parametrize("frames,said", [(3, False), (5, True)])
def test_a_tiff_that_is_cut_says_so(tmp_path, monkeypatch, frames, said):
    monkeypatch.setenv("IMAGE_MAX_FRAMES", "3")
    monkeypatch.setattr("app.rasterizer.IMAGE_MAX_FRAMES", 3, raising=False)
    monkeypatch.setattr(pl, "create_figure_converter", lambda: None)
    monkeypatch.setattr(pl, "_vlm_transcribe_one_page", lambda page, *a, **k: (f"text of page {page}", 1.0))
    monkeypatch.setattr(pl, "_METRICS_PATH", tmp_path / "metrics.json")
    pages = [Image.new("L", (200, 200), 255 - i) for i in range(frames)]
    pages[0].save(tmp_path / "scan.tif", save_all=True, append_images=pages[1:])
    out = pl.run_pipeline(str(tmp_path / "scan.tif"), str(tmp_path / "out"),
                          pl.PipelineConfig(vlm_url="http://unused", vlm_model="m", skip_stage3=True))
    assert "text of page 3" in out.clean_markdown and "text of page 4" not in out.clean_markdown
    sentence = "Only the first 3 of 5 pages of this file are in this answer."
    assert (sentence in out.clean_markdown) == said
    assert out.processing_log["content_cut"] == ([{"sheet": None, "what": "pages", "kept": 3, "total": 5}] if said else [])
