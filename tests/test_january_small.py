"""Charts, transparent pictures, and the overlap of two sections."""
import pytest
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from PIL import Image

from app import rasterizer as ra
from app import spreadsheet_extract as se
from app import structured
import app.pipeline as pl


def _chart_book(last_row, note_row=20000):
    book = Workbook()
    sheet = book.active
    sheet.title = "Sheet1"
    for row in range(1, last_row + 1):
        sheet.cell(row=row, column=1, value=row)
    sheet.cell(row=note_row, column=1, value="outside the chart")
    chart = BarChart()
    chart.add_data(Reference(sheet, min_col=1, min_row=1, max_row=15000))
    sheet.add_chart(chart, "C1")
    return book


def test_chart_ignores_values_outside_its_range(tmp_path, monkeypatch):
    monkeypatch.setattr(se, "SPREADSHEET_MAX_ROWS", 100)
    path = tmp_path / "chart.xlsx"
    _chart_book(50).save(path)
    sheet = se.read_workbook(str(path), str(tmp_path))[0]
    assert [cut for cut in sheet.cut if cut["what"] == "chart_points"] == []


def test_chart_still_reports_values_inside_its_range(tmp_path, monkeypatch):
    monkeypatch.setattr(se, "SPREADSHEET_MAX_ROWS", 5)
    path = tmp_path / "chart.xlsx"
    _chart_book(8).save(path)
    sheet = se.read_workbook(str(path), str(tmp_path))[0]
    assert {"what": "chart_points", "kept": 5, "total": 8} in sheet.cut


@pytest.mark.parametrize("values", [(0, 90, 180), (250, 251, 255), (10, 255, 240)])
@pytest.mark.parametrize("mode", ["1", "L"])
def test_a_large_grey_picture_with_transparency_stays_grey_and_looks_the_same(tmp_path, monkeypatch, mode, values):
    """Three colours and a mask need nine bytes for each point, before the picture is made smaller."""
    picture = Image.new("L", (300, 90))
    for i, value in enumerate(values):
        picture.paste(value, (100 * i, 0, 100 * i + 100, 90))
    picture = picture.convert(mode, dither=0) if mode == "1" else picture
    for clear in {0, 255} if mode == "1" else set(values):
        picture.save(tmp_path / "a.png", transparency=clear)
        with Image.open(tmp_path / "a.png") as source:
            assert "transparency" in source.info
            before = ra._on_paper(source)
            assert ra._grey_on_paper(source).mode == "L"
            assert ra._grey_on_paper(source).convert("RGB").tobytes() == before.tobytes(), (mode, clear)
            monkeypatch.setattr(ra, "MAX_IMAGE_DIM", 100)
            monkeypatch.setattr(ra, "_on_paper", None)
            assert ra._smaller_picture(source).size == (100, 30)
        monkeypatch.undo()


class _BrokenClient:
    model = "made-up-model"

    def simple_completion(self, *args, **kwargs):
        raise ValueError("the model is unavailable")


def _section_text():
    return "\n\n".join(letter * 400 for letter in "abcd")


def _failing_section_chunks(monkeypatch, streaming=False):
    if streaming:
        monkeypatch.setattr(pl, "_approx_tokens", lambda text: len(text))
        sectioner = pl._StreamingSectioner(max_tokens=1500, overlap_tokens=1000)
        sections = sectioner.add_text(_section_text()) + sectioner.flush()
    else:
        monkeypatch.setattr(structured, "_approx_tokens", lambda text: len(text))
        sections = structured._section_document(
            _section_text(), max_tokens=1500, overlap_tokens=1000)
    assert len(sections) == 2
    chunks = []
    last = None
    next_id = 1
    for index, section in enumerate(sections):
        found, next_id, last = structured.chunk_one_section(
            section,
            is_first=index == 0,
            last_chunk_content=last,
            next_chunk_id=next_id,
            vlm_client=_BrokenClient(),
            pipeline=structured.load_chunk_pipeline(),
        )
        chunks.extend(found)
    return chunks


def test_failed_model_calls_do_not_repeat_section_overlap(monkeypatch):
    chunks = _failing_section_chunks(monkeypatch)
    assert len(chunks) == 2
    assert chunks[0]["content"] == "a" * 400 + "\n\n" + "b" * 400 + "\n\n" + "c" * 400
    assert chunks[1]["content"] == "d" * 400


def test_streaming_failed_model_calls_do_not_repeat_section_overlap(monkeypatch):
    chunks = _failing_section_chunks(monkeypatch, streaming=True)
    assert len(chunks) == 2
    assert chunks[1]["content"] == "d" * 400


def test_an_overlap_that_is_not_an_exact_prefix_does_not_lose_text(monkeypatch):
    monkeypatch.setattr(structured, "_approx_tokens", lambda text: len(text))
    sections = structured._section_document(
        _section_text(), max_tokens=1500, overlap_tokens=1000)
    sections[1]["content"] = "new unique text"
    chunks, _, _ = structured.chunk_one_section(
        sections[1], False, sections[0]["content"], 2, _BrokenClient(),
        pipeline=structured.load_chunk_pipeline())
    assert chunks[0]["content"] == "new unique text"
