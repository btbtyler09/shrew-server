"""Each picture that the model marks is in the answer, also a small one. One that cannot be made is named in the notes."""
import base64
import io
import json

import pytest
from PIL import Image

from app import compose
from tests.form_files import form
from tests.test_missing_text import Client, _convert, _reply
from tests.test_same_picture_once import links
from tests.test_set_boxes import words

LINES = ["The gauge stands beside the pump", "Read it each morning"]


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def figure(place, caption="Gauge", description="A round gauge with one hand."):
    return {"bbox": place, "caption": caption, "description": description}


def converted(tmp_path, monkeypatch, *figures, lines=LINES):
    monkeypatch.setenv("SHREW_CONTRACT", "v0.6")
    (tmp_path / "f.pdf").write_bytes(form((words([(72, 740 - 20 * i, line) for i, line in enumerate(lines)]), [])))
    return _convert(tmp_path / "f.pdf", tmp_path, Client(json.dumps({**json.loads(_reply(lines)), "figures": list(figures)})))


@pytest.mark.parametrize("side", [120, 50, 10])        # 1.4 %, 0.25 % and 0.01 % of the page
def test_a_small_picture_is_in_the_answer(tmp_path, monkeypatch, side):
    answer = converted(tmp_path, monkeypatch, figure(box(100, 100, 100 + side, 100 + side)))
    (one,) = answer["images"]
    assert one["format"] == "png" and one["caption"] == "Gauge"
    width, height = Image.open(io.BytesIO(base64.b64decode(one["data"]))).size
    assert width > 0 and height > width                 # the page is higher than wide
    assert links(answer["markdown"]) == [("Gauge", 1)] and "[Figure:" not in answer["markdown"].replace("![", "")
    assert "pictures_not_made" not in answer["processing_log"]


@pytest.mark.parametrize("place, reason", [
    (box(100, 300, 400, 300), "its box has no area"),
    (box(100, 300, 400, 300.5), "its box has no area"),     # half a thousandth of the page
    (None, "it has no box"),
])
def test_a_picture_that_cannot_be_made_is_in_the_text_and_the_notes(tmp_path, monkeypatch, place, reason):
    answer = converted(tmp_path, monkeypatch, figure(place), figure(box(500, 500, 800, 800), "Pump", "A pump."))
    assert [(i["index"], i["caption"]) for i in answer["images"]] == [(1, "Pump")]
    assert links(answer["markdown"]) == [("Pump", 1)]
    assert "[Figure: Gauge. A round gauge with one hand.]" in answer["markdown"]
    (note,) = answer["processing_log"]["pictures_not_made"]
    assert (note["page"], note["reason"], note["caption"], note["description"]) == (1, reason, "Gauge", "A round gauge with one hand.")


def test_a_box_with_changed_corners_gives_a_picture(tmp_path, monkeypatch):
    answer = converted(tmp_path, monkeypatch, figure(box(400, 100, 100, 300)))
    assert answer["images"][0]["data"]


def test_without_a_caption_and_description_the_note_still_names_it(tmp_path, monkeypatch):
    answer = converted(tmp_path, monkeypatch, figure(box(100, 300, 400, 300), None, None))
    assert answer["images"] == [] and "[Figure: untitled]" in answer["markdown"]
    assert len(answer["processing_log"]["pictures_not_made"]) == 1


def test_its_caption_as_a_line_of_the_page_stays(tmp_path, monkeypatch):
    answer = converted(tmp_path, monkeypatch, figure(box(100, 300, 400, 300), LINES[0]))
    assert all(line in answer["markdown"] for line in LINES)


def test_the_page_alone_is_composed_in_the_same_way():
    page = {**json.loads(_reply(LINES)), "figures": [figure(box(100, 100, 150, 150)), figure(box(100, 300, 400, 300), "Pump", "A pump.")]}
    text = compose.compose_markdown(page)
    assert links(text) == [("Gauge", 1)] and "[Figure: Pump. A pump.]" in text


def test_a_drawing_whose_only_picture_has_no_box_keeps_the_picture_of_the_page(tmp_path, monkeypatch):
    monkeypatch.setenv("SHREW_CONTRACT", "v0.6")
    (tmp_path / "f.pdf").write_bytes(form((words([(72, 740, LINES[0])]), [])).replace(b"/MediaBox [0 0 612 792]", b"/MediaBox [0 0 1728 1224]"))
    answer = _convert(tmp_path / "f.pdf", tmp_path, Client(json.dumps({**json.loads(_reply(LINES[:1])), "figures": [figure(None)]})))
    (whole,) = answer["images"]
    assert whole["index"] == 1 and whole["data"] and whole["bbox"][2] == [1000.0, 1000.0]
    assert "](img:1)" in answer["markdown"] and "[Figure: Gauge. A round gauge with one hand.]" in answer["markdown"]
    assert len(answer["processing_log"]["pictures_not_made"]) == 1
