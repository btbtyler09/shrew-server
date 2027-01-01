"""Each picture that the model marks is in the answer, also a small one. One that cannot be made is named in the notes."""
import base64
import io
import json

import pytest
from PIL import Image

from app import compose
from tests.form_files import form
from tests.test_empty_answers import Client, _convert, _reply
from tests.test_same_picture_once import links
from tests.test_empty_answers import words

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


def assert_not_made(answer, reason):
    assert [(i["index"], i["caption"]) for i in answer["images"]] == [(1, "Pump")]
    assert links(answer["markdown"]) == [("Pump", 1)]
    assert "[Figure: Gauge. A round gauge with one hand.]" in answer["markdown"]
    (note,) = answer["processing_log"]["pictures_not_made"]
    assert (note["page"], note["reason"], note["caption"], note["description"]) == (1, reason, "Gauge", "A round gauge with one hand.")


@pytest.mark.parametrize("place", [box(100, 300, 400, 300), box(100, 300, 400, 300.5)])
def test_a_picture_with_a_box_that_has_no_area_is_in_the_text_and_the_notes(tmp_path, monkeypatch, place):
    answer = converted(tmp_path, monkeypatch, figure(place), figure(box(500, 500, 800, 800), "Pump", "A pump."))
    assert_not_made(answer, "its box has no area")


def test_a_picture_without_a_box_is_in_the_text_and_the_notes(tmp_path, monkeypatch):
    answer = converted(tmp_path, monkeypatch, figure(None), figure(box(500, 500, 800, 800), "Pump", "A pump."))
    assert_not_made(answer, "it has no box")


def test_a_picture_with_area_but_a_failed_cut_is_in_the_text_and_the_notes(tmp_path, monkeypatch):
    from app import assembly

    place = box(100, 100, 300, 300)
    real_cut = assembly.crop_bbox

    def cut(image, bbox, **kwargs):
        return None if bbox == place else real_cut(image, bbox, **kwargs)

    monkeypatch.setattr(assembly, "crop_bbox", cut)
    answer = converted(tmp_path, monkeypatch, figure(place), figure(box(500, 500, 800, 800), "Pump", "A pump."))
    assert_not_made(answer, "the picture could not be cut out of the page")


def test_a_disk_error_when_a_picture_is_saved_is_not_hidden(tmp_path, monkeypatch):
    from app import assembly

    place = box(100, 100, 300, 300)
    real_cut = assembly.crop_bbox

    class FullDisk:
        def save(self, path):
            raise OSError(28, "No space left on device")

    def cut(image, bbox, **kwargs):
        return FullDisk() if bbox == place else real_cut(image, bbox, **kwargs)

    monkeypatch.setattr(assembly, "crop_bbox", cut)
    with pytest.raises(OSError, match="No space left"):
        converted(tmp_path, monkeypatch, figure(place))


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
