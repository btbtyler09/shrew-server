"""A picture that the model names more than once is in the answer one time.

The model can give several figures the same box, each with its own caption. The
answer then had the same picture two to five times, up to 100 MB for one page.
"""
import json
import re

import pytest
from PIL import Image

from app.assembly import assemble_document
from app.page_pictures import same_picture_once
from app.structured_pipeline import _validate_document, build_structured_json, synthesize_markdown
from tests.form_files import form
from tests.test_missing_text import Client, _convert, _reply
from tests.test_set_boxes import words

SHEET = [[100.0, 100.0], [900.0, 100.0], [900.0, 800.0], [100.0, 800.0]]
DETAIL = [[100.0, 820.0], [500.0, 820.0], [500.0, 990.0], [100.0, 990.0]]


def figure(caption, description=None, box=SHEET, **more):
    return {"bbox": box, "caption": caption, "description": description, **more}


def document(tmp_path, *pages, chunks=()):
    hires = {}
    for n in range(1, len(pages) + 1):
        hires[n] = str(tmp_path / f"p{n}.png")
        Image.effect_noise((600, 400), 50 + n).save(hires[n])
    results = [{"page": n, "ok": True, "data": {
        "metadata": {}, "summary": "", "tables": [], "figures": list(figures),
        "semantic_chunks": [{"title": None, "content": text} for text in (chunks if n == 1 else ())]}}
        for n, figures in enumerate(pages, start=1)]
    doc = assemble_document("d", "/f.pdf", "pdf", results, hires_images=hires, crops_dir=str(tmp_path / "crops"))
    same_picture_once(doc)
    _validate_document(doc)
    return build_structured_json(doc, len(pages), "v0.6")["images"], synthesize_markdown(doc)


def links(markdown):
    return [(caption, int(n)) for caption, n in re.findall(r"!\[([^\]]*)\]\(img:(\d+)\)", markdown)]


FIVE = ["North view of the pump", "Plan of the tank farm", "Section through the weir", "Grating at the outlet", "Stairs to the platform"]


def test_five_captions_with_one_box_are_one_picture(tmp_path):
    images, markdown = document(tmp_path, [figure(c, f"It shows {c.lower()}.") for c in FIVE], chunks=FIVE[:2])
    assert len(images) == 1 and images[0]["data"] and images[0]["bbox"] == SHEET
    for caption in FIVE:
        assert caption in images[0]["caption"]
        assert f"It shows {caption.lower()}." in images[0]["description"]
    # Each place in the text that had a picture still has it, with its own caption.
    assert links(markdown) == [(caption, 1) for caption in FIVE]


def test_the_numbers_of_the_other_pictures_agree_in_text_and_list(tmp_path):
    images, markdown = document(tmp_path, [figure("Plan"), figure("Plan of the roof"), figure("Detail of the screw", box=DETAIL)],
                                [figure("Second page")])
    assert [i["index"] for i in images] == [1, 2, 3]
    by_number = {i["index"]: i for i in images}
    assert links(markdown) == [("Plan", 1), ("Plan of the roof", 1), ("Detail of the screw", 2), ("Second page", 3)]
    assert by_number[2]["bbox"] == DETAIL and by_number[3]["page"] == 2


def test_the_same_words_stand_one_time(tmp_path):
    images, markdown = document(tmp_path, [figure(None, "A plan."), figure(None, "A plan."), figure("Arch D", "A plan.")])
    assert (images[0]["caption"], images[0]["description"]) == ("Arch D", "A plan.")
    assert links(markdown) == [("Arch D", 1)]


def test_pictures_without_a_caption_keep_one_place_in_the_text(tmp_path):
    images, markdown = document(tmp_path, [figure(None), figure(None)])
    assert len(images) == 1 and images[0]["caption"] is None and links(markdown) == [("", 1)]


def test_the_same_points_of_the_page_are_the_same_picture(tmp_path):
    """Two boxes that differ by less than a point of the picture give the same bytes."""
    near = [[100.2, 100.2], [900.2, 100.2], [900.2, 800.2], [100.2, 800.2]]
    images, _ = document(tmp_path, [figure("Plan"), figure("Roof", box=near)])
    assert len(images) == 1


@pytest.mark.parametrize("second", [
    figure("Roof", box=[[100.0, 100.0], [900.0, 100.0], [900.0, 790.0], [100.0, 790.0]]),   # nearly the same
    figure("Roof", box=None),
])
def test_other_boxes_stay_as_they_are(tmp_path, second):
    images, _ = document(tmp_path, [figure("Plan"), second])
    assert [i["caption"] for i in images] == ["Plan", "Roof"]


def test_the_same_box_on_another_page_is_another_picture(tmp_path):
    images, _ = document(tmp_path, [figure("Plan")], [figure("Plan")])
    assert [i["page"] for i in images] == [1, 2]


def test_two_different_data_of_a_chart_are_both_kept(tmp_path):
    images, _ = document(tmp_path, [figure("Flow", chart_data="a,1"), figure("Head", chart_data="b,2"), figure("Power")])
    assert [i.get("chart_data") for i in images] == ["a,1", "b,2"]
    assert "Power" in images[0]["caption"]


def test_a_box_too_small_for_a_picture_keeps_each_caption(tmp_path):
    small = [[10.0, 10.0], [60.0, 10.0], [60.0, 60.0], [10.0, 60.0]]
    images, markdown = document(tmp_path, [figure("Screw", box=small), figure("Nut", box=small)])
    assert len(images) == 1 and images[0]["data"] is None
    assert "[Figure: Screw]" in markdown and "[Figure: Nut]" in markdown


def test_the_conversion_sends_such_a_picture_once(tmp_path, monkeypatch):
    monkeypatch.setenv("SHREW_CONTRACT", "v0.6")
    notes = ["Notes for the pump station, made up for a test", "The motor runs at 1450 rpm"]
    (tmp_path / "f.pdf").write_bytes(form((words([(72, 740 - 20 * i, line) for i, line in enumerate(notes)]), [])))
    page = {**json.loads(_reply(notes)), "figures": [figure(c, f"It shows {c.lower()}.") for c in FIVE]}
    answer = _convert(tmp_path / "f.pdf", tmp_path, Client(json.dumps(page)))
    assert len(answer["images"]) == 1 and answer["images"][0]["data"]
    assert links(answer["markdown"]) == [(caption, 1) for caption in FIVE]
    assert answer["processing_log"]["total_figures"] == 1
