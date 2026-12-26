"""The multi-stage pipeline (pipeline_mode=vlm)."""
import app.pipeline as pl


def test_picture_numbers_of_a_page_are_changed_once():
    page = "![a](img:0) text ![b](img:1)\n![c](img:2) and (img:7)"
    assert pl.number_images(page, 3, 1) == "![a](img:1) text ![b](img:2)\n![c](img:3) and (img:7)"
    assert pl.number_images(page, 3, 0) == page
