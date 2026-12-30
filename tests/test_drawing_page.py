"""A page that is a drawing has one picture of the whole page, with its number and the data of its title block."""
import json

import pytest
from PIL import Image

from app import drawing_page
from tests.form_files import form
from tests.test_missing_text import Client, _convert, _reply
from tests.test_same_picture_once import links
from tests.test_set_boxes import words

SHEET, LETTER, TABLOID = (2592, 1728), (612, 792), (792, 1224)
VIEW = {"figure_id": "f1", "page": 1, "bbox": [[100, 100], [400, 100], [400, 500], [100, 500]], "caption": "SECTION A", "description": "A section of the weir.", "crop_path": "x.png"}
PHOTO = {**VIEW, "caption": "Photo of the gate", "description": "A photograph."}
RUNNING = "The council met on Tuesday to speak about the new bridge over the river, and many people of the town came to hear what the engineer had to say about it. "
BLOCK = ["Client: TOWN OF EXAMPLE", "Project: NEW WEIR AT MILL CREEK", "Drawn: AB", "Checked: CD", "Project No. 4711", "Title: PLAN AND SECTIONS", "Sheet No. C-07", "Sheet 9 of 12"]


def text(*lines):
    return "\n\n".join(lines)


@pytest.mark.parametrize("name, page, figures, size, drawing", [
    ("a large page with a picture", text("Notes"), [VIEW], SHEET, True),
    ("11 x 17 inch", text("Notes"), [VIEW], TABLOID, True),
    ("the same page on its side", text("Notes"), [VIEW], TABLOID[::-1], True),
    ("a letter page with a picture", text("Notes"), [VIEW], LETTER, False),
    ("a letter page with a title block and a picture", text(*BLOCK), [VIEW], LETTER, True),
    ("a letter page with a title block, no picture", text(*BLOCK), [], LETTER, False),
    ("a large page with a title block, no picture", text(*BLOCK), [], SHEET, True),
    ("a large page with only a photo", text("Notes"), [PHOTO], SHEET, False),
    ("a large table without a picture", "<table><tr><td>1</td><td>2</td></tr></table>", [], SHEET, False),
    ("a newspaper", text(*[RUNNING * 2] * 8), [VIEW], SHEET, False),
    ("a drawing with long notes and a title block", text(*[RUNNING * 2] * 8, *BLOCK), [VIEW], SHEET, True),
    ("a newspaper that speaks about a drawn plan", text(*[RUNNING + "The plan was drawn, checked and approved, and the scale of the design is large."] * 9), [VIEW], SHEET, False),
    ("the size is not known", text("Notes"), [VIEW], None, False),
])
def test_which_page_is_a_drawing(name, page, figures, size, drawing):
    assert drawing_page.is_drawing(page, figures, size) is drawing


def named(page, figures=(VIEW, {**VIEW, "caption": "SECTION B"}), chunks=()):
    return drawing_page.number_and_data(page, list(chunks), list(figures))


def test_number_and_data_of_the_title_block():
    number, description = named(text(*BLOCK))
    assert number == "C-07"
    assert description == "Sheet 9 of 12. Project: NEW WEIR AT MILL CREEK. Project No. 4711. Client: TOWN OF EXAMPLE. SECTION A. SECTION B"


@pytest.mark.parametrize("line", ["Sheet No. C-07", "Sheet No.: C-07", "- Sheet No. — C-07", "**SHEET NO:** C-07", "<td>Sheet No.</td><td>C-07</td>", "Sheet No.\n\nC-07",
                                  "Project No. 4711 Title PLAN AND SECTIONS Sheet No. C-07 Sheet 9 of 12"])
def test_forms_of_the_sheet_number(line):
    assert named(text("# PLAN AND SECTIONS", line))[0] == "C-07"


@pytest.mark.parametrize("page", [text("C-07", "Sheet No."), "Sheet No. see list", "Title: PLAN AND SECTIONS", "# PLAN AND SECTIONS"])
def test_without_a_number_there_is_none_and_no_title_in_its_place(page):
    assert named(page)[0] is None


def test_the_drawing_number_stands_in_for_the_sheet_number():
    number, description = named(text("# TANK", "Drawing No. EX-100", "Rev. 3"))
    assert number == "EX-100" and "Revision 3" in description
    number, description = named(text("# TANK", "Sheet No. 4", "Drawing No. EX-100"))
    assert number == "4" and "Drawing No. EX-100" in description
    assert named(text("# TANK", "SHEET 8 OF 12")) == ("Sheet 8 of 12", "SECTION A. SECTION B")


@pytest.mark.parametrize("line", ["PROJECT TRAFFIC CONTROL PLAN", "Project Manager: A. Person", "Project Coordinator AB"])
def test_a_word_that_is_no_label_gives_no_project(line):
    assert "Project" not in named(text("# PLAN", line))[1]


def test_labels_without_values_do_not_take_the_next_line():
    """The file's own text can have all labels first and the values far below."""
    page = text("# SITE PLAN", "## From the file's own text: left out by the conversion", "Title", "12 Main Street", "Client", "Baton")
    chunks = [{"title": "From the file's own text: left out by the conversion"}]
    assert named(page, chunks=chunks) == (None, "SECTION A. SECTION B")


def test_a_page_without_pictures_names_its_headings():
    assert named(text("# LEGEND", "# VALVES", "# PIPES"), []) == (None, "LEGEND. VALVES. PIPES")


# --- the pictures


@pytest.fixture
def page(tmp_path):
    """One page of 1,800 x 1,200 points with two views, and its record."""
    render = tmp_path / "p1.png"
    picture = Image.new("RGB", (1800, 1200), "white")
    for i in range(300):
        picture.paste((i % 256, 2 * i % 256, 90), (3 * i, 2 * i, 3 * i + 40, 2 * i + 9))
    picture.save(render)
    figures = []
    for i, (x0, y0, x1, y1) in enumerate([(180, 120, 720, 600), (900, 600, 1500, 1100)], start=1):
        crop = tmp_path / f"f{i}.png"
        picture.crop((x0, y0, x1, y1)).save(crop)
        figures.append({**VIEW, "figure_id": f"f{i}", "caption": f"SECTION {'AB'[i - 1]}", "crop_path": str(crop),
                        "bbox": [[x0 / 1.8, y0 / 1.2], [x1 / 1.8, y0 / 1.2], [x1 / 1.8, y1 / 1.2], [x0 / 1.8, y1 / 1.2]]})
    return {"doc_id": "d", "figures": figures, "chunks": [], "tables": [], "pages": [{"page": 1}]}, {1: str(render)}, tmp_path


def add(page, size=SHEET, lines=BLOCK):
    doc, renders, folder = page
    drawing_page.pictures(doc, {1: size}, renders, str(folder), lambda n: text(*lines))
    return doc["figures"]


def test_the_whole_page_comes_after_the_views(page):
    figures = add(page)
    assert [f["figure_id"] for f in figures] == ["f1", "f2", "d_p1_page"]
    whole = figures[-1]
    assert (whole["page"], whole["caption"]) == (1, "C-07")
    assert whole["bbox"] == [[0.0, 0.0], [1000.0, 0.0], [1000.0, 1000.0], [0.0, 1000.0]]
    assert Image.open(whole["crop_path"]).size == (1800, 1200)


def test_a_page_that_is_no_drawing_gets_nothing(page):
    before = [dict(f) for f in page[0]["figures"]]
    assert add(page, LETTER, ["Notes"]) == before


@pytest.mark.parametrize("share, added", [(0.95, 0), (0.85, 1)])
def test_a_picture_of_nearly_the_whole_page_is_enough(page, share, added):
    page[0]["figures"] = [{**page[0]["figures"][0], "bbox": [[0, 0], [1000, 0], [1000, 1000 * share], [0, 1000 * share]]}]
    assert len(add(page)) == 1 + added


def test_a_whole_box_without_a_picture_is_not_enough(page):
    page[0]["figures"] = [{**page[0]["figures"][0], "bbox": [[0, 0], [1000, 0], [1000, 1000], [0, 1000]], "crop_path": None}]
    assert len(add(page)) == 2


def test_the_picture_is_at_most_4000_points_long_and_has_256_colours(page):
    Image.effect_noise((5000, 2500), 90).convert("RGB").save(page[1][1])
    with Image.open(add(page)[-1]["crop_path"]) as whole:
        assert whole.size == (4000, 2000) and whole.mode == "P" and len(whole.getcolors()) <= 256


# --- through the whole conversion


def converted(tmp_path, monkeypatch, box, lines, figures, **reply):
    monkeypatch.setenv("SHREW_CONTRACT", "v0.6")
    (tmp_path / "f.pdf").write_bytes(form((words([(72, 740 - 20 * i, line) for i, line in enumerate(lines)]), []))
                                     .replace(b"/MediaBox [0 0 612 792]", box))
    page = {**json.loads(_reply(lines)), "figures": figures, **reply}
    return _convert(tmp_path / "f.pdf", tmp_path, Client(json.dumps(page)))


def figure(caption):
    return {"bbox": VIEW["bbox"], "caption": caption, "description": "A section."}


def test_a_drawing_gets_its_picture_and_one_line_in_the_text(tmp_path, monkeypatch):
    lines = ["PLAN AND SECTIONS", *BLOCK]
    answer = converted(tmp_path, monkeypatch, b"/MediaBox [0 0 1728 1224]", lines, [figure("SECTION A")])
    assert [i["index"] for i in answer["images"]] == [1, 2]
    whole = answer["images"][1]
    assert whole["data"] and whole["format"] == "png" and whole["page"] == 1 and whole["caption"] == "C-07"
    assert links(answer["markdown"])[-1] == ("C-07", 2)
    for line in lines:
        assert line in answer["markdown"]           # the picture takes the place of no line of the page


def test_the_number_as_a_line_of_the_page_stays_text(tmp_path, monkeypatch):
    """The caption of a view can stand in the text as its own part, and the picture takes its place. The whole page does not."""
    lines = ["C-07", *BLOCK]
    parts = [{"chunk_id": str(i), "title": None, "content": line, "keywords": [], "section_type": "body"} for i, line in enumerate(lines, start=1)]
    answer = converted(tmp_path, monkeypatch, b"/MediaBox [0 0 1728 1224]", lines, [figure("SECTION A")], semantic_chunks=parts)
    assert "C-07" in answer["markdown"].split("\n")
    assert links(answer["markdown"])[-1] == ("C-07", 2)


def test_an_ordinary_page_is_as_before(tmp_path, monkeypatch):
    answer = converted(tmp_path, monkeypatch, b"/MediaBox [0 0 612 792]", ["Notes for the pump", "The motor is dry"], [figure("SECTION A")])
    assert [i["caption"] for i in answer["images"]] == ["SECTION A"]


# --- the views of a drawing


def test_the_views_of_a_drawing_have_the_small_form(page):
    big = str(page[2] / "big.png")
    Image.effect_noise((5000, 2500), 90).convert("RGB").save(big)
    page[0]["figures"][1]["crop_path"] = big
    first, second, _ = add(page)
    with Image.open(first["crop_path"]) as a, Image.open(second["crop_path"]) as b:
        assert (a.size, a.mode) == ((540, 480), "P")            # its size stays
        assert (b.size, b.mode) == ((4000, 2000), "P")


def test_a_drawing_with_a_whole_picture_has_the_small_form_too(page):
    page[0]["figures"] = [{**page[0]["figures"][0], "bbox": [[0, 0], [1000, 0], [1000, 1000], [0, 1000]]}]
    figures = add(page)
    assert len(figures) == 1
    with Image.open(figures[0]["crop_path"]) as picture:
        assert picture.mode == "P"


def test_the_pictures_of_other_pages_stay_byte_for_byte(page):
    before = [open(f["crop_path"], "rb").read() for f in page[0]["figures"]]
    assert [open(f["crop_path"], "rb").read() for f in add(page, LETTER, ["Notes"])] == before


def test_a_picture_that_would_get_larger_stays(page):
    """A PNG with two colours is already smaller than one with 256."""
    line = str(page[2] / "line.png")
    Image.effect_noise((300, 300), 90).convert("1").save(line)
    before = open(line, "rb").read()
    page[0]["figures"][0]["crop_path"] = line
    assert open(add(page)[0]["crop_path"], "rb").read() == before


def test_a_view_without_a_picture_is_no_fault(page):
    page[0]["figures"][0]["crop_path"] = None
    assert add(page)[0]["crop_path"] is None


# --- what it must not cost


def test_a_fault_here_costs_no_document(page, caplog):
    page[1][1] = str(page[2] / "is not there.png")
    assert [f["figure_id"] for f in add(page)] == ["f1", "f2"]
    assert "page 1" in caplog.text


def test_the_text_of_a_small_page_without_a_picture_is_not_even_made(page):
    page[0]["figures"] = []
    asked = []
    drawing_page.pictures(page[0], {1: LETTER}, page[1], str(page[2]), lambda n: asked.append(n) or "")
    assert asked == []


def test_a_long_document_is_not_searched_again_for_each_page():
    from app.structured_pipeline import _texts_of_pages
    pages = 3000
    doc = {"pages": [{"page": n} for n in range(1, pages + 1)], "tables": [], "figures": [],
           "chunks": [{"chunk_id": str(n), "page": n, "pages": [n], "title": None, "content": f"text {n}"} for n in range(1, pages + 1)]}

    class Counted(list):
        read = 0

        def __iter__(self):
            Counted.read += 1
            return super().__iter__()
    doc["chunks"] = Counted(doc["chunks"])
    text_of = _texts_of_pages(doc)
    assert all(f"text {n}" in text_of(n) for n in range(1, pages + 1))
    assert Counted.read <= 2


# --- the model marked the whole sheet

WHOLE = [[0, 0], [1000, 0], [1000, 1000], [0, 1000]]


def marked(page, caption, lines=BLOCK, **more):
    page[0]["figures"] = [{**page[0]["figures"][0], "bbox": WHOLE, "caption": caption, **more}]
    (one,) = add(page, lines=lines)
    return one


@pytest.mark.parametrize("caption, after", [
    (None, "C-07"),
    ("Arch D", "C-07"),
    ("Arch D; Sheet No.", "C-07"),
    ("Original size: A1", "C-07"),
    ("D", "C-07 D"),
    ("PLAN AND SECTIONS", "C-07 PLAN AND SECTIONS"),
    ("Sheet C-07: PLAN AND SECTIONS", "Sheet C-07: PLAN AND SECTIONS"),
    ("PLAN AND SECTIONS (C-070)", "C-07 PLAN AND SECTIONS (C-070)"),
])
def test_the_whole_picture_of_the_model_gets_the_number(page, caption, after):
    assert marked(page, caption)["caption"] == after


@pytest.mark.parametrize("caption, after", [("STAGE 4 DETAILS", "4 STAGE 4 DETAILS"), ("4 STAGE DETAILS", "4 STAGE DETAILS"), ("Sheet 4, STAGE DETAILS", "Sheet 4, STAGE DETAILS")])
def test_a_plain_number_in_the_caption_is_not_always_the_sheet(page, caption, after):
    assert marked(page, caption, ["Sheet No. 4", "Drawn: AB", "Scale: 1:10"])["caption"] == after


@pytest.mark.parametrize("caption", [None, "Arch D", "PLAN AND SECTIONS"])
def test_without_a_number_the_caption_of_the_model_stays(page, caption):
    assert marked(page, caption, ["Drawn: AB", "Scale: 1:10", "Checked: CD"])["caption"] == caption


def test_a_view_keeps_its_caption(page):
    assert [f["caption"] for f in add(page)] == ["SECTION A", "SECTION B", "C-07"]


def test_the_picture_with_the_number_keeps_its_place_in_the_text(tmp_path, monkeypatch):
    lines = ["PLAN AND SECTIONS", *BLOCK]
    parts = [{"chunk_id": str(i), "title": None, "content": line, "keywords": [], "section_type": "body"} for i, line in enumerate(lines, start=1)]
    answer = converted(tmp_path, monkeypatch, b"/MediaBox [0 0 1728 1224]", lines, [{**figure("PLAN AND SECTIONS"), "bbox": WHOLE}], semantic_chunks=parts)
    assert [i["caption"] for i in answer["images"]] == ["C-07 PLAN AND SECTIONS"]
    assert links(answer["markdown"]) == [("PLAN AND SECTIONS", 1)]
    assert answer["markdown"].index("PLAN AND SECTIONS") < answer["markdown"].index("Client: TOWN OF EXAMPLE")
