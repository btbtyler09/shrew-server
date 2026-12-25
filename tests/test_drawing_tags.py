"""Tags in the circles of a piping drawing: "XV" above "2207" in one circle is the
tag XV-2207. All drawings and numbers are made up."""

import json

import pytest

from app import rasterizer
from tests.test_missing_text import Client, _convert

K = 0.5523


def _curve(x, y, r):
    k = K * r
    return (f"{x + r} {y} m {x + r} {y + k} {x + k} {y + r} {x} {y + r} c {x - k} {y + r} {x - r} {y + k} {x - r} {y} c "
            f"{x - r} {y - k} {x - k} {y - r} {x} {y - r} c {x + k} {y - r} {x + r} {y - k} {x + r} {y} c S\n")


def _halves(x, y, r):
    k = K * r
    return (f"{x + r} {y} m {x + r} {y + k} {x + k} {y + r} {x} {y + r} c {x - k} {y + r} {x - r} {y + k} {x - r} {y} c S\n"
            f"{x - r} {y} m {x - r} {y - k} {x - k} {y - r} {x} {y - r} c {x + k} {y - r} {x + r} {y - k} {x + r} {y} c S\n")


def _lines(x, y, r):
    from math import cos, pi, sin
    points = [f"{x + r * cos(2 * pi * n / 32):.2f} {y + r * sin(2 * pi * n / 32):.2f}" for n in range(33)]
    return f"{points[0]} m " + " ".join(f"{p} l" for p in points[1:]) + " S\n"


def _box(x, y, r):
    return f"{x - r} {y - r} {2 * r} {2 * r} re S\n"


def _nothing(x, y, r):
    return ""


def _text(x, y, text, size=9, mode=0):
    return f"BT /F1 {size} Tf {mode} Tr {x - len(text) * size * 0.3:.1f} {y:.1f} Td ({text}) Tj ET\n"


def _tag(x, y, *words, shape=_curve, r=19, mode=0):
    top = y + 6.5 * (len(words) - 1) - 3
    return shape(x, y, r) + "".join(_text(x, top - 13 * i, word, mode=mode) for i, word in enumerate(words))


def _drawing(path, ops, turn=0, form="", matrix="1 0 0 1 0 0"):
    """One page; /Do of the name X draws ``form``, a block as a CAD program exports it."""
    ops = _text(300, 740, "BRINE LOOP, PIPING AND INSTRUMENTS OF THE PUMP HOUSE", 12) + ops
    objects = ["<</Type/Catalog/Pages 2 0 R>>", "<</Type/Pages/Count 1/Kids[5 0 R]>>",
               "<</Type/Font/Subtype/Type1/BaseFont/Courier>>", f"<</Length {len(ops)}>>stream\n{ops}endstream",
               f"<</Type/Page/Parent 2 0 R/Rotate {turn}/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 3 0 R>>/XObject<</X 6 0 R>>>>>>",
               f"<</Type/XObject/Subtype/Form/BBox[-9999 -9999 9999 9999]/Matrix[{matrix}]/Resources<</Font<</F1 3 0 R>>>>"
               f"/Length {len(form)}>>stream\n{form}endstream"]
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj{body}endobj\n".encode()
    start = len(out)
    out += b"xref\n0 7\n0000000000 65535 f \n" + b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    path.write_bytes(out + f"trailer<</Size 7/Root 1 0 R>>\nstartxref\n{start}\n%%EOF".encode())
    return path


def _tags(path):
    return rasterizer.extract_pdf_lines(str(path), [1])[1]["tags"]


@pytest.fixture(autouse=True)
def in_this_process(monkeypatch):
    monkeypatch.setenv("SHREW_CONTRACT", "v0.6")
    monkeypatch.setenv("SHREW_RASTER_INPROC", "1")


@pytest.mark.parametrize("shape", [_curve, _halves, _lines])
def test_letters_above_the_number_in_one_circle_are_one_tag(tmp_path, shape):
    ops = _tag(100, 500, "XV", "2207", shape=shape) + _tag(200, 500, "TIC", "306A", shape=shape)
    assert _tags(_drawing(tmp_path / "a.pdf", ops)) == ["XV-2207", "TIC-306A"]


def test_a_page_that_is_shown_turned_has_its_tags(tmp_path):
    turned = "q 0 1 -1 0 612 0 cm\n" + _tag(300, 300, "XV", "2207") + "Q\n"       # upright when shown with /Rotate 90
    assert _tags(_drawing(tmp_path / "a.pdf", turned, turn=90)) == ["XV-2207"]


@pytest.mark.parametrize("place, matrix", [
    ("1 0 0 1 0 0", "1 0 0 1 0 0"), ("1 0 0 1 150 -200", "1 0 0 1 0 0"), ("0.5 0 0 0.5 200 100", "1 0 0 1 0 0"),
    ("0.02 0 0 0.02 200 100", "50 0 0 50 0 0"), ("2 0 0 2 -50 -400", "1 0 0 1 30 40")])
def test_a_block_that_is_moved_or_scaled_has_its_tags(tmp_path, place, matrix):
    form = _tag(100, 400, "XV", "2207") + _tag(200, 400, "TIC", "306A", shape=_halves)
    path = _drawing(tmp_path / "a.pdf", f"q {place} cm /X Do Q\n", form=form, matrix=matrix)
    assert _tags(path) == ["XV-2207", "TIC-306A"]


def test_a_circle_counts_only_where_the_reader_sees_it(tmp_path):
    # In the units of the block the circle is at 100, 500, where two other words stand on the page.
    words = _tag(100, 500, "XV", "2207", shape=_nothing)
    assert _tags(_drawing(tmp_path / "a.pdf", words + "q 1 0 0 1 300 0 cm /X Do Q\n", form=_curve(100, 500, 19))) == []
    assert _tags(_drawing(tmp_path / "b.pdf", words + "q 1 0 0 1 300 0 cm /X Do Q\n", form=_curve(-200, 500, 19))) == ["XV-2207"]


@pytest.mark.parametrize("ops", [
    _tag(100, 500, "XV", "2207", shape=_nothing),       # near each other, no circle
    _tag(100, 500, "CED", "2020", shape=_box),          # the cell of a table
    _tag(100, 500, "2207", "XV"),                       # the number is above
    _tag(100, 500, "A", "10"),                          # the mark of a section and its sheet
    _tag(100, 500, "SEE", "5"),
    _tag(100, 500, "XV", "2207", "A"),                  # what the third line means is not known
    _tag(100, 500, "XV", "2207", r=80),                 # a vessel with a label in it
    _tag(100, 500, "XV", "2207", mode=3),               # never drawn
    _curve(100, 500, 19) + _text(88, 497, "XV", 7) + _text(108, 497, "2207", 7),    # side by side
    _curve(100, 500, 19) + _text(100, 503, "XV") + _text(100, 470, "2207"),         # the number is outside
], ids=["no circle", "square", "number first", "one letter", "one digit", "three lines", "large", "hidden", "side", "outside"])
def test_what_is_not_surely_a_tag_is_not_joined(tmp_path, ops):
    assert _tags(_drawing(tmp_path / "a.pdf", ops)) == []


def test_the_same_words_in_three_circles_are_a_kind_and_a_size(tmp_path):
    # Seen on a site plan: four filter vessels, each with "VGAC" above "3000".
    vessels = "".join(_tag(100 + 60 * i, 300, "VGAC", "3000", r=24) for i in range(3))
    twice = _tag(100, 500, "LT", "100") + _tag(300, 500, "LT", "100")       # one instrument, drawn at two places
    # Drawn three times at the same place, as bold lines are: still one circle.
    bold = 3 * _curve(450, 500, 19) + _tag(450, 500, "XV", "2207")
    assert _tags(_drawing(tmp_path / "a.pdf", vessels + twice + bold)) == ["LT-100", "XV-2207"]


def test_a_page_with_very_many_objects_ends_the_search_without_an_error(tmp_path, monkeypatch):
    path = _drawing(tmp_path / "a.pdf", _tag(100, 500, "XV", "2207") + "10 10 m 20 20 l S\n" * 50 + _tag(200, 500, "XV", "2208"))
    monkeypatch.setattr(rasterizer, "_MOST_OBJECTS", 40)
    assert _tags(path) == ["XV-2207"]
    monkeypatch.setattr(rasterizer, "_MOST_OBJECTS", 200)
    assert _tags(path) == ["XV-2207", "XV-2208"]


PICTURE = "q {} cm BI /W 1 /H 1 /CS /G /BPC 8 /F /AHx ID E0> EI Q\n"


@pytest.mark.parametrize("place, size, scan", [
    ("0.02 0 0 0.02 20 20", "2480 0 0 3508 0 0", False),            # a logo at the foot of the page
    ("612 0 0 792 0 0", "1 0 0 1 0 0", True)])                      # a picture over the whole page
def test_a_picture_in_a_scaled_block_counts_as_large_as_it_is_shown(tmp_path, place, size, scan):
    text = "".join(_text(300, 650 - 20 * i, f"Line {i} of the page with some words") for i in range(10))
    page = rasterizer.extract_pdf_lines(str(_drawing(tmp_path / "a.pdf", f"{text}q {place} cm /X Do Q\n", form=PICTURE.format(size))), [1])[1]
    assert (page["picture"], page["covered"], page["scan"]) == (scan, scan, scan)
    assert {line["kind"] for line in page["lines"]} == ({"hidden"} if scan else {"body"})


def test_a_picture_in_a_block_behind_the_text_is_a_background(tmp_path):
    text = "".join(_text(300, 650 - 20 * i, f"Line {i} of the page with some words") for i in range(10))
    page = rasterizer.extract_pdf_lines(str(_drawing(tmp_path / "a.pdf", f"q 612 0 0 792 0 0 cm /X Do Q\n{text}",
                                                     form=PICTURE.format("1 0 0 1 0 0"))), [1])[1]
    assert page["picture"] and not page["scan"]
    # _drawing writes its title before the picture, so only the title is covered.
    assert [line["kind"] for line in page["lines"]] == ["hidden"] + ["body"] * 10


def _page(figure, *text):
    return json.dumps({"metadata": {"title": "Brine loop", "authors": [], "organization": None, "year": None, "doc_type": "drawing"},
                       "summary": "A drawing.", "tables": [], "semantic_chunks": [
                           {"chunk_id": "1", "title": "Loop", "content": t, "keywords": [], "section_type": "body"} for t in text],
                       "figures": [{"figure_id": "1", "caption": "", "description": "", "bbox": figure}]})


TITLE = "BRINE LOOP, PIPING AND INSTRUMENTS OF THE PUMP HOUSE"


@pytest.mark.parametrize("answer", [_page([0, 100, 1000, 1000], TITLE), _page([0, 0, 1000, 1000])],
                         ids=["text and a drawing", "only a drawing"])
def test_the_tag_is_one_more_label_and_nothing_else_changes(tmp_path, monkeypatch, answer):
    path = _drawing(tmp_path / "a.pdf", _tag(100, 500, "XV", "2207") + _tag(200, 500, "XV", "2208") + _tag(300, 500, "XV", "2207"))
    new = _convert(path, tmp_path, Client(answer))
    with monkeypatch.context() as m:
        m.setattr(rasterizer, "_drawing_tags", lambda *a: [])
        old = _convert(path, tmp_path, Client(answer))
    labels, before = new["processing_log"]["picture_text"], old["processing_log"]["picture_text"]
    assert labels == [*before, {"page": 1, "text": "XV-2207"}, {"page": 1, "text": "XV-2208"}]     # each tag once for a page
    assert new["processing_log"]["picture_text_lines"] == len(labels)
    assert new["markdown"] == old["markdown"]
    assert new["processing_log"]["missing_text"] == old["processing_log"]["missing_text"]


def test_the_tags_stand_after_the_labels_of_their_own_page(monkeypatch):
    # A reader with a limit loses the end of the list first: that must not be all tags of the document.
    from app import structured_pipeline as sp
    data = json.loads(_page([0, 100, 1000, 1000], TITLE))
    monkeypatch.setattr(sp, "_source_lines", lambda *a: {p: {"scan": False, "picture": False, "lines": [], "tags": [f"XV-{p}00"]} for p in (1, 2)})
    monkeypatch.setattr(sp, "_compare", lambda page, data: sp.coverage.PageCheck(True, labels=["XV", "other"]))
    pages = [{"page": p, "ok": True, "source": "model", "status": "ok", "data": data} for p in (1, 2)]
    report, _ = sp._check_missing_text(pages, "a.pdf", "", "pdf")
    assert [(x["page"], x["text"]) for x in report["picture_text"]] == [
        (1, "XV"), (1, "other"), (1, "XV-100"), (2, "XV"), (2, "other"), (2, "XV-200")]


@pytest.mark.parametrize("written", ["XV-2207", "XV 2207", "XV2207"])
def test_a_tag_that_the_answer_has_is_not_named_again(tmp_path, written):
    path = _drawing(tmp_path / "a.pdf", _tag(100, 500, "XV", "2207"))
    answer = _convert(path, tmp_path, Client(_page([0, 100, 1000, 1000], TITLE, f"The valve {written} is closed.")))
    assert "XV-2207" not in [label["text"] for label in answer["processing_log"]["picture_text"]]


def test_a_fault_in_the_search_for_tags_costs_nothing(tmp_path, monkeypatch):
    def broken(*a):
        raise ValueError("made up")
    monkeypatch.setattr(rasterizer, "_drawing_tags", broken)
    path = _drawing(tmp_path / "a.pdf", _tag(100, 500, "XV", "2207"))
    answer = _convert(path, tmp_path, Client(_page([0, 100, 1000, 1000], TITLE)))
    assert {"page": 1, "text": "2207"} in answer["processing_log"]["picture_text"]
