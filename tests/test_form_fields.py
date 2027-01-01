"""The values of PDF form fields are on the page picture."""
import logging
import pathlib

import pytest
from PIL import Image

from app import rasterizer
from tests.form_files import box, choice, form, text_field
from tests.test_empty_answers import production_contract  # noqa: F401

PASSWORD, SEVERAL, RADIO, COMBO = 1 << 13, 1 << 12, 1 << 15, 1 << 17
PLACE, SMALL = (200, 500, 460, 540), (200, 500, 218, 518)


@pytest.fixture(autouse=True)
def as_the_server_does(monkeypatch, production_contract):  # noqa: F811
    monkeypatch.delenv("SHREW_RASTER_INPROC", raising=False)


def drawn(tmp_path, data, fields=(), turned=False):
    """The number of dark points inside each field, on both pictures of page 1."""
    path = tmp_path / "form.pdf"
    path.write_bytes(data)
    images, _, _ = rasterizer.prepare_pages(str(path), str(tmp_path / "out"))
    counts = []
    for f in fields:
        x0, y0, x1, y1 = f["rect"]
        area = (y0 + 2, x0 + 2, y1 - 2, x1 - 2) if turned else (x0 + 2, 792 - y1 + 2, x1 - 2, 792 - y0 - 2)
        for picture, dpi in zip(images[1], (100, 200)):
            with Image.open(picture) as image:
                counts.append(sum(image.convert("L").crop([round(v * dpi / 72) for v in area]).histogram()[:128]))
    return counts


@pytest.mark.parametrize("field", [
    text_field("Tag", "P-4471-B", PLACE), text_field("Note", "First line 71\nSecond line 82", PLACE, SEVERAL),
    box("Check", True, SMALL), box("Radio", True, SMALL, RADIO),
    choice("List", "Valve 37", ["Pump 11", "Valve 37"], PLACE), choice("Combo", "Fan 55", ["Fan 55", "Fan 66"], PLACE, COMBO),
    text_field("Tag", "P-4471-B", PLACE, drawn=False), choice("Combo", "Fan 55", ["Fan 55"], PLACE, COMBO, drawn=False),
], ids=["text", "lines", "check", "radio", "list", "combo", "text-without-look", "combo-without-look"])
@pytest.mark.parametrize("turned", [False, True])
def test_the_value_is_on_the_picture(tmp_path, field, turned):
    data = form((["Data sheet"], [field]), need=True, page_extra="/Rotate 90" if turned else "")
    assert min(drawn(tmp_path, data, [field], turned)) > 20


@pytest.mark.parametrize("field", [
    {**text_field("Hidden", "SECRET-1", PLACE), "f": 2}, {**text_field("NoView", "SECRET-1", PLACE), "f": 32},
    box("Check", False, SMALL), text_field("Empty", "", PLACE)], ids=["hidden", "not-on-screen", "not-set", "empty"])
def test_what_nobody_sees_is_not_on_the_picture(tmp_path, field):
    assert max(drawn(tmp_path, form((["Data sheet"], [field])), [field])) == 0


def test_a_password_is_nowhere(tmp_path):
    field = text_field("Pass", "SECRET-1", PLACE, PASSWORD, drawn=False)
    assert max(drawn(tmp_path, form((["Data sheet"], [field]), need=True), [field])) == 0


def _password(value, kind):
    """A file that holds a password in the drawing of its field, in plain letters."""
    field = text_field("Pass", value, PLACE, PASSWORD)
    if kind == "flag on the parent":
        kid = {**field, "dict": "/Parent 8 0 R /DA (/F1 12 Tf 0 g)"}
        return form((["Data sheet"], [kid]), acroform="<< /Fields [8 0 R] /DR << /Font << /F1 3 0 R >> >> >>",
                    extra_objects=[f"<< /FT /Tx /T (Pass) /V ({value}) /Ff {PASSWORD} /Kids [7 0 R] >>"])
    parts = {"no form part": "null", "not in the list": "<< /Fields [] /DR << /Font << /F1 3 0 R >> >> >>"}
    return form((["Data sheet"], [field, text_field("Tag", "P-4471-B", (200, 300, 460, 340))]), acroform=parts.get(kind),
                page_extra="/Rotate 90" if kind == "turned" else "")


@pytest.mark.parametrize("kind", ["plain", "turned", "no form part", "not in the list", "flag on the parent"])
def test_a_password_in_the_drawing_of_its_field_is_not_on_the_picture(tmp_path, kind):
    """The stored drawing can hold the letters. Two passwords of the same length give the same picture."""
    pictures = []
    for value in ("SECRET-1", "HIDDEN+2"):
        (tmp_path / "form.pdf").write_bytes(_password(value, kind))
        images, _, _ = rasterizer.prepare_pages(str(tmp_path / "form.pdf"), str(tmp_path / value))
        pictures.append([pathlib.Path(p).read_bytes() for p in images[1]])
    assert pictures[0] == pictures[1]


def test_a_password_costs_no_other_field(tmp_path):
    counts = drawn(tmp_path, _password("SECRET-1", "plain"), [text_field("Pass", "", PLACE), text_field("Tag", "", (200, 300, 460, 340))])
    assert max(counts[:2]) == 0 and min(counts[2:]) > 20


@pytest.mark.parametrize("part", [None, "null"], ids=["whole", "cut-out"])
def test_a_page_is_opened_one_time_in_the_document_that_draws_it(tmp_path, monkeypatch, part):
    """PDFium can draw a page in another way when the same document has opened it before."""
    monkeypatch.setenv("SHREW_RASTER_INPROC", "1")
    opened, real = [], rasterizer.pypdfium2.PdfDocument.get_page
    monkeypatch.setattr(rasterizer.pypdfium2.PdfDocument, "get_page", lambda self, index: opened.append((self, index)) or real(self, index))
    page = (["Data sheet"], [text_field("Tag", "P-4471-B", PLACE)])
    (tmp_path / "form.pdf").write_bytes(form((["No field here"], []), page, page, acroform=part))
    images, _, _ = rasterizer.prepare_pages(str(tmp_path / "form.pdf"), str(tmp_path / "out"))
    assert len(images) == 3 and {index for _, index in opened} == {0, 1, 2}
    assert len({(id(doc), index) for doc, index in opened}) == len(opened)


def test_a_signed_form(tmp_path):
    tag = text_field("Tag", "P-4471-B", PLACE)
    sign = {"dict": "/FT /Sig /T (Sign) /V << /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached /Name (A. Tester) "
                    "/ByteRange [0 10 20 10] /Contents <00> >>", "rect": (200, 300, 460, 340), "look": b"BT /F1 12 Tf 2 20 Td (Signed by A. Tester) Tj ET"}
    assert min(drawn(tmp_path, form((["Data sheet"], [tag, sign])), [tag, sign])) > 20


@pytest.mark.parametrize("part", ["42", "null", "99 0 R", "<< /Fields 7 >>", "<< /Fields [99 0 R 1 0 R 2 0 R] /DR 5 /DA 6 >>", "<< /Fields [<< /Kids 1 0 R >>] >>"])
def test_a_damaged_form_part_costs_nothing(tmp_path, part):
    field = text_field("Tag", "P-4471-B", PLACE)
    (tmp_path / "form.pdf").write_bytes(form((["Data sheet"], [field]), (["Page two"], []), acroform=part))
    images, _, _ = rasterizer.prepare_pages(str(tmp_path / "form.pdf"), str(tmp_path / "out"))
    assert sorted(images) == [1, 2] and images.notes == []


@pytest.mark.parametrize("part", ["42", "null", "99 0 R", "<< /Fields [] >>", "<< /Fields 7 >>"])
def test_a_page_that_has_lost_the_form_part_of_its_file(tmp_path, part):
    """Programs that split or join PDF files leave the fields on the page, and forget the form."""
    fields = [text_field("Tag", "P-4471-B", PLACE), choice("Combo", "Fan 55", ["Fan 55"], (200, 400, 460, 440), COMBO),
              box("Check", True, (200, 300, 218, 318))]
    nobody = [{**text_field("Hidden", "SECRET-1", (200, 200, 460, 240)), "f": 2}]
    data = form((["Data sheet"], fields + nobody), (["Page two"], [text_field("Tag2", "P-4472-B", PLACE)]), acroform=part)
    assert min(drawn(tmp_path, data, fields)) > 20 and max(drawn(tmp_path, data, nobody)) == 0


def test_a_file_without_fields_is_not_opened_as_a_form(tmp_path, monkeypatch):
    monkeypatch.setenv("SHREW_RASTER_INPROC", "1")
    said = []
    monkeypatch.setattr(rasterizer, "_tell", lambda *what: said.append(what[0]))
    drawn(tmp_path, form((["Data sheet"], []), acroform="null"))
    assert "drawing" in said and "form" not in said


def test_when_the_form_part_cannot_be_opened_the_page_is_drawn_as_before(tmp_path, monkeypatch, caplog):
    def fail(self, config=None):
        raise rasterizer.pypdfium2.PdfiumError("no")
    monkeypatch.setenv("SHREW_RASTER_INPROC", "1")
    monkeypatch.setattr(rasterizer.pypdfium2.PdfDocument, "init_forms", fail)
    field = text_field("Tag", "P-4471-B", PLACE)
    with caplog.at_level(logging.WARNING):
        assert max(drawn(tmp_path, form((["Data sheet"], [field])), [field])) == 0
    assert "form fields" in caplog.text


@pytest.mark.parametrize("where, lost", [("0", {1, 2, 3}), ("2", {2})])
def test_a_crash_in_the_form_part_costs_only_the_values(tmp_path, monkeypatch, caplog, where, lost):
    monkeypatch.setenv("SHREW_RASTER_TEST_FORM_CRASH", where)
    field = text_field("Tag", "P-4471-B", PLACE)
    path = tmp_path / "form.pdf"
    path.write_bytes(form(*[([f"Sheet {n}"], [field]) for n in (1, 2, 3)]))
    with caplog.at_level(logging.WARNING):
        images, total, _ = rasterizer.prepare_pages(str(path), str(tmp_path / "out"))
    assert total == 3 and sorted(images) == [1, 2, 3] and "form fields" in caplog.text
    ink = {}
    for n, (_, picture) in images.items():
        with Image.open(picture) as image:
            ink[n] = sum(image.convert("L").crop([round(v * 200 / 72) for v in (202, 254, 458, 290)]).histogram()[:128])
    assert {n for n, points in ink.items() if not points} == lost


def test_a_field_that_needs_too_much_time_costs_only_its_value(tmp_path, monkeypatch):
    monkeypatch.setenv("SHREW_PAGE_MAX_S", "1")
    slow = {**text_field("Tag", "P-4471-B", (0, 0, 612, 700)), "look": b"/G gs 1 0 0 rg " + b"0 0 612 700 re f " * 4000}
    path = tmp_path / "form.pdf"
    path.write_bytes(form((["Sheet 1"], [slow]), (["Sheet 2"], [])))
    images, _, _ = rasterizer.prepare_pages(str(path), str(tmp_path / "out"))
    assert sorted(images) == [1, 2]


def text_of(result):
    return "\n".join(f"{c['title']}\n{c['content']}" for c in result.structured_json["semantic_chunks"])


GAP = " " * 60           # some 200 points in Helvetica 12


def test_hidden_fields_of_a_cut_out_page_stay_out(tmp_path):
    fields = [{**text_field("a", "SECRET-1", PLACE), "f": 2}, {**text_field("b", "SECRET-2", (200, 400, 460, 440)), "f": 32},
              {**text_field("c", "SECRET-3", (200, 300, 460, 340)), "f": 36}, text_field("d", "SECRET-4", (200, 200, 460, 240), PASSWORD, drawn=False)]
    for part in (None, "null"):
        assert max(drawn(tmp_path, form((["Data sheet"], [*fields, text_field("e", "Seen", (200, 100, 460, 140))]), acroform=part), fields[:3])) == 0


FORMS = pathlib.Path(__file__).parent / "fixtures" / "forms"        # made-up files


def test_a_cut_out_page_with_each_mark(tmp_path):
    """Hidden, "no view", print only and a password beside fields that everybody sees."""
    path = str(FORMS / "all-marks-no-form-entry.pdf")
    images, _, _ = rasterizer.prepare_pages(path, str(tmp_path / "out"))
    with Image.open(images[1][1]) as image:
        def ink(top):
            return sum(image.convert("L").crop([round(v * 200 / 72) for v in (152, top + 2, 368, top + 18)]).histogram()[:128])
        assert min(ink(top) for top in (16, 44)) > 20 and max(ink(top) for top in (72, 100, 128, 184, 212)) == 0


def test_a_check_box_without_a_state_and_a_drawing_that_is_not_there(tmp_path):
    images, total, _ = rasterizer.prepare_pages(str(FORMS / "state-and-drawing-missing.pdf"), str(tmp_path / "out"))
    assert total == len(images) == 1 and images.notes == []


LONG = "PUMP HOUSE NORTH WITH THE FEEDER OF LINE 12 AND THE SPARE"
