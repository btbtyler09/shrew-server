"""The values of PDF form fields are on the page picture and in the text that the answer is compared with."""
import logging
import pathlib
import re

import pytest
from PIL import Image

from app import rasterizer
from tests.form_files import box, choice, form, text_field
from tests.test_missing_text import BODY, _reply, production_contract  # noqa: F401
from tests.test_page_store import Model, answer, convert, store  # noqa: F401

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
    assert "SECRET" not in rasterizer.extract_pdf_text(str(tmp_path / "form.pdf"))


def test_a_password_is_nowhere(tmp_path):
    field = text_field("Pass", "SECRET-1", PLACE, PASSWORD, drawn=False)
    assert max(drawn(tmp_path, form((["Data sheet"], [field]), need=True), [field])) == 0
    path = str(tmp_path / "form.pdf")
    assert "SECRET" not in rasterizer.extract_pdf_text(path) + str(rasterizer.extract_pdf_lines(path, [1]))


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
        path = str(tmp_path / "form.pdf")
        assert value not in rasterizer.extract_pdf_text(path) + str(rasterizer.extract_pdf_lines(path, [1]))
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
    assert "P-4471-B" in rasterizer.extract_pdf_text(str(tmp_path / "form.pdf"))


@pytest.mark.parametrize("part", ["42", "null", "99 0 R", "<< /Fields 7 >>", "<< /Fields [99 0 R 1 0 R 2 0 R] /DR 5 /DA 6 >>", "<< /Fields [<< /Kids 1 0 R >>] >>"])
def test_a_damaged_form_part_costs_nothing(tmp_path, part):
    field = text_field("Tag", "P-4471-B", PLACE)
    drawn(tmp_path, form((["Data sheet"], [field]), (["Page two"], []), acroform=part))
    text = rasterizer.extract_pdf_pages(str(tmp_path / "form.pdf"))
    assert "Data sheet" in text[0] and "Page two" in text[1]


@pytest.mark.parametrize("part", ["42", "null", "99 0 R", "<< /Fields [] >>", "<< /Fields 7 >>"])
def test_a_page_that_has_lost_the_form_part_of_its_file(tmp_path, part):
    """Programs that split or join PDF files leave the fields on the page, and forget the form."""
    fields = [text_field("Tag", "P-4471-B", PLACE), choice("Combo", "Fan 55", ["Fan 55"], (200, 400, 460, 440), COMBO),
              box("Check", True, (200, 300, 218, 318))]
    nobody = [{**text_field("Hidden", "SECRET-1", (200, 200, 460, 240)), "f": 2}]
    data = form((["Data sheet"], fields + nobody), (["Page two"], [text_field("Tag2", "P-4472-B", PLACE)]), acroform=part)
    assert min(drawn(tmp_path, data, fields)) > 20 and max(drawn(tmp_path, data, nobody)) == 0
    path = str(tmp_path / "form.pdf")
    text = rasterizer.extract_pdf_pages(path)
    assert "P-4471-B" in text[0] and "Fan 55" in text[0] and "P-4472-B" in text[1] and "SECRET" not in str(text)
    assert [line["text"] for line in rasterizer.extract_pdf_lines(path, [2])[2]["lines"]] == ["Page two", "P-4472-B"]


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
    assert "form fields" in caplog.text and "Data sheet" in rasterizer.extract_pdf_text(str(tmp_path / "form.pdf"))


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
    assert "Sheet 3" in rasterizer.extract_pdf_text(str(path)) and rasterizer.extract_pdf_lines(str(path), [3])[3]["lines"]


def test_a_field_that_needs_too_much_time_costs_only_its_value(tmp_path, monkeypatch):
    monkeypatch.setenv("SHREW_PAGE_MAX_S", "1")
    slow = {**text_field("Tag", "P-4471-B", (0, 0, 612, 700)), "look": b"/G gs 1 0 0 rg " + b"0 0 612 700 re f " * 4000}
    path = tmp_path / "form.pdf"
    path.write_bytes(form((["Sheet 1"], [slow]), (["Sheet 2"], [])))
    images, _, _ = rasterizer.prepare_pages(str(path), str(tmp_path / "out"))
    assert sorted(images) == [1, 2]


# ---- the comparison with the file

class Reads(Model):
    def __init__(self, *lines):
        super().__init__()
        self.lines = lines

    def chat_completion(self, messages, extra_params=None, **kwargs):
        super().chat_completion(messages, extra_params, **kwargs)
        return answer(_reply(self.lines))


def result_of(tmp_path, fields, read, lines=BODY, **more):
    path = tmp_path / "form.pdf"
    path.write_bytes(form((lines, fields), **more))
    return convert(path, tmp_path, Reads(*read))


def text_of(result):
    return "\n".join(f"{c['title']}\n{c['content']}" for c in result.structured_json["semantic_chunks"])


def test_a_right_value_is_not_called_foreign_or_changed(tmp_path, store):
    fields = [text_field("Tag", "PumpHouse_Main", PLACE), choice("Combo", "XV-2207", ["XV-2207"], (200, 400, 460, 440), COMBO)]
    lines = BODY + ["See PumpHouse_Maim and XV-2208."]
    result = result_of(tmp_path, fields, [*lines, "Tag: PumpHouse_Main", "Valve: XV-2207"], lines)
    assert "PumpHouse_Main\n" in text_of(result) + "\n" and "XV-2207" in text_of(result)
    assert result.processing_log["fidelity"]["flagged"] == []


def test_a_value_that_the_model_left_out_is_added(tmp_path, store):
    fields = [text_field("Tag", "Transformer TX-4471 is out of service", PLACE)]
    text = text_of(result_of(tmp_path, fields, BODY))
    assert text.count("TX-4471") == 1


def test_an_added_value_has_its_label(tmp_path, store):
    lines = [*BODY[:20], "Rated flow in cubic metres", "Rated head in metres"]
    y = 740 - 16 * 20
    fields = [text_field("a", "73.25", (300, y - 3, 460, y + 12)), text_field("b", "18.75", (300, y - 19, 460, y - 4))]
    text = text_of(result_of(tmp_path, fields, [*lines, "18.75"], lines))
    assert "Rated flow in cubic metres: 73.25" in text and text.count("18.75") == 1 and "metres: 18.75" not in text


def test_a_page_that_the_model_failed_on_gets_the_values(tmp_path, store):
    y = 740 - 16 * 20
    lines = [*BODY[:20], "Rated flow in cubic metres", "Rated head in metres"]
    path = tmp_path / "form.pdf"
    path.write_bytes(form((lines, [text_field("a", "73.25", (300, y - 3, 460, y + 12))])))

    class Fails(Model):
        def chat_completion(self, messages, extra_params=None, **kwargs):
            super().chat_completion(messages, extra_params, **kwargs)
            return answer("")
    assert "Rated flow in cubic metres\n73.25\nRated head in metres" in text_of(convert(path, tmp_path, Fails())).replace("\n\n", "\n")


def test_a_value_that_the_model_read_is_not_added_again(tmp_path, store):
    fields = [text_field("Tag", "Transformer TX-4471 is out of service", PLACE), text_field("Price", "1234.5", (200, 300, 460, 340)),
              text_field("Note", "The first of two lines is here\nThe second of two lines is here", (200, 200, 460, 240), SEVERAL)]
    fields[1]["look"] = b"/Tx BMC BT /F1 12 Tf 2 20 Td ($1,234.50) Tj ET EMC"          # the file shows the number in another form
    read = [*BODY, "Transformer TX-4471 is out of service", "$1,234.50", "The first of two lines is here", "The second of two lines is here"]
    result = result_of(tmp_path, fields, read)
    text = text_of(result)
    assert text.count("TX-4471") == text.count("second of two lines") == text.count("1,234.50") == 1 and "1234.5" not in text
    assert result.processing_log["fidelity"]["flagged"] == [] and "missing_text" not in str(result.processing_log.get("fallback_pages"))


def test_the_place_of_a_value_in_the_text_of_the_file(tmp_path):
    path = tmp_path / "form.pdf"
    path.write_bytes(form((["Tag:", "Maker:", "Remarks:"], [text_field("b", "Northwind", (200, 718, 460, 734)),
                                                          text_field("a", "P-4471-B", (200, 736, 460, 750))])))
    lines = rasterizer.extract_pdf_lines(str(path), [1])[1]["lines"]
    assert [line.get("own", line["text"]) for line in lines] == ["Tag:", "P-4471-B", "Maker:", "Northwind", "Remarks:"]
    assert [line["text"] for line in lines if "own" in line] == ["Tag: P-4471-B", "Maker: Northwind"]


GAP = " " * 60           # some 200 points in Helvetica 12


def test_a_value_between_its_label_and_the_unit_stands_in_the_line(tmp_path):
    path = tmp_path / "form.pdf"
    path.write_bytes(form((["Shaft length" + GAP + "mm", "From" + GAP + "to" + GAP + "bar", "Maker of the pump"], [
        text_field("a", "32.5", (180, 738, 260, 750)), text_field("c", "9.75", (330, 722, 400, 734)), text_field("b", "4.25", (120, 722, 200, 734)),
        text_field("d", "Northwind", (180, 706, 260, 718))])))
    lines = rasterizer.extract_pdf_lines(str(path), [1])[1]["lines"]
    assert [line["text"] for line in lines] == ["Shaft length 32.5 mm", "From 4.25 to 9.75 bar", "Maker of the pump", "Maker of the pump: Northwind"]


@pytest.mark.parametrize("read, added", [("Shaft length 32.5 mm", 0), ("Shaft length | 32.5 | mm", 0), ("Shaft length mm", 1), ("Shaft length 82.5 mm", 1)])
def test_a_line_with_a_value_in_it_is_compared_as_the_reader_sees_it(tmp_path, store, read, added):
    lines = [*BODY[:20], "Shaft length" + GAP + "mm", "The maker is the company" + GAP + "since the first day of the plant"]
    y = 740 - 16 * 20
    fields = [text_field("a", "32.5", (180, y - 3, 260, y + 10)), text_field("b", "Northwind", (240, y - 19, 330, y - 6))]
    result = result_of(tmp_path, fields, [*BODY[:20], read, "The maker is the company Northwind since the first day of the plant"], lines)
    assert [m["text"] for m in result.processing_log["missing_text"] if m["added"]] == ["Shaft length 32.5 mm"] * added
    assert len(result.processing_log["missing_text"]) == added


@pytest.mark.parametrize("line, value", [("Q =" + GAP + "l/s", "32.5"), ("Class =" + GAP + "of the plant", "Exd")])
def test_a_value_behind_an_equal_sign_is_not_lost(tmp_path, store, line, value):
    y = 740 - 16 * 20
    text = text_of(result_of(tmp_path, [text_field("a", value, (120, y - 3, 200, y + 10))], [*BODY[:20], line.replace(GAP, " ")], [*BODY[:20], line]))
    assert line.replace(GAP, f" {value} ") in text


def test_a_word_in_the_middle_of_a_long_line_is_not_lost(tmp_path, store):
    lines = [*BODY[:20], "The maker is the company" + GAP + "since the first day of the plant"]
    y = 740 - 16 * 20
    text = text_of(result_of(tmp_path, [text_field("b", "Northwind", (240, y - 3, 330, y + 10))],
                             [*BODY[:20], "The maker is the company since the first day of the plant"], lines))
    assert "The maker is the company Northwind since the first day of the plant" in text


def lines_of(tmp_path, *fields, **more):
    path = tmp_path / "form.pdf"
    path.write_bytes(form((["Data sheet"], fields), **more))
    text = rasterizer.extract_pdf_pages(str(path))[0]
    return [line["text"] for line in rasterizer.extract_pdf_lines(str(path), [1])[1]["lines"]][1:], text


@pytest.mark.parametrize("part", [None, "null"], ids=["whole", "cut-out"])
def test_when_the_drawing_shows_another_text_the_value_is_not_added(tmp_path, part):
    lines, text = lines_of(tmp_path, {**text_field("Tag", "PUMP 12", PLACE), "look": b"BT /F1 12 Tf 2 20 Td [(OL) -20 (D 99)] TJ ET"}, acroform=part)
    assert lines == [] and "OLD 99" in text and "PUMP 12" not in text


@pytest.mark.parametrize("look", [b"BT /F1 12 Tf 2 20 Td (P) Tj 20 0 Td (-) Tj 20 0 Td (4471-B) Tj ET", b"BT /F1 12 Tf 2 20 Td <502D343437312D42> Tj ET",
                                  b"0 0 1 rg 0 0 9 9 re f"], ids=["one-box-for-each-letter", "hex", "no-text"])
def test_a_drawing_that_shows_the_value_or_says_nothing(tmp_path, look):
    lines, text = lines_of(tmp_path, {**text_field("Tag", "P-4471-B", PLACE), "look": look})
    assert lines == ["P-4471-B"] and "P-4471-B" in text


def test_hidden_fields_of_a_cut_out_page_stay_out(tmp_path):
    fields = [{**text_field("a", "SECRET-1", PLACE), "f": 2}, {**text_field("b", "SECRET-2", (200, 400, 460, 440)), "f": 32},
              {**text_field("c", "SECRET-3", (200, 300, 460, 340)), "f": 36}, text_field("d", "SECRET-4", (200, 200, 460, 240), PASSWORD, drawn=False)]
    for part in (None, "null"):
        assert max(drawn(tmp_path, form((["Data sheet"], [*fields, text_field("e", "Seen", (200, 100, 460, 140))]), acroform=part), fields[:3])) == 0
        lines, text = lines_of(tmp_path, *fields, text_field("e", "Seen", (200, 100, 460, 140)), acroform=part)
        assert lines == ["Seen"] and "SECRET" not in text


FORMS = pathlib.Path(__file__).parent / "fixtures" / "forms"        # made-up files


def test_a_cut_out_page_with_each_mark(tmp_path):
    """Hidden, "no view", print only and a password beside fields that everybody sees."""
    path = str(FORMS / "all-marks-no-form-entry.pdf")
    images, _, _ = rasterizer.prepare_pages(path, str(tmp_path / "out"))
    with Image.open(images[1][1]) as image:
        def ink(top):
            return sum(image.convert("L").crop([round(v * 200 / 72) for v in (152, top + 2, 368, top + 18)]).histogram()[:128])
        assert min(ink(top) for top in (16, 44)) > 20 and max(ink(top) for top in (72, 100, 128, 184, 212)) == 0
    text = rasterizer.extract_pdf_text(path) + str(rasterizer.extract_pdf_lines(path, [1]))
    assert "PUMP 12" in text and "SCREEN 5" in text and not re.search("SECRET [123]|KEY7", text)


def test_a_check_box_without_a_state_and_a_drawing_that_is_not_there(tmp_path):
    images, total, _ = rasterizer.prepare_pages(str(FORMS / "state-and-drawing-missing.pdf"), str(tmp_path / "out"))
    assert total == len(images) == 1 and images.notes == []
    assert "PUMP 12" in rasterizer.extract_pdf_text(str(FORMS / "state-and-drawing-missing.pdf"))


def test_the_chosen_row_of_a_list_is_the_value(tmp_path):
    rows = [f"Pump {n}" for n in range(60)]
    field = choice("List", "77", rows, PLACE, drawn=False)
    field["dict"] = field["dict"].replace("(Pump 41)", "[(77) (Pump 41)]")
    path = tmp_path / "form.pdf"
    path.write_bytes(form((["Data sheet"], [field]), need=True))
    assert [line["text"] for line in rasterizer.extract_pdf_lines(str(path), [1])[1]["lines"]] == ["Data sheet", "Pump 41"]


@pytest.mark.parametrize("value, look, lines", [
    ("112", "12", ["12"]), ("0.5", "5", ["5"]), ("-5", "5", ["5"]), ("0.5", "05", ["05"]),
    ("1250 kN", "250 kN", []), ("P-1012", "101", []), ("not released", "released", []), ("P-10", "P-101", []), ("Valve 1", "Valve 12", []),
    ("12.5 mm", "125 mm", []), ("PUMP 12", "PUMP", []), ("112 \xb0C", "12 \\260C", []), ("P-4471-B", "P-44", [])])
def test_an_old_drawing_that_is_a_part_of_the_value(tmp_path, value, look, lines):
    """Only what the reader sees counts: the value stands nowhere on the page."""
    found, text = lines_of(tmp_path, {**text_field("Tag", value, PLACE), "look": f"BT /F1 12 Tf 2 20 Td ({look}) Tj ET".encode()})
    assert found == lines and value not in text.split("\n")
    assert look.replace("\\260", "") in text.split("Data sheet")[1]


LONG = "PUMP HOUSE NORTH WITH THE FEEDER OF LINE 12 AND THE SPARE"


@pytest.mark.parametrize("shown, whole", [(LONG, True), (LONG[:25], True), (LONG[:27], False), ("PUMP HOUSE", False)])
def test_a_drawing_that_is_cut_because_the_box_is_small(tmp_path, shown, whole):
    """The beginning of the value fills the box, and it ends between two words."""
    field = {**text_field("Tag", LONG, (200, 500, 380, 520)), "look": f"BT /F1 12 Tf 2 5 Td ({shown}) Tj ET".encode()}
    lines, text = lines_of(tmp_path, field)
    assert lines == [LONG] * whole and (LONG in text) is whole


@pytest.mark.parametrize("value, look, whole", [
    ("Valve 1", b"BT /F1 12 Tf 2 26 Td (Valve 12) Tj 0 -14 Td (Pump 3) Tj ET", False), ("Valve 1", b"BT /F1 12 Tf 14 TL 2 26 Td (Pump 3) Tj T* [(Val) -9 (ve 1)] TJ ET", True),
    ("Valve 1", b"BT /F1 12 Tf 1 0 0 1 2 26 Tm (Valve) Tj 34 0 Td (1) Tj 1 0 0 1 2 12 Tm (Valve 12) Tj ET", True)], ids=["other", "whole-line", "two-parts"])
def test_the_chosen_row_is_a_whole_line_of_the_list(tmp_path, value, look, whole):
    lines, _ = lines_of(tmp_path, {**choice("List", value, ["Valve 1", "Valve 12", "Pump 3"], PLACE), "look": look})
    assert lines == [value] * whole


@pytest.mark.parametrize("value, look", [
    ("Stra\xdfe 5", b"(Stra\\337e 5) Tj"), ("Line (a) 7", b"(Line \\(a\\) 7) Tj"), ("First 71\nSecond 82", b"(First 71) Tj T* (Second 82) Tj"),
    ("1,250.5 kN", b"(1,250.5 kN) Tj"), ("PUMP 12", b"(PUMP) Tj 40 0 Td (12) Tj"), ("PUMP 12", b"(PUMP ) Tj <3132> Tj")])
def test_the_same_text_in_another_way_of_writing(tmp_path, value, look):
    lines, _ = lines_of(tmp_path, {**text_field("Tag", value, PLACE), "look": b"BT /F1 12 Tf 14 TL 2 20 Td " + look + b" ET"})
    assert lines == value.split("\n")
