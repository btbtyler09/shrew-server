"""Speaker notes and hidden slides: text that the page picture does not show."""

import zipfile

import pytest

from app import ooxml, rasterizer
from tests.test_missing_text import BODY, Client, _convert, _pdf, _reply, production_contract  # noqa: F401

P = "http://schemas.openxmlformats.org/presentationml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
RELS = '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{}</Relationships>'


def _rel(id, kind, target):
    return f'<Relationship Id="{id}" Type="{R}/{kind}" Target="{target}"/>'


def _shape(kind, *lines):
    text = "".join(f"<a:p><a:r><a:t>{line}</a:t></a:r></a:p>" for line in lines)
    return f'<p:sp><p:nvSpPr><p:nvPr><p:ph type="{kind}"/></p:nvPr></p:nvSpPr><p:txBody>{text}</p:txBody></p:sp>'


# LibreOffice writes the page number of an old .ppt file into the notes themselves.
NUMBER = '</a:t></a:r></a:p><a:p><a:fld id="{1}" type="slidenum"><a:t>&lt;number&gt;</a:t></a:fld></a:p><a:p><a:r><a:t>'


def _slides(path, slides, strict=False, comments=None):
    """A .pptx with (notes, hidden) for each slide; the files stand in reverse order."""
    ns = f'xmlns:p="{P}" xmlns:a="{A}" xmlns:r="{R}"'
    files = {"ppt/presentation.xml": f"<p:presentation {ns}><p:sldIdLst>" + "".join(
        f'<p:sldId id="{255 + n}" r:id="r{n}"/>' for n in range(1, len(slides) + 1)) + "</p:sldIdLst></p:presentation>"}
    file = {n: len(slides) + 1 - n for n in range(1, len(slides) + 1)}
    files["ppt/_rels/presentation.xml.rels"] = RELS.format("".join(_rel(f"r{n}", "slide", f"slides/slide{f}.xml") for n, f in file.items()))
    for n, (notes, hidden) in enumerate(slides, start=1):
        files[f"ppt/slides/slide{file[n]}.xml"] = f'<p:sld {ns}{" show=" + chr(34) + "0" + chr(34) if hidden else ""}/>'
        if notes:
            files[f"ppt/slides/_rels/slide{file[n]}.xml.rels"] = RELS.format(_rel("r1", "notesSlide", f"../notesSlides/n{n}.xml"))
            files[f"ppt/notesSlides/n{n}.xml"] = (f"<p:notes {ns}><p:cSld><p:spTree>" + _shape("body", *notes)
                                                 + _shape("sldNum", "7") + _shape("hdr", "Every page") + "</p:spTree></p:cSld></p:notes>")
    for n, text in (comments or {}).items():
        files[f"ppt/slides/_rels/slide{file[n]}.xml.rels"] = RELS.format(_rel("c1", "comments", f"../comments/c{n}.xml"))
        files[f"ppt/comments/c{n}.xml"] = f"<p:cmLst {ns}>{text}</p:cmLst>"
    with zipfile.ZipFile(path, "w") as z:
        for name, text in files.items():
            if strict:
                text = text.replace("http://schemas.openxmlformats.org/", "http://purl.oclc.org/ooxml/")
            z.writestr(name, text)
    return path


SLIDES = [(["Ask for the crane." + NUMBER, "Order OL-3391 costs 48,200."], False), ([], True), ([], False)]


@pytest.mark.parametrize("strict", [False, True])
def test_notes_are_read_in_the_order_of_the_slides(tmp_path, strict):
    assert ooxml.slide_notes(str(_slides(tmp_path / "a.pptx", SLIDES, strict))) == [
        {"notes": "Ask for the crane.\nOrder OL-3391 costs 48,200.", "hidden": False, "comments": []},
        {"notes": "", "hidden": True, "comments": []}, {"notes": "", "hidden": False, "comments": []}]


@pytest.fixture
def office(monkeypatch):
    """A stand-in for LibreOffice: a PDF with three pages."""
    asked = []

    def run(convert_to, src, outdir, **kwargs):
        from pathlib import Path
        asked.append(convert_to)
        _pdf(Path(outdir) / f"{Path(src).stem}.pdf", [BODY, BODY, BODY])
    monkeypatch.setattr(rasterizer, "run_libreoffice", run)
    return asked


def test_notes_and_hidden_slides_are_in_the_answer(tmp_path, office):
    answer = _convert(_slides(tmp_path / "a.pptx", SLIDES), tmp_path, Client(_reply(BODY)))
    first, second, third = answer["markdown"].split("</page ")[:3]
    assert "## Speaker notes" in first and "Order OL-3391 costs 48,200." in first
    assert "This slide is hidden in the presentation." in second
    assert "Speaker notes" not in second + third.split(">", 1)[1] and "Every page" not in answer["markdown"]
    assert "ExportHiddenSlides" in office[0]
    assert answer["processing_log"]["content_cut"] == []


def test_notes_that_cannot_be_read_cost_no_slide_and_are_named(tmp_path, office):
    (tmp_path / "a.pptx").write_bytes(b"not a zip file")
    answer = _convert(tmp_path / "a.pptx", tmp_path, Client(_reply(BODY)))
    assert BODY[0] in answer["markdown"]
    assert answer["processing_log"]["content_cut"] == [{"sheet": None, "what": "speaker_notes", "kept": 0, "total": 1}]


def test_comments_on_a_slide_are_in_the_answer(tmp_path, office):
    old = "<p:cm authorId=\"0\"><p:text>Is 08:50 right?</p:text></p:cm>"
    new = "<p:cm><p:txBody><a:p><a:r><a:t>Bench IB-1l </a:t></a:r><a:r><a:t>is free.</a:t></a:r></a:p></p:txBody></p:cm>"
    answer = _convert(_slides(tmp_path / "a.pptx", [([], False)] * 3, comments={2: old + new}), tmp_path, Client(_reply(BODY)))
    page = answer["markdown"].split("<page 2>")[1].split("</page 2>")[0]
    assert "## Comments" in page and "Is 08:50 right?" in page and "Bench IB-1l is free." in page


def test_a_word_file_has_no_notes(tmp_path, office):
    with zipfile.ZipFile(tmp_path / "a.docx", "w") as z:
        z.writestr("word/document.xml", "<document/>")
    answer = _convert(tmp_path / "a.docx", tmp_path, Client(_reply(BODY)))
    assert office == ["pdf"] and answer["processing_log"]["content_cut"] == []


def test_a_mail_says_that_its_attachments_are_not_converted(tmp_path):
    from email.message import EmailMessage

    from app.text_extract import extract_eml
    inner, mail = EmailMessage(), EmailMessage()
    inner["Subject"] = "Old mail"
    inner.set_content("Old text.")
    mail["Subject"] = "Quotation"
    mail.set_content("The quotation is attached.")
    mail.add_attachment(b"%PDF", maintype="application", subtype="pdf", filename="quotation.pdf")
    mail.add_attachment(inner)
    (tmp_path / "a.eml").write_bytes(bytes(mail))
    out = extract_eml(str(tmp_path / "a.eml"))
    assert "**Attachments (content not converted):** quotation.pdf\n" in out and out.endswith("**Subject:** Old mail\n\nOld text.")


def test_a_part_with_a_huge_declared_size_is_not_read(tmp_path, office, monkeypatch):
    """Packed small, unpacked huge: the notes are left out and named, the slides stay."""
    path = _slides(tmp_path / "a.pptx", SLIDES)
    with zipfile.ZipFile(path, "a", zipfile.ZIP_DEFLATED) as z:
        z.writestr("ppt/notesSlides/n1.xml", b"<a>" + b" " * (ooxml.MAX_PART_BYTES + 1) + b"</a>")
    assert path.stat().st_size < 200_000
    answer = _convert(path, tmp_path, Client(_reply(BODY)))
    assert BODY[0] in answer["markdown"]
    assert [c["what"] for c in answer["processing_log"]["content_cut"]] == ["speaker_notes"]
