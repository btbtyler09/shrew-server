"""LibreOffice leaves out a letter that no font has: not on the page, not in the PDF. The file still has it."""

import shutil
import zipfile
from pathlib import Path

import pytest

from app import rasterizer, undrawn
from tests.test_missing_text import BODY, Client, _convert, _pdf, _reply, production_contract  # noqa: F401
from tests.test_word_changes import docx, odt, para, run

A = "http://schemas.openxmlformats.org/drawingml/2006/main"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
RELS = "http://schemas.openxmlformats.org/package/2006/relationships"
JAPANESE, KOREAN = "ポンプの流量は毎分1080リットルです。", "펌프 유량은 분당 1080리터입니다."


def rels(*targets):
    return f'<Relationships xmlns="{RELS}">' + "".join(
        f'<Relationship Id="r{n}" Type="{R}/{kind}" Target="{to}"/>' for n, (kind, to) in enumerate(targets, 1)) + "</Relationships>"


def pptx(path, slides, more=None):
    files = {"ppt/presentation.xml": f'<p:presentation xmlns:p="{P}" xmlns:r="{R}"><p:sldIdLst>'
             + "".join(f'<p:sldId r:id="r{n}"/>' for n in range(1, len(slides) + 1)) + "</p:sldIdLst></p:presentation>",
             "ppt/_rels/presentation.xml.rels": rels(*(("slide", f"slides/slide{n}.xml") for n in range(1, len(slides) + 1)))}
    for n, texts in enumerate(slides, 1):
        body = "".join(f"<a:p><a:r><a:t>{t}</a:t></a:r></a:p>" for t in texts)
        files[f"ppt/slides/slide{n}.xml"] = f'<p:sld xmlns:p="{P}" xmlns:a="{A}"><p:txBody>{body}</p:txBody></p:sld>'
    with zipfile.ZipFile(path, "w") as z:
        for name, text in {**files, **(more or {})}.items():
            z.writestr(name, text)
    return path


@pytest.fixture
def office(monkeypatch):
    """A stand-in for LibreOffice without a font for Asia: the PDF has the English text only."""
    def fake(convert_to, src, outdir, **kwargs):
        kind = convert_to.split(":")[0]
        if kind != "pdf":
            shutil.copy(Path(src).with_suffix(".new"), Path(outdir) / f"{Path(src).stem}.{kind}")
        else:
            _pdf(Path(outdir) / f"{Path(src).stem}.pdf", [BODY, BODY])
    monkeypatch.setattr(rasterizer, "run_libreoffice", fake)


def body(*texts):
    return "".join(para(run(t)) for t in texts)


def test_text_without_a_font_is_added_and_named(tmp_path, office):
    answer = _convert(docx(tmp_path / "a.docx", body(*BODY, JAPANESE)), tmp_path, Client(_reply(BODY)))
    assert JAPANESE in answer["markdown"]
    log = answer["processing_log"]
    assert [m for m in log["missing_text"] if m["text"] == JAPANESE] == [
        {"page": 1, "text": JAPANESE, "added": True, "page_estimated": True}]
    assert log["letters_without_font"]["paragraphs"] == 1
    assert {"KATAKANA", "HIRAGANA", "CJK"} == set(log["letters_without_font"]["scripts"])


def test_a_slide_gets_its_own_text(tmp_path, office):
    answer = _convert(pptx(tmp_path / "a.pptx", [BODY, [*BODY, KOREAN]]), tmp_path, Client(_reply(BODY)))
    first, second = answer["markdown"].split("</page 1>")
    assert KOREAN in second and KOREAN not in first
    assert not any("page_estimated" in m for m in answer["processing_log"]["missing_text"])    # a slide is a page


def test_a_file_with_all_its_letters_on_the_page_gets_nothing(tmp_path, office):
    answer = _convert(docx(tmp_path / "a.docx", body(*BODY)), tmp_path, Client(_reply(BODY)))
    assert "letters_without_font" not in answer["processing_log"]


def test_a_letter_that_the_model_read_was_drawn(tmp_path, office):
    """The text of a PDF can lack a letter that is on the picture."""
    answer = _convert(docx(tmp_path / "a.docx", body(*BODY, KOREAN)), tmp_path, Client(_reply([*BODY, KOREAN])))
    assert answer["markdown"].count(KOREAN) == 2            # once on each page, from the model
    assert "letters_without_font" not in answer["processing_log"]


def test_the_check_adds_nothing_in_report_mode_and_can_be_off(tmp_path, office, monkeypatch):
    path = docx(tmp_path / "a.docx", body(*BODY, KOREAN))
    monkeypatch.setenv("SHREW_MISSING_TEXT", "report")
    answer = _convert(path, tmp_path, Client(_reply(BODY)))
    assert KOREAN not in answer["markdown"] and answer["processing_log"]["letters_without_font"]["paragraphs"] == 1
    monkeypatch.setenv("SHREW_MISSING_TEXT", "0")
    assert "letters_without_font" not in _convert(path, tmp_path, Client(_reply(BODY)))["processing_log"]


def test_a_file_that_cannot_be_read_costs_nothing(tmp_path, office):
    (tmp_path / "a.docx").write_bytes(b"not a zip file")
    assert BODY[0] in _convert(tmp_path / "a.docx", tmp_path, Client(_reply(BODY)))["markdown"]


def found(path, drawn="", pages=None):
    return [(f["page"], f["text"]) for f in undrawn.find(str(path), drawn, pages or {1: drawn})]


@pytest.mark.parametrize("text", ["\uf0b7 \uf0fc item", "✓ → ☑ • ■ ℃ € ± ½ ²", "ＡＢＣ １２ ﬁne", "x = 5 µm² 😀"])
def test_signs_bullets_and_private_characters_are_no_letters(tmp_path, text):
    assert found(docx(tmp_path / "a.docx", body(text)), "a µ") == []


@pytest.mark.parametrize("text, drawn", [("Größe", "GRÖSSE"), ("e\u0301te\u0301", "été"), ("سلام", "\ufeb3\ufefc\ufee1"), ("㈱ 한", "(株) 한")])
def test_other_forms_of_the_same_letter_count(tmp_path, text, drawn):
    assert found(docx(tmp_path / "a.docx", body(text)), drawn) == []


def test_hidden_and_deleted_text_and_comments_are_not_expected_on_the_page(tmp_path):
    hidden = f'<w:p><w:r><w:rPr><w:vanish/></w:rPr><w:t>{KOREAN}</w:t></w:r></w:p>'
    shown = f'<w:p><w:r><w:rPr><w:vanish w:val="0"/></w:rPr><w:t>{JAPANESE}</w:t></w:r></w:p>'
    path = docx(tmp_path / "a.docx", hidden + para(run(KOREAN, "delText")) + shown, {"word/comments.xml": "<c>한</c>"})
    assert found(path) == [(1, JAPANESE)]
    note = f'<text:p>a<office:annotation><text:p>{KOREAN}</text:p></office:annotation>b</text:p>'
    assert found(odt(tmp_path / "a.odt", note + f"<text:h>{JAPANESE}</text:h>")) == [(1, JAPANESE)]


def test_headers_footnotes_and_charts_are_read(tmp_path):
    c = "http://schemas.openxmlformats.org/drawingml/2006/chart"
    chart = f'<c:chartSpace xmlns:c="{c}"><c:cat><c:strCache><c:pt><c:v>{KOREAN}</c:v></c:pt></c:strCache></c:cat></c:chartSpace>'
    path = docx(tmp_path / "a.docx", body("a"), {
        "word/header1.xml": f'<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">{body("水")}</w:hdr>',
        "word/_rels/document.xml.rels": rels(("chart", "charts/chart1.xml")), "word/charts/chart1.xml": chart})
    assert [t for _, t in found(path)] == [KOREAN, "水"]
    slides = pptx(tmp_path / "a.pptx", [["a"], ["b"]], {
        "ppt/slides/_rels/slide2.xml.rels": rels(("chart", "../charts/chart1.xml")), "ppt/charts/chart1.xml": chart})
    assert found(slides) == [(2, KOREAN)]


def test_a_paragraph_gets_the_page_of_the_text_before_it(tmp_path):
    first, second = "The first page has this line.", "The second page has another line."
    path = docx(tmp_path / "a.docx", body(first, "水", second, "火"))
    assert found(path, first + second, {1: first, 2: second}) == [(1, "水"), (2, "火")]


def test_the_start_names_the_languages_without_a_font(tmp_path, monkeypatch, caplog):
    program = tmp_path / "fc-list"
    program.write_text('#!/bin/sh\ncase "$1" in :lang=ja) ;; :lang=*) echo font;; *) echo "Liberation Sans";; esac\n')
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    rasterizer.warn_without_fonts()
    assert "Japanese" in caplog.text and "Korean" not in caplog.text and "no font for Office files" not in caplog.text


@pytest.mark.parametrize("value, hidden", [("0", False), ("false", False), ("off", False), ("1", True), ("true", True), ("on", True)])
def test_the_switch_of_hidden_word_text_has_six_values(value, hidden):
    import xml.etree.ElementTree as ET
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    run = ET.fromstring(f'<w:r xmlns:w="{w}"><w:rPr><w:vanish w:val="{value}"/></w:rPr><w:t>A</w:t></w:r>')
    assert undrawn._is_hidden(run) is hidden
