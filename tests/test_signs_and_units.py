"""Text that a number format or a symbol font holds. "P-042" can be stored as 42, and "→" as the letter à."""

import zipfile

import pytest
from openpyxl import Workbook
from openpyxl.styles import Font

from app import symbols
from app.spreadsheet_extract import _cell_text


def cell(value, code="General", font=None):
    c = Workbook().active["A1"]
    c.value, c.number_format = value, code
    if font:
        c.font = Font(name=font)
    return c


@pytest.mark.parametrize("value, code, right", [
    (42, '"P-"000', "P-042"),
    (1058.5, '"EUR" #,##0.00', "EUR 1058.50"),
    (18.5, '0.0" mm"', "18.5 mm"),
    (-18.5, '0.0" mm"', "-18.5 mm"),
    (18.5, r"0.0\ \m\m", "18.5 mm"),
    (7, 'General" pcs"', "7 pcs"),
    (0.5, '0%" of load"', "50% of load"),
    (5, '"Rev "0;"none"', "Rev 5"),
    # The value is shown divided by 1000: "88000k" would be a wrong number.
    (88000, '#,##0,"k"', "88000"),
    (2500000, '0.0,," M"', "2500000.0"),
    # Another text for some values only: not sure, so the bare value.
    (5, '[>=1000]0" big";0" small"', "5"),
    (-5, '0" up";0" down"', "-5"),
    # No text: blanks, signs, the known currency forms.
    (5, '"$"#,##0.00', "$5.00"),
    (5, '0" "', "5"),
    (742, "00000", "00742"),
])
def test_the_text_of_a_number_format_is_kept(value, code, right):
    assert _cell_text(cell(value, code)) == right


@pytest.mark.parametrize("font, stored, right", [
    ("Symbol", "W", "Ω"), ("Symbol", "\uf057", "Ω"), ("Symbol", "£", "≤"), ("Wingdings", "ü", "✓"),
    ("Wingdings", "à", "→"), ("wingdings", "û", "✗"), ("Arial", "W", "W"), ("Wingdings", "Yes", "Yes"),
    ("Wingdings 2", "P", "✓"), ("Wingdings 2", "R", "☑"), ("Wingdings 2", "£", "☐"), ("Wingdings 2", "l", "③"),
    ("Wingdings", "\uf083", "③"), ("Wingdings 3", "g", "→"), ("Webdings", "a", "✓"), ("Webdings", "r", "✗"),
    ("Webdings", "Yes", "Yes"),
])
def test_a_sign_in_a_cell(font, stored, right):
    assert _cell_text(cell(stored, font=font)) == right


W = '<w:r><w:rPr><w:rFonts w:ascii="{0}" w:hAnsi="{0}"/><w:b/></w:rPr><w:t xml:space="preserve">{1}</w:t></w:r>'
A = '<a:r><a:rPr lang="en"><a:{2} typeface="{0}" pitchFamily="2"/></a:rPr><a:t>{1}</a:t></a:r>'


@pytest.mark.parametrize("before, after", [
    (W.format("Wingdings", "à"), ">→</w:t>"),
    (W.format("Symbol", "W"), ">Ω</w:t>"),
    (W.format("Webdings", "a"), ">✓</w:t>"),
    (A.format("Wingdings 2", "P", "latin"), "<a:t>✓</a:t>"),
    (W.format("Symbol", "m &lt; b"), ">μ &lt; β</w:t>"),
    ('<w:r><w:sym w:font="Symbol" w:char="F061"/></w:r>', "<w:r><w:t>α</w:t></w:r>"),
    (A.format("Wingdings", "à", "latin"), "<a:t>→</a:t>"),
    (A.format("Wingdings", "à ", "sym"), "<a:t>→ </a:t>"),        # the arrow that PowerPoint makes of "-->"
])
def test_a_sign_in_a_run_is_written_as_unicode(before, after):
    out = symbols.with_signs(before.encode()).decode()
    assert after in out and "dings" not in out and "Symbol" not in out


@pytest.mark.parametrize("same", [
    '<w:r><w:sym w:font="Wingdings" w:char="F0FF"/></w:r>', W.format("Arial", "à"), W.format("Wingdings", "Yes, of course"),
    A.format("Wingdings", "à la carte", "sym"),                    # normal text beside an old font name
    A.format("Wingdings", "l", "sym"),
])
def test_other_text_stays(same):
    assert symbols.with_signs(same.encode()).decode() == same


@pytest.mark.parametrize("name, part, xml", [("a.docx", "word/document.xml", W), ("a.pptx", "ppt/slides/slide1.xml", A)])
def test_libreoffice_gets_a_copy_with_the_signs(tmp_path, monkeypatch, name, part, xml):
    from app import rasterizer
    with zipfile.ZipFile(tmp_path / name, "w") as z:
        z.writestr(part, xml.format("Wingdings", "à", "latin"))
    seen = []

    def fake(convert_to, src, outdir, **kwargs):
        seen.append(zipfile.ZipFile(src).read(part).decode())
        (tmp_path / "a.pdf").write_bytes(b"%PDF")
    monkeypatch.setattr(rasterizer, "run_libreoffice", fake)
    rasterizer.convert_office_to_pdf(str(tmp_path / name), str(tmp_path))
    assert "→" in seen[0]


ODF = ('<office:font-face-decls><style:font-face style:name="Wingdings1" svg:font-family="Wingdings"/>'
       '<style:font-face style:name="Arial" svg:font-family="&apos;Liberation Sans&apos;"/></office:font-face-decls>'
       '<style:style style:name="T1" style:family="text"><style:text-properties style:font-name="Wingdings1" fo:font-size="12pt"/></style:style>'
       '<style:style style:name="T2" style:family="text"><style:text-properties fo:font-family="Symbol" style:font-charset="x-symbol"/></style:style>'
       '<style:style style:name="T3" style:family="text"><style:text-properties style:font-name="Arial"/></style:style>'
       '<text:p text:style-name="P1">Seal: <text:span text:style-name="{0}">{1}</text:span></text:p>')


@pytest.mark.parametrize("style, stored, right", [
    ("T1", "ü", "✓"), ("T1", "\uf0fc", "✓"), ("T2", "W", "Ω"), ("T2", "a &lt; b", "α &lt; β"),
    ("T3", "ü", "ü"), ("T1", "Yes", "Yes"), ("T9", "ü", "ü"),
])
def test_a_sign_in_an_open_document(style, stored, right):
    out = symbols.with_signs(ODF.format(style, stored).encode()).decode()
    assert f">{right}</text:span>" in out and out.count("<style:style ") == 3


def test_an_old_slide_file_is_read_with_its_signs(tmp_path, monkeypatch):
    """A .ppt has no XML: LibreOffice writes it as .odp, and the signs are set there."""
    from app import rasterizer
    (tmp_path / "a.ppt").write_bytes(b"\xd0\xcf\x11\xe0" + "Wingdings".encode("utf-16-le"))
    (tmp_path / "b.ppt").write_bytes(b"\xd0\xcf\x11\xe0" + "Arial".encode("utf-16-le"))
    calls = []

    def fake(convert_to, src, outdir, **kwargs):
        calls.append(convert_to.split(":")[0])
        stem = src.rsplit("/", 1)[1][0]
        if convert_to == "odp":
            with zipfile.ZipFile(f"{outdir}/{stem}.odp", "w") as z:
                z.writestr("content.xml", ODF.format("T1", "ü"))
            return
        if src.endswith(".odp"):
            assert "✓" in zipfile.ZipFile(src).read("content.xml").decode()
            calls.append("signs")
        (tmp_path / f"{stem}.pdf").write_bytes(b"%PDF")
    monkeypatch.setattr(rasterizer, "run_libreoffice", fake)
    rasterizer.convert_office_to_pdf(str(tmp_path / "a.ppt"), str(tmp_path))
    assert calls == ["odp", "pdf", "signs"]
    calls.clear()
    rasterizer.convert_office_to_pdf(str(tmp_path / "b.ppt"), str(tmp_path))
    assert calls == ["pdf"]                 # no symbol font: no second conversion
