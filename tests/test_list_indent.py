"""Bullets of slides with a positive first-line indent: LibreOffice 26.2 printed
"•Baseline" without a space, and 38 % of such lines were no list items any more."""
import zipfile

import pytest

from app import rasterizer, word_text

NS = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
BULLET = '<a:buChar char="•"/>'


def slide(line: str, place: str = "") -> bytes:
    return (f'<p:sld {NS}><p:sp><p:nvPr>{place}</p:nvPr><p:txBody><a:p>{line}<a:r><a:t>Baseline</a:t></a:r></a:p>'
            '</p:txBody></p:sp></p:sld>').encode()


@pytest.mark.parametrize("place", ["", '<p:ph type="body"/>'])
def test_the_bullet_is_at_the_margin_and_the_text_after_it(place):
    old = slide(f'<a:pPr marL="457200" lvl="1" indent="182880">{BULLET}</a:pPr>', place)
    new = slide(f'<a:pPr marL="640080" lvl="1" indent="-182880">{BULLET}</a:pPr>', place)
    assert word_text.with_hanging_bullets(old) == new
    assert word_text.with_hanging_bullets(new) == new


def test_a_list_that_has_its_bullet_from_the_layout():
    old = slide('<a:pPr marL="0" indent="182880"/>', '<p:ph idx="1"/>')
    assert word_text.with_hanging_bullets(old) == slide('<a:pPr marL="182880" indent="-182880"/>', '<p:ph idx="1"/>')


@pytest.mark.parametrize("line, place", [
    ('<a:pPr marL="0" indent="182880"/>', ""),                              # a text box: the first line of a paragraph
    ('<a:pPr marL="0" indent="182880"/>', '<p:ph type="title"/>'),
    ('<a:pPr marL="0" indent="182880"><a:buNone/></a:pPr>', '<p:ph idx="1"/>'),
    (f'<a:pPr marL="342900" indent="-342900">{BULLET}</a:pPr>', ""),        # the normal list
    (f'<a:pPr marL="0" indent="0">{BULLET}</a:pPr>', ""),
    (f'<a:pPr indent="182880">{BULLET}</a:pPr>', ""),                       # the margin is in the layout
])
def test_all_other_lines_stay_as_they_are(line, place):
    assert word_text.with_hanging_bullets(slide(line, place)) == slide(line, place)


def test_only_a_file_with_such_a_line_is_copied(tmp_path):
    for name, indent, copied in (("a.pptx", 182880, True), ("b.pptx", -182880, False)):
        with zipfile.ZipFile(tmp_path / name, "w") as z:
            z.writestr("ppt/slides/slide1.xml", slide(f'<a:pPr marL="457200" indent="{indent}">{BULLET}</a:pPr>'))
        path = rasterizer._copy_to_print(str(tmp_path / name), str(tmp_path))
        assert (path != str(tmp_path / name)) is copied
        if copied:
            assert b'marL="640080" indent="-182880"' in zipfile.ZipFile(path).read("ppt/slides/slide1.xml")


def test_when_the_copy_fails_the_file_itself_is_printed(tmp_path, monkeypatch):
    path = tmp_path / "a.pptx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("ppt/slides/slide1.xml", slide(f'<a:pPr marL="457200" indent="182880">{BULLET}</a:pPr>'))
    before = path.read_bytes()

    def fails(data):
        raise ValueError("x")
    monkeypatch.setattr(word_text, "with_hanging_bullets", fails)
    assert rasterizer._copy_to_print(str(path), str(tmp_path)) == str(path)
    assert path.read_bytes() == before
