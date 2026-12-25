"""LibreOffice must not replace an unknown font by one with other widths.

Calibri, the usual font of Word and PowerPoint, is not free, so it is in no
image. fontconfig then gave "Liberation Mono": LibreOffice took the widths of
one font and the letters of another. "Sales" became "Sal es", and in "OL-3391"
the letters stood on each other and were read as "QL-3391"."""

import os
import pathlib
import re
import shutil
import subprocess
import unicodedata
import zipfile

import pytest

from app import rasterizer

needs_fonts = pytest.mark.skipif(
    not shutil.which("fc-match") or "Liberation Sans" not in subprocess.run(
        ["fc-list"], capture_output=True, text=True).stdout, reason="needs fontconfig and the Liberation fonts")


def _match(font, tmp_path):
    env = {**os.environ, "FONTCONFIG_FILE": rasterizer.font_rules(str(tmp_path))}
    return re.search(r'"([^"]+)"', subprocess.run(["fc-match", font], capture_output=True, text=True, env=env).stdout)[1]


@needs_fonts
@pytest.mark.parametrize("font", ["Calibri", "Calibri Light", "Cambria", "Aptos", "Segoe UI", "Some Unknown Font"])
def test_an_unknown_font_is_not_replaced_by_a_typewriter_font(tmp_path, font):
    assert "Mono" not in _match(font, tmp_path)


@needs_fonts
@pytest.mark.parametrize("font, wanted", [("Courier New", "Liberation Mono"), ("Consolas", "Liberation Mono"),
                                          ("Lucida Console", "Liberation Mono"), ("Arial", "Liberation Sans"),
                                          ("Times New Roman", "Liberation Serif")])
def test_a_font_with_a_good_replacement_keeps_it(tmp_path, font, wanted):
    assert _match(font, tmp_path) == wanted


def test_the_rules_keep_the_rules_of_the_system(tmp_path, monkeypatch):
    monkeypatch.setenv("FONTCONFIG_FILE", "/opt/our fonts/a&b.conf")
    text = open(rasterizer.font_rules(str(tmp_path)), encoding="utf-8").read()
    assert "/opt/our fonts/a&amp;b.conf</include>" in text and "/etc/fonts/fonts.conf" not in text
    monkeypatch.delenv("FONTCONFIG_FILE")
    assert "/etc/fonts/fonts.conf</include>" in open(rasterizer.font_rules(str(tmp_path)), encoding="utf-8").read()


def test_libreoffice_gets_the_rules(tmp_path, monkeypatch):
    """A stand-in for LibreOffice writes down which rules it was given."""
    seen = tmp_path / "seen.txt"
    program = tmp_path / "office"
    program.write_text(f'#!/bin/sh\ncat "$FONTCONFIG_FILE" > "{seen}"\necho %%EOF > "$6/a.pdf"\n')
    program.chmod(0o755)
    rasterizer.run_libreoffice("pdf", str(tmp_path / "a.docx"), str(tmp_path), timeout=30, binary=str(program))
    assert "Calibri" in seen.read_text()


def test_a_fixed_width_font_has_its_own_rule(tmp_path):
    """The rules of the system give Consolas the right font only by its class. That
    is not enough for LibreOffice: "OL-3391" in Consolas had the same fault."""
    text = open(rasterizer.font_rules(str(tmp_path)), encoding="utf-8").read()
    for name in ("Consolas", "Lucida Console", "Cascadia Code", "DejaVu Sans Mono"):
        assert f"<family>{name}</family>\n    <accept><family>Liberation Mono</family>" in text


@pytest.mark.parametrize("fonts, good", [("Liberation Sans\n", True), ("Carlito,Carlito Regular\n", True),
                                         ("DejaVu Sans Mono\nLiberation Mono\n", False), ("", False)])
def test_the_start_names_a_missing_font(tmp_path, monkeypatch, caplog, fonts, good):
    program = tmp_path / "fc-list"
    program.write_text(f"#!/bin/sh\nprintf '%s' '{fonts}'\n")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    rasterizer.warn_without_fonts()
    assert ("no font for Office files" not in caplog.text) == good
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    rasterizer.warn_without_fonts()             # no fontconfig: no error


LANGUAGES = {
    "ja": "ポンプの流量は毎分1080リットルです。", "zh-cn": "泵的流量为每分钟1080升。", "ko": "펌프 유량은 분당 1080리터입니다.",
    "ar": "معدل تدفق المضخة 1080 لترا في الدقيقة", "th": "อัตราการไหลของปั๊ม 1080 ลิตรต่อนาที",
    "hi": "पंप की प्रवाह दर 1080 लीटर प्रति मिनट है", "he": "קצב הזרימה של המשאבה 1080 ליטר לדקה",
    "ru": "Подача насоса 1080 л/мин", "el": "Παροχή αντλίας 1080 λίτρα ανά λεπτό"}


OPEN = "http://schemas.openxmlformats.org/"


def word_document(path, paragraphs):
    kind = "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", f'<Types xmlns="{OPEN}package/2006/content-types"><Default Extension="rels" '
                   'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   f'<Override PartName="/word/document.xml" ContentType="{kind}"/></Types>')
        z.writestr("_rels/.rels", f'<Relationships xmlns="{OPEN}package/2006/relationships"><Relationship Id="r1" '
                   f'Type="{OPEN}officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
        z.writestr("word/document.xml", f'<w:document xmlns:w="{OPEN}wordprocessingml/2006/main"><w:body>'
                   + "".join(f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>" for text in paragraphs) + "</w:body></w:document>")


def _has_font(language):
    return bool(shutil.which("fc-list")) and bool(
        subprocess.run(["fc-list", f":lang={language}"], capture_output=True, text=True).stdout.strip())


@pytest.mark.skipif(not (shutil.which("libreoffice") or shutil.which("soffice")), reason="needs LibreOffice")
@pytest.mark.parametrize("language", LANGUAGES)
def test_the_letters_of_each_script_reach_the_page(tmp_path, language):
    """LibreOffice leaves a letter without a font out of the page and out of the PDF text."""
    if not _has_font(language):
        pytest.skip(f"no font for {language}")
    import pypdfium2
    path = tmp_path / "a.docx"
    word_document(path, [LANGUAGES[language]])
    page = pypdfium2.PdfDocument(rasterizer.convert_office_to_pdf(str(path), str(tmp_path)))[0]
    drawn = set(unicodedata.normalize("NFKC", page.get_textpage().get_text_range()))
    assert {c for c in LANGUAGES[language] if c.isalpha()} <= drawn


def test_the_image_has_a_font_for_each_script():
    """The release image and the steps for Alpine install the fonts and the rule that
    keeps the pages of English documents as they are."""
    root = pathlib.Path(__file__).parents[1]
    image, readme = (root / "docker/Dockerfile.server").read_text(), (root / "README.md").read_text()
    for package in ("fonts-liberation", "fonts-noto-cjk", "fonts-noto-core", "59-shrew-fonts.conf"):
        assert package in image and package in readme
    for package in ("ttf-liberation", "font-noto-cjk", "font-noto-arabic", "font-noto-thai", "font-noto-devanagari"):
        assert package in readme


def test_the_image_builds_its_own_small_opencv():
    """The OpenCV wheel of PyPI brings its own FFmpeg and OpenSSL. They must not come back."""
    root = pathlib.Path(__file__).parents[1]
    image, script = (root / "docker/Dockerfile.server").read_text(), (root / "docker/build_opencv.sh").read_text()
    lock = (root / "docker/requirements.lock").read_text()
    version = next(line.split("==")[1] for line in lock.splitlines() if line.startswith("opencv-python-headless=="))
    assert f"\nVERSION={version}\n" in script and "sha256sum -c" in script and "BUILD_LIST=core,imgproc,python3" in script
    # Its wheel is installed before the server, so pip does not get the one from PyPI.
    assert 0 < image.index("build_opencv.sh /wheels") < image.index("/wheels/*.whl") < image.index("pip install -c requirements.lock .[")
    assert "libavcodec" in image and "opencv*.libs" in image        # the build stops when they are there
