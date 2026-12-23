"""LibreOffice must not replace an unknown font by one with other widths.

Calibri, the usual font of Word and PowerPoint, is not free, so it is in no
image. fontconfig then gave "Liberation Mono": LibreOffice took the widths of
one font and the letters of another. "Sales" became "Sal es", and in "OL-3391"
the letters stood on each other and were read as "QL-3391"."""

import os
import re
import shutil
import subprocess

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
    program.write_text(f'#!/bin/sh\ncat "$FONTCONFIG_FILE" > "{seen}"\n')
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
