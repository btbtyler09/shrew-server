"""Letters of an Office file that LibreOffice did not draw.

LibreOffice leaves out each letter that no font of the image has. It is then
neither on the page picture nor in the text of the PDF, so the model cannot read
it and the comparison of the pages cannot miss it. Here the letters of the file
itself are compared with those of the PDF.
"""

from __future__ import annotations

import os
import unicodedata
import zipfile

from . import ooxml

_WORD_PARTS = ("word/document.xml", "word/header", "word/footer", "word/footnotes.xml", "word/endnotes.xml")
_DRAWINGS = ("/chart", "/chartEx", "/diagramDrawing")
# Not printed with the page: comments, speaker notes and deleted text are read or left out elsewhere.
_NOT_PRINTED = {"annotation", "notes", "tracked-changes", "instrText", "delText", "Fallback"}


def _name(element) -> str:
    return element.tag.rsplit("}", 1)[-1] if isinstance(element.tag, str) else ""


def _is_hidden(run) -> bool:
    return any(v.rsplit("}", 1)[-1] != "val" or run_value not in ("0", "false", "off")
               for properties in run if _name(properties) == "rPr"
               for mark in properties if _name(mark) == "vanish"
               for v, run_value in (mark.attrib.items() or [("", "")]))


def _text(element, tail_counts: bool) -> str:
    """The text below one element. In ODF the text stands beside the elements, in OOXML only in <t> and <v>."""
    name = _name(element)
    if name in _NOT_PRINTED or name == "r" and _is_hidden(element):
        return ""
    own = element.text or "" if tail_counts or name in ("t", "v") else " " if name in ("tab", "br") else ""
    return own + "".join(_text(child, tail_counts) + (child.tail or "" if tail_counts else "") for child in element)


def _paragraphs(root, names: tuple[str, ...], tail_counts: bool = False):
    for child in root:
        name = _name(child)
        if name in names:
            text = " ".join(_text(child, tail_counts).split())
            if text:
                yield text
        elif name not in _NOT_PRINTED:
            yield from _paragraphs(child, names, tail_counts)


def _with_drawings(z: zipfile.ZipFile, part: str, files: set[str]):
    yield from _paragraphs(ooxml.read_part(z, part), ("p",))
    for kind, target in ooxml.links(z, part).values():
        if kind.endswith(_DRAWINGS) and target in files:
            yield from _paragraphs(ooxml.read_part(z, target), ("p", "pt"))


def paragraphs(path: str) -> list[tuple[int | None, str]]:
    """(number of the slide or None, text) for each paragraph that is printed, in the order of the file."""
    with zipfile.ZipFile(path) as z:
        files = set(z.namelist())
        if "content.xml" in files:
            root = ooxml.read_part(z, "content.xml")
            slides = [p for body in ooxml.named(root, "presentation") for p in ooxml.named(body, "page")]
            return [(n, text) for n, part in (enumerate(slides, 1) if slides else [(None, root)])
                    for text in _paragraphs(part, ("p", "h"), tail_counts=True)]
        start = "ppt/presentation.xml"
        if start in files:
            parts = ooxml.links(z, start)
            slides = [parts.get(ooxml.relation_id(s), ("", ""))[1] for s in ooxml.named(ooxml.read_part(z, start), "sldId")]
            return [(n, text) for n, part in enumerate(slides, 1) if part in files for text in _with_drawings(z, part, files)]
        order = sorted((n for n in files if n.startswith(_WORD_PARTS) and n.endswith(".xml")), key=lambda n: n != _WORD_PARTS[0])
        return [(None, text) for part in order for text in _with_drawings(z, part, files)]


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def letters(text: str) -> set[str]:
    """The letters of a text that a font can lack: no signs, no bullets, no private
    characters, and not a to z, which each font has."""
    return {c for c in _plain(text) if c.isalpha() and not c.isascii()}


def script(letter: str) -> str:
    """HIRAGANA, HANGUL, CJK, ARABIC, ..."""
    return unicodedata.name(letter, "UNKNOWN").split()[0].split("-")[0]


def find(path: str, drawn: str, pages: dict[int, str]) -> list[dict]:
    """[{"page", "text", "letters"}] for each paragraph with letters that are not in
    ``drawn``. ``pages`` has the text of each page: a paragraph of a text document
    gets the page of the last paragraph before it that was found on a page."""
    seen, out = letters(drawn), []
    numbers = sorted(pages)
    keys = [_key(pages[n]) for n in numbers]
    at = 0
    for slide, text in paragraphs(path):
        lost = letters(text) - seen
        if lost:
            out.append({"page": slide if slide is not None else numbers[at] if numbers else 1, "text": text, "letters": lost})
        elif slide is None and len(key := _key(text)) >= 12:
            at = next((i for i in range(at, len(keys)) if key in keys[i]), at)
    return out


def _key(text: str) -> str:
    return "".join(c for c in _plain(text) if c.isalnum())


def missing_fonts(has_font) -> list[str]:
    """Languages without a font in this image. ``has_font`` tells it for one language."""
    return [name for name, code in LANGUAGES.items() if not has_font(code)]


LANGUAGES = {"Chinese": "zh-cn", "Japanese": "ja", "Korean": "ko", "Arabic": "ar", "Thai": "th", "Hindi": "hi",
             "Hebrew": "he", "Russian": "ru", "Greek": "el"}
