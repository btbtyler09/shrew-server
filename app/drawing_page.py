"""A page that is a drawing has one picture of the whole page.

The model marks the views of a drawing as pictures, and only sometimes the whole sheet. A
reader who looks for a drawing wants the sheet, with its number.
"""

from __future__ import annotations

import html
import logging
import os
import re

from PIL import Image

from .contract import envelope, flat_to_quad
from .coverage import ADDED_TITLE
from .page_pictures import captions, save_small

logger = logging.getLogger("shrew.drawing_page")

LARGE_SHORT, LARGE_LONG = 700, 1150     # points of the page: 11 x 17 inch, A3 and larger
MOST_RUNNING_WORDS = 300                # a newspaper or a poster has more
ENOUGH = 0.9                            # a picture of this part of the page shows the whole sheet

# The words of a title block, in groups: one group counts once.
_BLOCK = [re.compile(p, re.I) for p in (
    r"\bsheet\s*(no\b|number|\d|of\b|[—:|-])|\bsht\b",
    r"\b(drawing|dwg)\.?\s*(no\b|number|num\b|#|title)",
    r"\bscale\b",
    r"\bdrawn\b|\bdrafting\b|\bdwn\b",
    r"\b(checked|check|chk'?d?)\b",
    r"\bapproved\b|\bappr\b|\bapp'?d\b",
    r"\bdesign(ed|er)\b",
    r"\brev(ision)?s?\b\.?",
    r"\b(original|plot) size\b|\barch d\b|\bansi d\b",
    r"\b(project|job|contract)\s*(no\b|number|coordinat)",
    r"\bissued?\b")]
_PHOTO = re.compile(r"photo|micrograph", re.I)
_PICTURE_LINK = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_TAG = re.compile(r"<[^>]+>")
_CELL_END = re.compile(r"</t[dh]>|</tr>|</table>|<br\s*/?>")

_NUMBER = r"\.?\s*(?:no\.?|number|num\.?|#)"
_LABELS = {
    "sheet no": r"(?:sheet|sht)" + _NUMBER,
    "drawing no": r"(?:drawing|dwg)" + _NUMBER,
    "project no": r"(?:project|proj|job|contract)" + _NUMBER,
    "revision": r"(?:last\s+)?rev(?:ision)?\.?(?:\s*(?:no\.?|number|#))?",
    "client": r"client",
    "project": r"project(?:\s+(?:name|title))?",
    "title": r"(?:(?:drawing|sheet)\s+)?title|(?:drawing|sheet)\s+name",
}
_LABEL = {name: re.compile(rf"(?:{p})(?![a-z])\s*(?:[:=—–|]|\s-\s)?\s*(.*)$", re.I) for name, p in _LABELS.items()}
_ONLY_A_LABEL = re.compile(r"^(?:" + "|".join(_LABELS.values()) +
                           r"|date|drawn|checked|approved|designed|scale|issue|description|original size)\b\.?:?$", re.I)
_SIZE = re.compile(r"(?:(?:original|plot|sheet)\s+)?size(?:\s*:?\s*(?:(?:arch|ansi)\s+)?[A-E]\d?)?|(?:arch|ansi)\s+[A-E]\d?", re.I)
_NOT_A_PROJECT = re.compile(r"(coordinat|manager|no\b|number|#|file|header|\d+$)", re.I)
_CODE = re.compile(r"[A-Z0-9][A-Z0-9./_-]*", re.I)
_SHEET_CODE = re.compile(r"[A-Z]{1,3}-?\d+[A-Z]?")
_SHEET_OF = re.compile(r"\bsheet\s*:?\s*(\d+)\s+of\s+(\d+)\b", re.I)
_LABEL_FIRST = re.compile(r"(?:project no|sheet no|drawing no|title|client)\b", re.I)
_NEXT_LABEL = re.compile(r"\s+(?=(?:Title|Client|Project No\.|Sheet No\.|Drawing No\.|Sheet \d+ of \d+)(?:\s|$))")


def _is_photo(figures: list[dict]) -> bool:
    return bool(figures) and all(_PHOTO.search(f"{f.get('caption')} {f.get('description')}") for f in figures)


def _running_words(text: str) -> int:
    """The words in lines of running text: 25 words or more, or 60 Chinese signs."""
    count = 0
    for line in re.sub(r"<table.*?</table>", " ", text, flags=re.S).split("\n"):
        line = _TAG.sub(" ", _PICTURE_LINK.sub(" ", line)).strip()
        if line.startswith("#"):
            continue
        words, signs = len(line.split()), len(re.findall(r"[\u3400-\u9fff]", line))
        count += words if words >= 25 else signs // 2 if signs >= 60 else 0
    return count


def _block_words(text: str) -> int:
    """How many groups of title-block words stand in short lines."""
    short = [line for line in (_TAG.sub(" ", part) for part in _CELL_END.sub("\n", text).split("\n")) if len(line.split()) < 12]
    return sum(bool(group.search("\n".join(short))) for group in _BLOCK)


def _is_large(size) -> bool:
    return bool(size) and min(size) >= LARGE_SHORT and max(size) >= LARGE_LONG


def is_drawing(text: str, figures: list[dict], size) -> bool:
    """``text``: the markdown of the page. ``size``: in points, None when it is not known."""
    picture = bool(figures) and not _is_photo(figures)
    large = _is_large(size)
    if not (large or picture):
        return False
    groups = _block_words(text)
    return large and (groups >= 3 or picture and _running_words(text) < MOST_RUNNING_WORDS) or picture and groups >= 4


def _lines(text: str, titles: set) -> list[tuple[str, bool]]:
    """(line, it is in the part that the file's own text added). Without the titles of the chunks."""
    out, added = [], False
    for line in _CELL_END.sub("\n", _PICTURE_LINK.sub(" ", text)).split("\n"):
        line = " ".join(html.unescape(_TAG.sub(" ", line)).split()).strip("*# ").removeprefix("- ").strip("* ")
        added = added or line == ADDED_TITLE
        if line and line not in titles:
            out += [(part, added) for part in (_NEXT_LABEL.split(line) if _LABEL_FIRST.match(line) else [line])]
    return out


def _value(name: str, line: str, after: str, added: bool) -> str | None:
    """The value of a label in this line, or in the next one when the label stands alone."""
    found = _LABEL[name].match(line)
    if not found:
        return None
    value, label = found[1].strip(" *:—"), line[:found.start(1)].strip()
    if name in ("project", "client") and value.isupper() and label.isupper() and label[-1].isalpha():
        return None                         # a name in capitals: "PROJECT TRAFFIC CONTROL PLAN"
    if not value and name in ("sheet no", "drawing no") and _SHEET_CODE.fullmatch(after):
        value = after
    # The added part can have all labels first, and the values far below.
    if not value and not added and name != "revision" and not _ONLY_A_LABEL.match(after):
        value = after
    if name in ("sheet no", "drawing no", "project no", "revision"):
        if name == "revision":              # "Rev. 4 of the report" is a sentence
            return value if re.fullmatch(r"\d{1,2}[A-Z]?|[A-Z]\d?", value) else None
        code = _CODE.match(value)
        value = code[0].rstrip(".-/") if code else ""
        return value if any(c.isdigit() for c in value) else None
    if not value or len(value) > 150 or _ONLY_A_LABEL.match(value) or name == "project" and _NOT_A_PROJECT.match(value):
        return None
    return value


def _title_block(text: str, titles: set) -> dict[str, str]:
    """What the labels of the title block name. The first good value of a label counts."""
    found: dict[str, str] = {}
    lines = _lines(text, titles)
    for (line, added), (after, _) in zip(lines, [*lines[1:], ("", False)]):
        if len(line.split()) > 20:
            continue
        if of := _SHEET_OF.search(line):
            found.setdefault("sheet of", f"Sheet {of[1]} of {of[2]}")
        for name in _LABELS:                # not the title: it was right on 3 of 4 new sheets only
            if name != "title" and name not in found and (value := _value(name, line, after, added)):
                found[name] = value
    return found


def number_and_data(text: str, chunks: list[dict], figures: list[dict]) -> tuple[str | None, str | None]:
    """(sheet number, description) for the picture of the whole page: only what the page's answer has."""
    titles = {c["title"].strip() for c in chunks if c.get("title")}
    block = _title_block(text, titles)
    number = block.get("sheet no") or block.get("drawing no") or block.get("sheet of")
    data = [block.get("sheet of"), "drawing no" in block and "sheet no" in block and f"Drawing No. {block['drawing no']}",
            "revision" in block and f"Revision {block['revision']}", "project" in block and f"Project: {block['project']}",
            "project no" in block and f"Project No. {block['project no']}", "client" in block and f"Client: {block['client']}"]
    headings = [h for h in (m.strip(" *#") for m in re.findall(r"^#{1,6} (.+)$", text, re.M)) if h not in titles and not _ONLY_A_LABEL.match(h)]
    views = [f.get("caption") or f.get("description") for f in figures] if figures else headings
    parts = [p for p in dict.fromkeys([*data, *views]) if p and p != number]
    return number, ". ".join(p.rstrip(".") for p in parts) or None


def _has_number(caption: str, number: str) -> bool:
    code = re.escape(number)
    if number.isdigit():                    # "STAGE 4 DETAILS" is not sheet 4
        return bool(re.search(rf"^{code}\b|\bsheet\s*(?:no\.?\s*)?{code}\b", caption, re.I))
    return bool(re.search(rf"(?<![\w-]){code}(?![\w-])", caption, re.I))


def _put_number(figure: dict, number: str | None) -> None:
    """The number before the caption of a picture that shows the whole sheet. ``captions`` stay the words of the
    model: with them the picture finds its place in the text."""
    own = captions(figure)
    if all(_ONLY_A_LABEL.match(part.strip()) or _SIZE.fullmatch(part.strip()) for c in own for part in re.split(r"[;,|]", c)):
        own = []                            # nothing, or only words of the title block
    if not number:
        return
    if not own:
        figure["caption"], figure["captions"] = number, None
    elif not _has_number(figure["caption"], number):
        figure["caption"], figure["captions"] = f"{number} {figure['caption']}", own


def _share(figure: dict) -> float:
    if not figure.get("crop_path") or not figure.get("bbox"):
        return float(bool(figure.get("crop_path")))      # without a box: a picture of the whole page
    x0, y0, x1, y1 = envelope(figure["bbox"])
    return (x1 - x0) * (y1 - y0) / 1e6


def _small(path: str) -> str:
    """The picture in the small form, or as it was when that is not larger."""
    small = f"{path}.small.png"
    with Image.open(path) as picture:
        save_small(picture, small)
    return small if os.path.getsize(small) < os.path.getsize(path) else path


def pictures(doc: dict, sizes: dict, renders: dict, folder: str, text_of) -> None:
    """Give the pictures of each drawing the small form. Add the picture of the whole page to each drawing
    that has none, after all other pictures: their numbers stay. ``text_of(page)``: the markdown of a page.
    Changes ``doc``."""
    of_page: dict = {}
    for figure in doc["figures"]:
        of_page.setdefault(figure["page"], []).append(figure)
    chunks: dict = {}
    for chunk in doc["chunks"]:
        chunks.setdefault(chunk["page"], []).append(chunk)
    for page in sorted(renders):
        figures = of_page.get(page, [])
        if not figures and not _is_large(sizes.get(page)):
            continue
        try:
            whole = _of_one_page(doc["doc_id"], page, text_of(page), chunks.get(page, []), figures, sizes.get(page), renders[page], folder)
        except Exception as e:  # noqa: BLE001 - then the page has the pictures that the model marked
            logger.warning("no picture of the whole page %d: %s", page, type(e).__name__)
            continue
        if whole:
            doc["figures"].append(whole)


def _of_one_page(doc_id, page, text, chunks, figures, size, render, folder) -> dict | None:
    if not is_drawing(text, figures, size):
        return None
    for figure in figures:
        if figure.get("crop_path"):
            figure["crop_path"] = _small(figure["crop_path"])
    number, description = number_and_data(text, chunks, figures)
    whole = [f for f in figures if _share(f) >= ENOUGH]
    for figure in whole:
        _put_number(figure, number)
    if whole:
        return None
    name = f"{doc_id}_p{page}_page"
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{name}.png")
    with Image.open(render) as picture:
        save_small(picture, path)
    return {"figure_id": name, "page": page, "bbox": flat_to_quad([0.0, 0.0, 1000.0, 1000.0]), "caption": number,
            "description": description, "chart_data": None, "crop_path": path, "whole_page": True}
