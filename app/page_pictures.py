"""The pictures of a page in the answer."""

from __future__ import annotations

import hashlib

from PIL import Image

from .contract import has_area

DRAWING_LONG_EDGE = 4000            # points: the small letters of a 36 x 24 inch sheet stay readable


def save_small(picture: Image.Image, path: str) -> None:
    """A picture of a drawing as PNG with 256 colours: a tenth of the size, and lines and letters stay sharp."""
    picture = picture.convert("RGB")
    picture.thumbnail((DRAWING_LONG_EDGE, DRAWING_LONG_EDGE), Image.LANCZOS)
    picture.quantize(256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).save(path)


def _place(figure: dict):
    """The same for two figures only when they are the same picture; None: it has no place on a page."""
    if figure.get("page") is None or not figure.get("bbox"):
        return None
    if figure.get("crop_path"):
        with open(figure["crop_path"], "rb") as f:
            return figure["page"], hashlib.sha256(f.read()).digest()
    return figure["page"], repr(figure["bbox"])


def _different(texts) -> list[str]:
    return [t for t in dict.fromkeys(texts) if t]


def captions(figure: dict) -> list[str]:
    """Each caption of the picture. The text of the page has one place for each."""
    return figure.get("captions") or ([figure["caption"]] if figure.get("caption") else [])


def same_picture_once(doc: dict) -> None:
    """The model can name one picture several times, each time with another caption. It stands one time in
    ``figures``, with all different captions and descriptions. Changes ``doc``.

    Call it after the last change of a caption or description. Two that have different data of a chart stay two."""
    first: dict = {}
    kept, repeats = [], {}
    for figure in doc["figures"]:
        place = _place(figure)
        one = first.get(place) if place else None
        data = figure.get("chart_data")
        if one is None or data is not None and one.get("chart_data") not in (None, data):
            kept.append(figure)
            if place:
                first.setdefault(place, figure)
            continue
        if data is not None:
            one["chart_data"] = data
        repeats.setdefault(one["figure_id"], [one]).append(figure)
    for one, *others in repeats.values():
        one["captions"] = _different(f.get("caption") for f in (one, *others))
        one["caption"] = "; ".join(one["captions"]) or None
        one["description"] = "\n".join(_different(f.get("description") for f in (one, *others))) or None
    doc["figures"] = kept


def _not_made_reason(figure: dict) -> str:
    if not figure.get("bbox"):
        return "it has no box"
    if not has_area(figure["bbox"]):
        return "its box has no area"
    return "the picture could not be cut out of the page"


def take_out_not_made(doc: dict, pages) -> list[dict]:
    """The pictures of these pages that could not be made leave ``figures``: an entry without a picture helps
    nobody. Their captions and descriptions stay in the text (``doc["not_made"]``). Returns the notes."""
    gone = [f for f in doc["figures"] if f["page"] in pages and not f.get("crop_path")]
    if gone:
        doc["figures"] = [f for f in doc["figures"] if not any(f is one for one in gone)]
        doc["not_made"] = gone
    return [{"page": f["page"], "reason": _not_made_reason(f), "bbox": f.get("bbox"),
             "caption": f.get("caption"), "description": f.get("description")} for f in gone]


def line_of_not_made(figure: dict) -> str:
    parts = [p.strip().rstrip(".") if i == 0 else p.strip() for i, p in enumerate(_different([figure.get("caption"), figure.get("description")]))]
    return f"[Figure: {'. '.join(parts) or 'untitled'}]"
