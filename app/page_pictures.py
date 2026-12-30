"""The pictures of a page in the answer."""

from __future__ import annotations

import hashlib

from PIL import Image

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
