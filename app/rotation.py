"""Page auto-rotation before the VLM call.

The vendored detector (app/orientation, CNN v4 from shrew-training work item
#791) names the clockwise turn that makes a page upright. A page is turned only
when that turn is not 0 and the confidence is at least AUTO_ROTATE_THRESHOLD.
The threshold comes from the #791 eval; it is a constant, not an env knob.

Boxes that the model returns for a turned page are in the turned frame. They
are mapped back into the ORIGINAL page frame before anything else reads them
(crops, table stitching, the API response). Every box in the server is in
0-1000 normalised page coordinates, so one mapping covers all of them:
  * v0.4: flat 2-point box [x0, y0, x1, y1]
  * v0.5: 4-point quad [[x, y] x 4]

SHREW_AUTO_ROTATE: "1" (default) detects and turns; "0" skips the detector.
"""
from __future__ import annotations

import logging
import os

import numpy as np
from PIL import Image

from .contract import envelope, flat_to_quad, is_flat, is_quad
from .orientation import rotate_image, rotate_quad
from .orientation.cnn import detect_cnn

logger = logging.getLogger(__name__)

AUTO_ROTATE_THRESHOLD = 6.366


def auto_rotate_enabled() -> bool:
    return os.environ.get("SHREW_AUTO_ROTATE", "1").strip() != "0"


def _record(detected, confidence, acted, applied, **extra) -> dict:
    rec = {"detected_cw": detected, "confidence": confidence, "acted": acted,
           "applied_cw": applied, "threshold": AUTO_ROTATE_THRESHOLD}
    rec.update(extra)
    return rec


def decide(gray: np.ndarray) -> dict:
    """Run the detector on a grayscale page and return the log record.

    The record never raises: a detector failure leaves the page as it is."""
    if not auto_rotate_enabled():
        return _record(None, None, False, 0, skipped=True)
    try:
        o = detect_cnn(gray)
    except Exception as e:
        logger.warning("orientation detector failed: %s: %s", type(e).__name__, e)
        return _record(None, None, False, 0, error=f"{type(e).__name__}: {e}")
    angle = int(o.angle_cw)
    conf = float(o.confidence)
    acted = angle != 0 and conf >= AUTO_ROTATE_THRESHOLD
    return _record(angle, conf, acted, angle if acted else 0)


def turn_pil(img: Image.Image, angle_cw: int) -> Image.Image:
    """Turn a PIL image clockwise by 0/90/180/270 degrees (exact)."""
    if angle_cw == 0:
        return img
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB")
    return Image.fromarray(rotate_image(np.asarray(img), angle_cw))


def orient_file(path, out_dir, page_no: int):
    """Detect the page's orientation; return (path to send to the VLM, log record).

    The returned path is `path` itself unless the page is turned, in which case
    the turned page is written to out_dir/page_NNNN_turned.png."""
    try:
        with Image.open(path) as src:
            rec = decide(np.asarray(src.convert("L")) if auto_rotate_enabled() else None)
            if not rec["acted"]:
                return path, rec
            turned = turn_pil(src, rec["applied_cw"])
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, f"page_{page_no:04d}_turned.png")
        turned.save(out)
        return out, rec
    except Exception as e:  # an unreadable page fails later, where it always did
        logger.warning("orientation step failed on page %s: %s: %s", page_no, type(e).__name__, e)
        return path, _record(None, None, False, 0, error=f"{type(e).__name__}: {e}")


def _map_box(box, angle_cw: int):
    """Turn a box (flat or quad, 0-1000) with a page turned by angle_cw clockwise."""
    if box is None or angle_cw == 0:
        return box
    if is_quad(box):
        return rotate_quad(box, angle_cw)
    if is_flat(box):
        return envelope(rotate_quad(flat_to_quad(box), angle_cw))
    return box


def map_box_to_original(box, applied_cw: int):
    """A box drawn on a page that was turned by applied_cw -> the same box on the original page."""
    return _map_box(box, (360 - applied_cw) % 360)


def map_box_to_turned(box, applied_cw: int):
    """A box on the original page -> the same box on the page turned by applied_cw."""
    return _map_box(box, applied_cw)


def map_page_data_to_original(data, applied_cw: int) -> None:
    """In place: every figures[].bbox and tables[].bbox of a page record, back to the original frame."""
    if not data or applied_cw == 0:
        return
    for key in ("figures", "tables"):
        for item in data.get(key) or []:
            if isinstance(item, dict) and item.get("bbox") is not None:
                item["bbox"] = map_box_to_original(item["bbox"], applied_cw)
