"""Page orientation: find the clockwise turn (0, 90, 180 or 270 degrees) that makes a page upright.

Self-contained on purpose (work item #791): numpy + cv2 + stdlib only, no other shrew_ocr import and no
data file, so shrew-server carries an exact copy of this folder. Deterministic, CPU only.

Public API
    detect(img)                    -> Orientation(angle_cw, confidence, axis_score, flip_score, n_glyphs)
    apply_upright(img, threshold)  -> (image, info); the page is turned only when confidence >= threshold
    rotate_image(img, angle_cw)    -> the image turned clockwise by angle_cw
    rotate_quad(quad, angle_cw)    -> a 4-point box in 0-1000 page coordinates, turned with the page
"""
from .core import ANGLES, Orientation, apply_upright, detect, rotate_image, rotate_quad

__all__ = ["ANGLES", "Orientation", "apply_upright", "detect", "rotate_image", "rotate_quad"]
