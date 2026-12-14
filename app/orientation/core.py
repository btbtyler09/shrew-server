"""Text-line orientation detector (numpy + cv2 only). See __init__.py for the contract.

Method, in two independent decisions:
  axis  : in printed text the nearest glyph to a glyph is almost always the next glyph on the same line
          (glyph pitch < line pitch), so nearest-neighbour directions vote for horizontal or vertical lines.
  flip  : with the lines horizontal, Latin text puts more ink above its core band (ascenders, capitals)
          than below it (descenders), and small marks (periods, decimal points, commas, leader dots) sit
          on the baseline. Both cues change sign when the page is upside down.
Every score is antisymmetric under the turn it tests, so no angle gets a built-in preference; the
threshold that decides whether a page is turned at all comes from measured score distributions
(see apply_upright) and is passed in by the caller.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ANGLES = (0, 90, 180, 270)

_MAX_SIDE = 3000          # first-pass working size (long side, px)
_GLYPH_TARGET = 22        # median glyph size (px) the page is scaled to before measuring
_MIN_GLYPHS = 40          # fewer glyph-like components than this -> no decision


@dataclass(frozen=True)
class Orientation:
    angle_cw: int          # clockwise turn that makes the page upright (0 when no decision)
    confidence: float      # min(axis_conf, flip_conf); 0.0 when there is no text to measure
    axis_score: float      # > 0: lines run horizontally as presented; < 0: vertically
    flip_score: float      # > 0: the line-horizontal view is right side up; < 0: upside down
    n_glyphs: int


def _check_angle(angle_cw):
    if angle_cw not in ANGLES:
        raise ValueError(f"angle_cw must be one of {ANGLES}, got {angle_cw!r}")


def rotate_image(img: np.ndarray, angle_cw: int) -> np.ndarray:
    """Turn an image clockwise by 0/90/180/270 degrees (exact, no resampling)."""
    _check_angle(angle_cw)
    if angle_cw == 0:
        return img
    return np.ascontiguousarray(np.rot90(img, k=-(angle_cw // 90), axes=(0, 1)))


def rotate_quad(quad, angle_cw: int, scale: float = 1000.0):
    """Turn a 4-point box in normalised page coordinates (0..scale) with the page.

    The point order is kept: each point stays the same corner of the element, so a box in the element's
    own reading frame (TL, TR, BR, BL) stays in that frame after the page is turned upright."""
    _check_angle(angle_cw)
    out = []
    for x, y in quad:
        if angle_cw == 0:
            nx, ny = x, y
        elif angle_cw == 90:
            nx, ny = scale - y, x
        elif angle_cw == 180:
            nx, ny = scale - x, scale - y
        else:
            nx, ny = y, scale - x
        out.append([nx, ny])
    return out


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        g = img
    elif img.shape[2] == 4:
        g = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    else:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if g.dtype != np.uint8:
        g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return g


def _resize(g, f):
    if abs(f - 1.0) < 1e-3:
        return g
    h, w = g.shape
    return cv2.resize(g, (max(1, round(w * f)), max(1, round(h * f))),
                      interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)


def _ink(g):
    """Binary ink mask (uint8 0/1). Dark-on-light expected; a mostly-dark result is inverted."""
    if int(g.max()) - int(g.min()) < 32:
        return np.zeros_like(g)
    _, b = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if b.mean() > 0.5:
        b = 1 - b
    return b


def _glyphs(ink):
    """Glyph-like connected components: (stats[x, y, w, h, area], centroids), plus all stats."""
    n, _, st, cen = cv2.connectedComponentsWithStats(ink, connectivity=8)
    st, cen = st[1:], cen[1:]
    h, w = ink.shape
    big = max(h, w) * 0.05
    sz = np.maximum(st[:, 2], st[:, 3])
    ok = ((st[:, 4] >= 6) & (sz >= 4) & (sz <= big)
          & (st[:, 4] >= 0.08 * st[:, 2] * st[:, 3]))
    return st[ok], cen[ok], st, cen


def _axis_votes(st, cen, s):
    """Nearest-neighbour direction votes among glyphs of text size: (horizontal, vertical)."""
    sz = np.maximum(st[:, 2], st[:, 3])
    keep = (sz >= 0.5 * s) & (sz <= 2.0 * s)
    p = cen[keep]
    if len(p) < 2:
        return 0, 0
    cell = 2.0 * s
    keys = np.floor(p / cell).astype(np.int64)
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    p, keys = p[order], keys[order]
    buckets = {}
    starts = np.flatnonzero(np.r_[True, np.any(keys[1:] != keys[:-1], axis=1)])
    ends = np.r_[starts[1:], len(p)]
    for a, b in zip(starts, ends):
        buckets[(int(keys[a, 0]), int(keys[a, 1]))] = (a, b)
    hv = np.zeros(2, np.int64)
    for (kx, ky), (a, b) in buckets.items():
        idx = [np.arange(*buckets[(kx + dx, ky + dy)]) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
               if (kx + dx, ky + dy) in buckets]
        cand = p[np.concatenate(idx)]
        q = p[a:b]
        d = q[:, None, :] - cand[None, :, :]
        d2 = (d ** 2).sum(-1)
        d2[d2 == 0] = np.inf
        j = d2.argmin(1)
        best = d2[np.arange(len(q)), j]
        v = d[np.arange(len(q)), j]
        ok = np.isfinite(best) & (best <= (2.5 * s) ** 2)
        horiz = np.abs(v[:, 0]) > np.abs(v[:, 1])
        hv[0] += int((ok & horiz).sum())
        hv[1] += int((ok & ~horiz).sum())
    return int(hv[0]), int(hv[1])


def _flip_evidence(ink, s):
    """Evidence that horizontal text lines are right side up (> 0) or upside down (< 0).

    Per text line (glyphs joined by a horizontal closing): T = median glyph top, B = median glyph bottom.
    Right side up, Latin text has more glyphs reaching well above T (ascenders, capitals) than well below
    B (descenders), i-dots above T, and periods / decimal points / leader dots in the low half of the
    band. Upside down, each cue changes sign. Returns (pos - neg) / (pos + neg), shrunk toward 0 when
    there are few votes."""
    k = max(3, int(round(0.9 * s)) | 1)       # odd: a centred kernel keeps the 180-degree mirror exact
    words = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    _, wlab = cv2.connectedComponents(words, connectivity=8)
    n, glab, gst, gcen = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return 0.0
    word_of = np.zeros(n, np.int64)
    flat = np.flatnonzero(glab.ravel())
    word_of[glab.ravel()[flat]] = wlab.ravel()[flat]
    ids = np.arange(1, n)
    top = gst[ids, 1].astype(np.float64)
    bot = (gst[ids, 1] + gst[ids, 3]).astype(np.float64)
    size = np.maximum(gst[ids, 2], gst[ids, 3])
    cy = gcen[ids, 1] + 0.5                  # pixel-centre convention: exact mirror under a flip
    wid = word_of[ids]
    big = (size >= 0.45 * s) & (size <= 2.5 * s)
    small = (size <= 0.35 * s) & (gst[ids, 4] >= 2)
    order = np.argsort(wid, kind="stable")
    wsorted = wid[order]
    starts = np.flatnonzero(np.r_[True, wsorted[1:] != wsorted[:-1]])
    ends = np.r_[starts[1:], len(order)]
    pos = neg = 0
    for a, b in zip(starts, ends):
        m = order[a:b]
        mb = m[big[m]]
        if len(mb) < 3:
            continue
        T, B = np.median(top[mb]), np.median(bot[mb])
        xh = B - T
        if xh < 0.3 * s:
            continue
        up = int((top[mb] < T - 0.3 * xh).sum())
        down = int((bot[mb] > B + 0.3 * xh).sum())
        u = (cy[m[small[m]]] - T) / xh          # 0 = line top, 1 = line bottom; u -> 1 - u when flipped
        up += int((u < -0.15).sum()) + int(((u > 0.6) & (u <= 1.15)).sum())
        down += int((u > 1.15).sum()) + int(((u < 0.4) & (u >= -0.15)).sum())
        pos += up
        neg += down
    tot = pos + neg
    if tot == 0:
        return 0.0
    return (pos - neg) / tot * min(1.0, tot / 30.0)


# ---------------------------------------------------------------- patch path (learned arm, see cnn.py)
PATCH = 64                 # patch side (px) at the normalised scale
_CNN_GLYPH = 12.0          # median glyph size (px) the page is scaled to for patches


def page_patches(img: np.ndarray, max_patches: int = 48):
    """Ink-weighted 64x64 patches of a page at a normalised glyph size, float32 in [0, 1] (1 = ink).

    Deterministic: a fixed grid of non-overlapping cells, ranked by ink density inside a text-like band,
    ties broken by grid position. Returns (patches[N, 64, 64], n_glyphs). N may be 0 (blank page)."""
    g = _gray(img)
    g = _resize(g, min(1.0, _MAX_SIDE / max(g.shape)))
    ink = _ink(g)
    st, _, _, _ = _glyphs(ink)
    if len(st) < _MIN_GLYPHS:
        return np.zeros((0, PATCH, PATCH), np.float32), int(len(st))
    s0 = float(np.median(np.maximum(st[:, 2], st[:, 3])))
    f = float(np.clip(_CNN_GLYPH / s0, 0.25, 2.0))
    g = _resize(g, f)
    x = 1.0 - g.astype(np.float32) / 255.0
    if _ink(g).mean() > 0.5 or x.mean() > 0.5:
        x = 1.0 - x
    h, w = x.shape
    ny, nx = h // PATCH, w // PATCH
    if ny == 0 or nx == 0:
        return np.zeros((0, PATCH, PATCH), np.float32), int(len(st))
    oy, ox = (h - ny * PATCH) // 2, (w - nx * PATCH) // 2      # centred grid
    cells = x[oy:oy + ny * PATCH, ox:ox + nx * PATCH].reshape(ny, PATCH, nx, PATCH).transpose(0, 2, 1, 3).reshape(-1, PATCH, PATCH)
    dens = (cells > 0.5).mean(axis=(1, 2))
    ok = np.flatnonzero((dens >= 0.04) & (dens <= 0.45))
    if len(ok) == 0:
        return np.zeros((0, PATCH, PATCH), np.float32), int(len(st))
    score = np.abs(dens[ok] - 0.15)                       # body-text density first
    pick = ok[np.lexsort((ok, score))][:max_patches]
    return np.ascontiguousarray(cells[np.sort(pick)]), int(len(st))


def detect(img: np.ndarray) -> Orientation:
    g = _gray(img)
    g = _resize(g, min(1.0, _MAX_SIDE / max(g.shape)))
    ink = _ink(g)
    st, cen, _, _ = _glyphs(ink)
    if len(st) < _MIN_GLYPHS:
        return Orientation(0, 0.0, 0.0, 0.0, int(len(st)))
    s0 = float(np.median(np.maximum(st[:, 2], st[:, 3])))
    if s0 > 1.4 * _GLYPH_TARGET:              # large glyphs: shrink so the median glyph is ~target size
        g = _resize(g, _GLYPH_TARGET / s0)
        ink = _ink(g)
        st, cen, _, _ = _glyphs(ink)
        if len(st) < _MIN_GLYPHS:
            return Orientation(0, 0.0, 0.0, 0.0, int(len(st)))
    s = float(np.median(np.maximum(st[:, 2], st[:, 3])))
    nh, nv = _axis_votes(st, cen, s)
    if nh + nv == 0:
        return Orientation(0, 0.0, 0.0, 0.0, int(len(st)))
    axis = (nh - nv) / (nh + nv)
    view = ink if axis >= 0 else rotate_image(ink, 90)       # lines horizontal in `view`
    flip = float(_flip_evidence(view, s))
    if axis >= 0:
        angle = 0 if flip >= 0 else 180
    else:
        angle = 90 if flip >= 0 else 270
    axis_conf = abs(axis) * min(1.0, (nh + nv) / 200.0)
    conf = float(min(axis_conf, abs(flip)))
    return Orientation(angle, round(conf, 6), round(float(axis), 6), round(flip, 6), int(len(st)))


def apply_upright(img: np.ndarray, threshold: float):
    """Turn the page upright when detect() is confident enough; otherwise return the input object unchanged.

    `threshold` comes from measured score distributions (eval report for #791); there is no default.
    Returns (image, info) with info = {detected_cw, applied_cw, confidence, axis_score, flip_score, n_glyphs}."""
    r = detect(img)
    applied = r.angle_cw if (r.angle_cw != 0 and r.confidence >= threshold and r.confidence > 0) else 0
    info = {"detected_cw": r.angle_cw, "applied_cw": applied, "confidence": r.confidence,
            "axis_score": r.axis_score, "flip_score": r.flip_score, "n_glyphs": r.n_glyphs}
    return (rotate_image(img, applied) if applied else img), info
