"""Learned arm: a small patch CNN, run in plain numpy (no torch, no onnx). Weights: orient_cnn.npz in this folder.

Each page gives up to 48 patches (core.page_patches). Every patch is scored in all 4 turns, and the page
score for "the page as presented is turned t*90 degrees clockwise" is
    S(t) = sum over patches p, turns r of log P(class (t + r) mod 4 | patch p turned r)
so turning the page only permutes S: no angle has a built-in preference. The page fix is the clockwise
turn that undoes the best t; confidence is the mean per-patch log-probability margin between the best and
the second-best t.
"""
from __future__ import annotations

import os

import numpy as np

from .core import ANGLES, Orientation, page_patches, rotate_image

_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "orient_cnn.npz")
_W = None


def _weights():
    global _W
    if _W is None:
        with np.load(_WEIGHTS) as z:
            _W = {k: z[k].astype(np.float64) for k in z.files}
    return _W


def _conv3(x, w, b):
    """3x3 conv, stride 1, zero pad 1. x [N,H,W,C] float64; w [O,C,3,3] (torch layout); returns [N,H,W,O]."""
    n, h, wd, c = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    cols = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))   # [N,H,W,C,3,3]
    y = cols.reshape(n * h * wd, c * 9) @ w.reshape(w.shape[0], c * 9).T
    return (y + b).reshape(n, h, wd, w.shape[0])


def _pool2(x):
    n, h, w, c = x.shape
    return x[:, :h // 2 * 2, :w // 2 * 2].reshape(n, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))


def logits(patches: np.ndarray) -> np.ndarray:
    """patches [N,64,64] float32 in [0,1] (1 = ink) -> logits [N,4] (class k = turned k*90 cw)."""
    W = _weights()
    out = []
    for i in range(0, len(patches), 64):
        x = patches[i:i + 64, :, :, None].astype(np.float64)
        x = _pool2(np.maximum(_conv3(x, W["c1w"], W["c1b"]), 0))
        x = _pool2(np.maximum(_conv3(x, W["c2w"], W["c2b"]), 0))
        x = _pool2(np.maximum(_conv3(x, W["c3w"], W["c3b"]), 0))
        x = np.maximum(_conv3(x, W["c4w"], W["c4b"]), 0).mean(axis=(1, 2))
        out.append(x @ W["fcw"].T + W["fcb"])
    return np.concatenate(out) if out else np.zeros((0, 4), np.float64)


def _log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def turn_scores(p: np.ndarray) -> np.ndarray:
    """S[t] for t = 0..3: mean log-evidence that the patches are turned t*90 degrees clockwise.
    Turning every patch one more step clockwise moves S one place right (np.roll(S, 1)), exactly."""
    turns = np.concatenate([np.rot90(p, k=-r, axes=(1, 2)) for r in range(4)])   # r-th block: turned r*90 cw
    lp = _log_softmax(logits(np.ascontiguousarray(turns))).reshape(4, len(p), 4)    # [r, patch, class]
    return np.array([sum(lp[r, :, (t + r) % 4].sum() for r in range(4)) for t in range(4)]) / len(p)


def detect_cnn(img: np.ndarray, max_patches: int = 48) -> Orientation:
    """Same contract as core.detect: angle_cw is the clockwise turn that makes the page upright."""
    p, n_glyphs = page_patches(img, max_patches)
    if len(p) == 0:
        return Orientation(0, 0.0, 0.0, 0.0, n_glyphs)
    # float64 + rounding to 6 decimals: the BLAS summation order (thread count) moves float64 sums by
    # ~1e-13, so the rounded scores, the turn and the confidence are the same for any thread count.
    S = np.round(turn_scores(p), 6)
    order = np.argsort(-S, kind="stable")
    t = int(order[0])
    margin = round(float(S[order[0]] - S[order[1]]), 6)
    angle = (360 - 90 * t) % 360
    # axis_score / flip_score reused for the CNN: S(t_best) and the runner-up turn, for the eval report
    return Orientation(angle, round(margin, 6), round(float(S[order[0]]), 6), float(order[1]), n_glyphs)


def apply_upright_cnn(img: np.ndarray, threshold: float):
    """Turn the page upright when detect_cnn is confident enough; else return the input object unchanged."""
    r = detect_cnn(img)
    applied = r.angle_cw if (r.angle_cw != 0 and r.confidence >= threshold and r.confidence > 0) else 0
    info = {"detected_cw": r.angle_cw, "applied_cw": applied, "confidence": r.confidence, "n_glyphs": r.n_glyphs}
    return (rotate_image(img, applied) if applied else img), info


__all__ = ["ANGLES", "detect_cnn", "apply_upright_cnn", "logits", "turn_scores"]
