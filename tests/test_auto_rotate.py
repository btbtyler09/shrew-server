"""Page auto-rotation before the VLM call (v0.5.5).

The vendored detector (app/orientation, CNN v4 from shrew-training #791) names
the clockwise turn that makes a page upright. A page is turned only when that
turn is not 0 and the confidence is at least 6.366. Boxes the model returns for
a turned page are mapped back into the ORIGINAL page frame. The real CNN is not
run here: the detector is stubbed.
"""
import ast
import base64
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import app.orientation as orientation_pkg
from app import rotation
from app.models import PipelineConfig
from app.orientation import Orientation, rotate_image, rotate_quad
from app.structured_pipeline import _process_one_page, page_telemetry, run_structured_pipeline

ORI_DIR = Path(orientation_pkg.__file__).parent

# ── a. vendor identity ──────────────────────────────────────────────────────

# These sha256 values equal the files inside the evaluated image
# shrew-server-private:v0.5.0.dev0-10504c4-rotv4-ab857e2 (checked with docker run sha256sum).
VENDORED_SHA256 = {
    "__init__.py": "97798e6399ffc12eedb7838f6d164e527e42fee4aeae48e09993d0885b8d8ffe",
    "core.py": "a923e2518fb8689e456a4215b06f7ca1ca5afa63794fad541015b38452a7bdc2",
    "cnn.py": "c5ac982daad4011dc429609bd6df80d3894bf6031f0adb303015cd5f20efbd9a",
    "orient_cnn.npz": "3c2400222753a362e2e84e117c2caaab6d7ebcf504434586b5c105b5641846c5",
    "README.md": "4758723f559fe043cc8030da3711a37dab953d5c3f5d14d5bb24aada49da2e96",
}
WEIGHTS_SHA256 = "3c2400222753a362e2e84e117c2caaab6d7ebcf504434586b5c105b5641846c5"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.mark.parametrize("name", sorted(VENDORED_SHA256))
def test_vendored_file_is_byte_identical(name):
    assert _sha(ORI_DIR / name) == VENDORED_SHA256[name]


def test_vendored_folder_holds_exactly_the_recorded_files_plus_vendored_note():
    names = {p.name for p in ORI_DIR.iterdir() if p.is_file() and p.suffix != ".pyc"}
    assert names == set(VENDORED_SHA256) | {"VENDORED.md"}


def test_weights_sha256():
    assert _sha(ORI_DIR / "orient_cnn.npz") == WEIGHTS_SHA256


def test_vendored_note_records_source_and_weights():
    note = (ORI_DIR / "VENDORED.md").read_text()
    for needle in ("shrew-training", "791-cnn-v4",
                   "5cf127b644b8d42bb5f175a84a3aef98fa4a18e0", WEIGHTS_SHA256):
        assert needle in note


def test_weights_ship_with_the_installed_package():
    """pyproject package-data must name the weights, or the wheel (and so the image) lacks them."""
    import tomllib
    root = Path(__file__).resolve().parent.parent
    cfg = tomllib.loads((root / "pyproject.toml").read_text())
    patterns = cfg["tool"]["setuptools"]["package-data"]
    assert any("orient_cnn.npz" in p or p.endswith("*.npz")
               for k, v in patterns.items() if k in ("app", "app.orientation") for p in v)


# ── b. import guard ─────────────────────────────────────────────────────────

_ALLOWED_TOP = set(sys.stdlib_module_names) | {"numpy", "cv2", "__future__"}


def disallowed_imports(source: str) -> list[str]:
    """Top-level modules imported by `source` that are not numpy, cv2, stdlib or relative."""
    bad = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                continue
            mods = [(node.module or "").split(".")[0]]
        else:
            continue
        bad += [m for m in mods if m not in _ALLOWED_TOP]
    return bad


def test_vendored_modules_import_only_numpy_cv2_stdlib_and_each_other():
    files = sorted(ORI_DIR.glob("*.py"))
    assert len(files) >= 3
    for f in files:
        assert disallowed_imports(f.read_text()) == [], f.name


def test_import_guard_can_fail():
    assert disallowed_imports("import torch\n") == ["torch"]
    assert disallowed_imports("from torch.nn import Module\n") == ["torch"]
    assert disallowed_imports("import os\nimport requests\n") == ["requests"]
    assert disallowed_imports("def f():\n    import PIL\n") == ["PIL"]
    assert disallowed_imports("import numpy, cv2, os\nfrom . import core\nfrom .cnn import x\n") == []


# ── helpers ─────────────────────────────────────────────────────────────────

W, H = 1000, 1400


def _page_with_block():
    """1000x1400 white page, a black block at x 100-300, y 200-500 and a grey strip at the bottom."""
    a = np.full((H, W), 255, np.uint8)
    a[200:500, 100:300] = 0
    a[1300:1400, 0:1000] = 128
    return a


def _det(angle, conf):
    return lambda img: Orientation(angle, conf, 0.0, 0.0, 100)


class FakeClient:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []
        self.model = "shrew-9b"

    def chat_completion(self, messages, max_tokens=8192, temperature=0.2,
                        timeout=None, extra_params=None):
        self.calls.append(messages)
        return {"choices": [{"finish_reason": "stop", "message": {"content": self.reply}}]}

    def sent_image(self):
        for m in self.calls[0]:
            if isinstance(m.get("content"), list):
                for part in m["content"]:
                    if part.get("type") == "image_url":
                        url = part["image_url"]["url"]
                        return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
        raise AssertionError("no image sent")


def _reply(figure_bbox=None):
    return json.dumps({
        "metadata": {"title": "T", "authors": [], "organization": None, "year": None, "doc_type": "report"},
        "summary": "s",
        "semantic_chunks": [{"chunk_id": "1", "title": "I", "content": "c", "keywords": [],
                             "section_type": "introduction"}],
        "figures": [{"bbox": figure_bbox, "caption": "F"}] if figure_bbox else [],
        "tables": [],
    })


def _cfg():
    return PipelineConfig(vlm_url="http://unused", vlm_model="shrew-9b")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("SHREW_AUTO_ROTATE", raising=False)


@pytest.fixture
def record_model_input(monkeypatch):
    """Wrap the bucket transform to record the image it is given (the page the VLM path starts from)."""
    import app.structured_pipeline as sp
    seen = []
    real = sp.prepare_image_bucketed

    def wrapped(img, glyph_px=None):
        seen.append(np.asarray(img.convert("L")).copy())
        return real(img, glyph_px)

    monkeypatch.setattr(sp, "prepare_image_bucketed", wrapped)
    return seen


def _run_page(tmp_path, arr, det, reply=None, **kw):
    p = tmp_path / "page.png"
    Image.fromarray(arr).save(p)
    client = FakeClient(reply or _reply())
    pr = _process_one_page(1, str(p), _cfg(), str(tmp_path / "out"), client, **kw)
    return pr, client


# ── c. wiring: the image sent to the VLM is the turned one ─────────────────

@pytest.mark.parametrize("angle", [90, 180, 270])
def test_confident_detection_turns_the_page_before_the_vlm_call(tmp_path, monkeypatch, record_model_input, angle):
    monkeypatch.setattr(rotation, "detect_cnn", _det(angle, 6.366))
    arr = _page_with_block()
    pr, client = _run_page(tmp_path, arr, None)
    assert np.array_equal(record_model_input[0], rotate_image(arr, angle))
    sent = client.sent_image()
    assert (sent.width > sent.height) == (angle in (90, 270))
    assert pr["orientation"]["acted"] is True and pr["orientation"]["applied_cw"] == angle


def test_turned_page_reaches_the_vlm_with_swapped_aspect(tmp_path, monkeypatch):
    monkeypatch.setattr(rotation, "detect_cnn", _det(90, 9.0))
    _, c90 = _run_page(tmp_path, _page_with_block(), None)
    monkeypatch.setattr(rotation, "detect_cnn", _det(0, 9.0))
    (tmp_path / "b").mkdir()
    _, c0 = _run_page(tmp_path / "b", _page_with_block(), None)
    s90, s0 = c90.sent_image(), c0.sent_image()
    assert s0.height > s0.width            # portrait stays portrait
    assert s90.width > s90.height          # 1000x1400 turned 90 -> 1400x1000 landscape


@pytest.mark.parametrize("det", [_det(90, 6.365), _det(90, 0.0), _det(180, 3.0)])
def test_low_confidence_page_is_sent_as_is(tmp_path, monkeypatch, record_model_input, det):
    monkeypatch.setattr(rotation, "detect_cnn", det)
    arr = _page_with_block()
    pr, _ = _run_page(tmp_path, arr, None)
    assert np.array_equal(record_model_input[0], arr)
    o = pr["orientation"]
    assert o["acted"] is False and o["applied_cw"] == 0


def test_angle_zero_is_sent_as_is_even_when_confident(tmp_path, monkeypatch, record_model_input):
    monkeypatch.setattr(rotation, "detect_cnn", _det(0, 50.0))
    arr = _page_with_block()
    pr, _ = _run_page(tmp_path, arr, None)
    assert np.array_equal(record_model_input[0], arr)
    assert pr["orientation"]["acted"] is False


def test_threshold_is_the_6_366_constant_and_not_an_env_knob(monkeypatch):
    assert rotation.AUTO_ROTATE_THRESHOLD == 6.366
    monkeypatch.setenv("SHREW_AUTO_ROTATE_THRESHOLD", "1")
    assert rotation.AUTO_ROTATE_THRESHOLD == 6.366
    src = Path(rotation.__file__).read_text()
    assert "SHREW_AUTO_ROTATE_THRESHOLD" not in src


def test_detector_gets_a_grayscale_copy(tmp_path, monkeypatch):
    seen = []

    def det(img):
        seen.append(img)
        return Orientation(0, 0.0, 0.0, 0.0, 0)

    monkeypatch.setattr(rotation, "detect_cnn", det)
    rgb = np.stack([_page_with_block()] * 3, axis=-1)
    p = tmp_path / "page.png"
    Image.fromarray(rgb).save(p)
    _process_one_page(1, str(p), _cfg(), str(tmp_path / "out"), FakeClient(_reply()))
    assert seen[0].ndim == 2 and seen[0].dtype == np.uint8


# ── d. boxes map back to the original frame ────────────────────────────────

def _content_box_in_turned(turned_arr, value):
    """Normalised 0-1000 box [x0, y0, x1, y1] around pixels equal to `value` in the turned page."""
    ys, xs = np.where(turned_arr == value)
    h, w = turned_arr.shape
    return [xs.min() / w * 1000, ys.min() / h * 1000, (xs.max() + 1) / w * 1000, (ys.max() + 1) / h * 1000]


def _to_pixels(box, w, h):
    return [round(box[0] / 1000 * w), round(box[1] / 1000 * h), round(box[2] / 1000 * w), round(box[3] / 1000 * h)]


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_flat_box_maps_back_onto_the_same_content(angle):
    arr = _page_with_block()
    turned = rotate_image(arr, angle)
    box = _content_box_in_turned(turned, 0)
    back = rotation.map_box_to_original(box, angle)
    x0, y0, x1, y1 = _to_pixels(back, W, H)
    assert (x0, y0, x1, y1) == (100, 200, 300, 500)
    assert (arr[y0:y1, x0:x1] == 0).all()


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_quad_maps_back_onto_the_same_content(angle):
    arr = _page_with_block()
    turned = rotate_image(arr, angle)
    x0, y0, x1, y1 = _content_box_in_turned(turned, 0)
    quad = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    back = rotation.map_box_to_original(quad, angle)
    # the vendored inverse: turning by (360 - angle) clockwise
    assert back == rotate_quad(quad, 360 - angle)
    xs = [p[0] for p in back]
    ys = [p[1] for p in back]
    px = _to_pixels([min(xs), min(ys), max(xs), max(ys)], W, H)
    assert px == [100, 200, 300, 500]
    assert (arr[px[1]:px[3], px[0]:px[2]] == 0).all()


def test_second_marker_also_maps_back():
    """A second piece of content (the grey strip) lands back on the strip, not just the block."""
    arr = _page_with_block()
    for angle in (90, 180, 270):
        turned = rotate_image(arr, angle)
        back = rotation.map_box_to_original(_content_box_in_turned(turned, 128), angle)
        assert _to_pixels(back, W, H) == [0, 1300, 1000, 1400]


def test_map_back_leaves_zero_and_none_alone():
    assert rotation.map_box_to_original([1, 2, 3, 4], 0) == [1, 2, 3, 4]
    assert rotation.map_box_to_original(None, 90) is None


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_page_data_boxes_are_mapped_for_figures_and_tables(angle):
    data = {"figures": [{"bbox": [100, 200, 300, 400], "caption": "f"}, {"bbox": None, "caption": "g"}],
            "tables": [{"bbox": [[10, 20], [30, 20], [30, 40], [10, 40]], "html": "<table></table>"}]}
    rotation.map_page_data_to_original(data, angle)
    assert data["figures"][0]["bbox"] == rotation.map_box_to_original([100, 200, 300, 400], angle)
    assert data["figures"][1]["bbox"] is None
    assert data["tables"][0]["bbox"] == rotate_quad([[10, 20], [30, 20], [30, 40], [10, 40]], 360 - angle)


def test_pipeline_returns_boxes_in_the_original_frame_and_crops_the_original(tmp_path, monkeypatch):
    """The model sees the turned page and boxes the block there; the response box and crop are in the original frame."""
    angle = 90
    arr = _page_with_block()
    turned = rotate_image(arr, angle)
    turned_box = [round(v) for v in _content_box_in_turned(turned, 0)]
    monkeypatch.setattr(rotation, "detect_cnn", _det(angle, 9.0))
    src = tmp_path / "doc.png"
    Image.fromarray(arr).save(src)
    client = FakeClient(_reply(turned_box))
    res = run_structured_pipeline(str(src), str(tmp_path / "out"), _cfg(), client=client)
    img = res.structured_json["images"][0]
    px = _to_pixels(img["bbox"], W, H)
    assert all(abs(a - b) <= 2 for a, b in zip(px, [100, 200, 300, 500]))
    crop = Image.open(io.BytesIO(base64.b64decode(img["data"]))).convert("L")
    assert crop.size[0] > crop.size[1] * 0.5 and crop.size[1] > crop.size[0] * 0.9   # portrait-ish block, not the turned shape
    c = np.asarray(crop)
    assert (c < 40).mean() > 0.9


def test_fallback_page_is_turned_too_and_its_boxes_map_back(tmp_path, monkeypatch):
    import app.fallback as fb
    import app.structured_pipeline as sp
    angle = 270
    arr = _page_with_block()
    turned = rotate_image(arr, angle)
    tbox = _content_box_in_turned(turned, 0)
    seen = {}

    def fake_fb(path, glyph_px, client, output_path=None, page_no=None):
        seen["img"] = np.asarray(Image.open(path).convert("L"))
        return {"metadata": {"title": None, "authors": [], "organization": None, "year": None, "doc_type": None},
                "summary": "", "semantic_chunks": [], "tables": [],
                "figures": [{"bbox": tbox, "caption": "f"}]}

    monkeypatch.setattr(fb, "extract_page_fallback", fake_fb)
    monkeypatch.setattr(rotation, "detect_cnn", _det(angle, 9.0))
    p = tmp_path / "page.png"
    Image.fromarray(arr).save(p)
    pr = _process_one_page(1, str(p), _cfg(), str(tmp_path / "out"), FakeClient("not json"),
                           fallback_client=object())
    assert pr.get("fallback") is True
    assert np.array_equal(seen["img"], turned)
    got = _to_pixels(pr["data"]["figures"][0]["bbox"], W, H)
    assert got == [100, 200, 300, 500]


# ── e. per-page orientation log ────────────────────────────────────────────

LOG_KEYS = {"detected_cw", "confidence", "acted", "applied_cw", "threshold"}


def test_log_for_an_acted_page(tmp_path, monkeypatch):
    monkeypatch.setattr(rotation, "detect_cnn", _det(180, 12.5))
    pr, _ = _run_page(tmp_path, _page_with_block(), None)
    o = pr["orientation"]
    assert LOG_KEYS <= set(o)
    assert (o["detected_cw"], o["confidence"], o["acted"], o["applied_cw"], o["threshold"]) == \
        (180, 12.5, True, 180, 6.366)


def test_log_for_a_page_that_was_not_acted_on(tmp_path, monkeypatch):
    monkeypatch.setattr(rotation, "detect_cnn", _det(270, 4.0))
    pr, _ = _run_page(tmp_path, _page_with_block(), None)
    o = pr["orientation"]
    assert LOG_KEYS <= set(o)
    assert (o["detected_cw"], o["confidence"], o["acted"], o["applied_cw"], o["threshold"]) == \
        (270, 4.0, False, 0, 6.366)


def test_page_telemetry_carries_orientation():
    rec = {"detected_cw": 90, "confidence": 9.0, "acted": True, "applied_cw": 90, "threshold": 6.366}
    out = page_telemetry([{"page": 1, "orientation": rec}])
    assert out[0]["orientation"] == rec


def test_v05_processing_log_pages_carry_orientation(tmp_path, monkeypatch):
    monkeypatch.setenv("SHREW_CONTRACT", "v0.5")
    monkeypatch.setattr(rotation, "detect_cnn", _det(90, 9.0))
    src = tmp_path / "doc.png"
    Image.fromarray(_page_with_block()).save(src)
    res = run_structured_pipeline(str(src), str(tmp_path / "out"), _cfg(), client=FakeClient(_reply()))
    pages = res.processing_log["pages"]
    assert pages[0]["orientation"]["acted"] is True and pages[0]["orientation"]["applied_cw"] == 90


# ── f. SHREW_AUTO_ROTATE switch ────────────────────────────────────────────

def test_default_is_on(monkeypatch):
    monkeypatch.delenv("SHREW_AUTO_ROTATE", raising=False)
    assert rotation.auto_rotate_enabled() is True


@pytest.mark.parametrize("val,expect", [("1", True), ("0", False), ("", True), (" 0 ", False)])
def test_env_values(monkeypatch, val, expect):
    monkeypatch.setenv("SHREW_AUTO_ROTATE", val)
    assert rotation.auto_rotate_enabled() is expect


def test_switch_off_never_calls_the_detector(tmp_path, monkeypatch, record_model_input):
    def boom(img):
        raise AssertionError("detector must not run")

    monkeypatch.setenv("SHREW_AUTO_ROTATE", "0")
    monkeypatch.setattr(rotation, "detect_cnn", boom)
    arr = _page_with_block()
    pr, _ = _run_page(tmp_path, arr, None)
    assert np.array_equal(record_model_input[0], arr)
    o = pr["orientation"]
    assert o["acted"] is False and o["applied_cw"] == 0 and o["skipped"] is True
    assert o["detected_cw"] is None and o["confidence"] is None


def test_switch_on_runs_the_detector_once_per_page(tmp_path, monkeypatch):
    calls = []

    def det(img):
        calls.append(1)
        return Orientation(0, 0.0, 0.0, 0.0, 0)

    monkeypatch.setenv("SHREW_AUTO_ROTATE", "1")
    monkeypatch.setattr(rotation, "detect_cnn", det)
    _run_page(tmp_path, _page_with_block(), None)
    assert len(calls) == 1


def test_a_detector_failure_never_fails_the_page(tmp_path, monkeypatch):
    def boom(img):
        raise RuntimeError("weights missing")

    monkeypatch.setattr(rotation, "detect_cnn", boom)
    pr, _ = _run_page(tmp_path, _page_with_block(), None)
    assert pr["ok"] is True
    o = pr["orientation"]
    assert o["acted"] is False and o["applied_cw"] == 0 and "RuntimeError" in o["error"]


# ── legacy (non-structured) path ───────────────────────────────────────────

def test_legacy_pipeline_page_is_turned_before_the_vlm_call(tmp_path, monkeypatch):
    import app.pipeline as pl
    seen = {}

    def fake_transcribe(page_no, hires_path, total_pages, config, timeout=None, max_tokens=24576):
        seen["img"] = np.asarray(Image.open(hires_path).convert("L"))
        return "text", 0.1

    monkeypatch.setattr(pl, "_vlm_transcribe_one_page", fake_transcribe)
    monkeypatch.setattr(rotation, "detect_cnn", _det(90, 9.0))
    arr = _page_with_block()
    p = tmp_path / "page.png"
    Image.fromarray(arr).save(p)
    log = {}
    pl._process_one_page(1, p, p, (612.0, 792.0), 1, _cfg(), None, str(tmp_path / "out"),
                         orientation_log=log)
    assert np.array_equal(seen["img"], rotate_image(arr, 90))
    assert log[1]["acted"] is True and log[1]["applied_cw"] == 90
