# shrew_ocr/orientation: page orientation (work item #791)

Finds the clockwise turn (0, 90, 180 or 270 degrees) that makes a page upright, and turns a page and its
4-point boxes. CPU only, deterministic, no network.

## Copy rule

This folder is self-contained: Python files import only numpy, cv2 and the standard library, and the only
data file is `orient_cnn.npz`. shrew-server carries an exact copy of the folder. A test in
shrew-training (`shrew_ocr/tests/test_orientation.py::test_package_imports_only_numpy_cv2_and_stdlib`)
fails when any other import or file is added.

## API

| call | result |
|---|---|
| `detect(img)` | text-line arm (numpy + cv2 rules, no weights): `Orientation(angle_cw, confidence, axis_score, flip_score, n_glyphs)` |
| `cnn.detect_cnn(img)` | patch-CNN arm (numpy forward, weights in `orient_cnn.npz`): same `Orientation` fields; `confidence` = mean per-patch log-probability margin between the best and the second-best turn |
| `apply_upright(img, threshold)` / `cnn.apply_upright_cnn(img, threshold)` | `(image, info)`; the page is turned only when `confidence >= threshold`, otherwise the input object is returned unchanged |
| `rotate_image(img, angle_cw)` | exact clockwise turn (no resampling) |
| `rotate_quad(quad, angle_cw)` | 4-point box in 0-1000 page coordinates, turned with the page; the point order is kept, so a box in the element's own reading frame (TL, TR, BR, BL) stays in that frame |

`angle_cw` is always the clockwise turn that makes the page upright. `img` is a uint8 array, gray or BGR.

## Threshold

There is no default threshold. The value and the arm come from the #791 eval report (hard-case set at 4
turns, upright val pages with hand-checked truth, tune set from TRAIN pages). Below the threshold, the page
goes to the model as it is.

## Weights

`orient_cnn.npz` is trained by `shrew_ocr/scripts/orientation/train_cnn.py` on 64x64 patches cut by
`core.page_patches` from shrew TRAIN pages (never val, never eval sets). The training record (pages,
patches, epochs, hold-out accuracy, sha256 of the file) is in the #791 report.

Current file: CNN v4 (#791, 12-14), widths 24/48/64/96, 12 epochs, hold-out patch accuracy 0.865,
sha256 `3c2400222753a362e2e84e117c2caaab6d7ebcf504434586b5c105b5641846c5`. Training data = the v3 data plus
synthetic hard negatives (upright TRAIN pages with a sideways furniture block pasted in) and more printout pages.
Strict threshold 6.366. CNN v3 (sha 31b7aa46..., threshold 8.27) stays at commit 788c3109.

## Determinism

The forward pass runs in float64 and the four turn scores are rounded to 6 decimals before the turn and the
confidence are chosen. The BLAS thread count changes the summation order; in float32 that moved the
confidence by ~1e-5 between 1 and 8 threads. A test checks that 1 and 8 threads give the same output.
