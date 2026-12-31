"""shrew-ocr-preview pipeline orchestrator.

One model, two modalities, one output schema (SHREW_OCR_PREVIEW.md §2):

  * pdf/image/office -> rasterize at 200 DPI ->
    preprocess.prepare_image_bucketed (glyph-routed tile bucket, then the v2
    luminance enhancement) -> extract_page                [image modality]
  * text -> the deterministic extractor for that format
    (text_extract/msg_extract) -> paginate -> extract_text_page
                                                          [text modality]
  * csv/spreadsheet -> pages straight from the cells (cell_pages), one model
    call for summary and metadata                         [text modality]

All produce the same per-page 5-key result, so assembly.py does all the
cross-page aggregation/stitching/cropping either way. This is the single-model
successor to run_pipeline_vlm: no docling, no editor, no multi-stage.

Two renderings of the same doc record:
  * structured (default) - markdown + the full structured.json
  * raw                  - a flat readable text document (title/metadata/
                           summary header, then chunks, tables as flat_text,
                           figures as captions), stage-3 keys omitted

The model client is injectable so tests never hit a live endpoint.
"""

import base64
import difflib
import functools
import hashlib
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace

from PIL import Image
from urllib3.exceptions import NewConnectionError

logger = logging.getLogger("shrew.structured_pipeline")

from . import rasterizer
from . import rotation
from . import telemetry
from . import cell_pages, coverage, drawing_page, exact_text, last_look, lookalike, ooxml, page_pictures, page_store, second_look, sent_name, set_boxes, summary_values, table_place, titles, undrawn, word_text
from .assembly import assemble_document, build_table_composite, keeps_all_words, rows_narrower_than_head
from .doc_summary import DOC_SUMMARY_MAX_CHARS, DOC_SUMMARY_MODE, _cut_to_budget, apply_document_summary
from .models import PipelineResult
from .pipeline import CancelledException
from .preprocess import glyph_height, prepare_image, prepare_image_bucketed
from .rasterizer import classify_file, prepare_pages
from .refusal import Refusal, cause, check_page_range
from . import v05_tools
from .latex_wrap import wrap_bare_latex
from .contract import V05, V04, is_v05, normalize_v05
from .structured_page import (
    BLANK_INK_MAX, DecodePolicy, _blank_page_ink, extract_page, extract_text_page, paginate_text, parse_bool)
from .text_extract import extract_text, read_csv
from .spreadsheet_extract import check_workbook_zip_size, read_workbook
from .vlm_client import VLMClient

TRY_AGAIN = ("Convert the document again. If other documents fail in the same way, tell an administrator to "
             "restart the model server.")


class ModelBackendDownError(Refusal):
    """The model backend (VLM engine) is unreachable — a run of consecutive
    transport failures, not a per-page stumble. Raised to ABORT a conversion
    fast instead of grinding through every remaining page and returning a
    misleadingly-successful, mostly-empty document (GitLab #25: the vLLM
    engine died at page ~2014 of a 3,500-page book, and shrew-server ran the
    remaining ~1,490 pages into transport_error then returned HTTP 200)."""
    reason = "model_backend_unavailable"


class ModelEmptyAnswersError(Refusal):
    """The model server is up, and gave an empty answer for every page that has
    something to read. The document is not good, and the caller must hear it. It is
    not an outage: the server answers, and one strange document can cause this too."""
    reason = "model_empty_answers"


class NoTextError(ModelEmptyAnswersError):
    """The file has content, and the answer would have no text and no picture. An
    empty answer looks like an empty file, so the caller gets an error."""
    reason = "no_text"


# How many CONSECUTIVE transport failures mean the backend is gone (vs a
# sporadic timeout under queue pressure). Tunable; the dead-backend calls fail
# fast, so this trips within seconds of an engine death.
BACKEND_DOWN_STREAK = int(os.environ.get("SHREW_BACKEND_DOWN_STREAK", "25"))

# Classes with a deterministic extractor: these go through the text modality
# rather than being rasterized.
TEXT_CLASSES = {"text", "csv", "spreadsheet"}

# Of these, the ones made of cells: their pages come from the cells, without a
# model call (cell_pages.py).
CELL_CLASSES = {"csv", "spreadsheet"}

# Formats whose deterministic parse is already a faithful structured rendering:
# openpyxl gives real cell values as a GFM table, the MAPI/email readers give
# real header fields and body. In `raw` mode these are returned as-is — asking
# the model to re-emit them costs a round-trip per page and can only flatten
# structure it already has.
#
# NOT included: html/md/txt/rtf. Raw mode runs those through the model, which
# finds the parts and their titles; the text itself comes from the file.
RAW_DETERMINISTIC_EXTENSIONS = {
    ".xlsx", ".xlsm", ".xls", ".ods",   # spreadsheets
    ".csv",                              # tabular
    ".eml", ".msg",                      # email
}


def _b64(path) -> str | None:
    """Read a file's bytes and base64-encode them (no data-uri prefix).

    None-safe: returns None if path is falsy or the file doesn't exist.
    """
    if not path or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _page_result(page_no: int, res: dict, bucket: str | None = None) -> dict:
    """Project an extract_* result into the shape assemble_document wants,
    keeping the gate outcome so processing_log can report §5 health metrics."""
    return {
        "page": page_no,
        "ok": res["ok"],
        "data": res["data"],
        "status": res["status"],
        "schema_coerced": res.get("schema_coerced", False),
        "degenerate": res.get("degenerate", False),
        "repetition_abort": res.get("repetition_abort", False),
        # Stopped by the JSON-close guard (top-level object closed, model still
        # going). Carried as its own flag so gate_metrics can count it per doc.
        "json_close": bool(((res.get("loop_guard") or {}).get("json_close") or {}).get("fired")),
        # Which rung produced the result (none | reroll | retry_enforced |
        # retry_unenforced | fallback). schema_coerced keeps its historical
        # meaning, "rescued by the retry tier", whatever the retry's contract.
        "rescued_by": res.get("rescued_by", "none"),
        # attempts: historical ladder count (2 for any retry-tier result);
        # model_calls: exact VLM calls this page made.
        "attempts": res.get("attempts"),
        "model_calls": res.get("model_calls", res.get("attempts")),
        "bucket": bucket,
        "not_drawn": res.get("not_drawn", False),
        # v0.5 per-page telemetry (processing_log.pages): the error text and the
        # per-call trail. Internal under v0.4 (never serialized there).
        "error": res.get("error"),
        "trail": res.get("trail") or [],
        # v0.5: set when a short retry was accepted because the page is
        # near-blank ({ink, max, content_chars}); None otherwise.
        "near_blank": res.get("near_blank"),
        # Where the text of the page comes from: "model", "cells" (a workbook or
        # a CSV) or "file_text" (the model failed, the block's own text is used).
        "source": res.get("source", "model"),
        # The model's failure on a "file_text" page.
        "model_status": res.get("model_status"),
        # Set by the check against the file's own text (_check_missing_text).
        "asked_again": False,
        "incomplete": False,
    }


# §2.1 (e4): the image transform is glyph-routed tile buckets. The pre-bucket
# adapters were trained on the fixed 200->100 DPI downscale, so serving one of
# those needs `SHREW_IMAGE_TRANSFORM=dpi`. Nothing else should set it — feeding
# the bucket-trained adapter a ratio downscale is the single largest quality
# regression available (measured: 24% vs 74% clean body reads).
IMAGE_TRANSFORM = os.environ.get("SHREW_IMAGE_TRANSFORM", "bucket").strip().lower()


# Native glyph height is a fixed property of an image and the only CPU-bound
# step in the transform, so it is measured once per source file and reused —
# including by the table refiner, whose composites are built from native-scale
# crops of these same pages and therefore share their glyph height.
_GLYPH_CACHE: dict = {}
_GLYPH_CACHE_MAX = 4096


def cached_glyph_height(img: Image.Image, path=None):
    """`glyph_height` memoized on (path, size, mtime). Falls back to a plain
    measurement when there is no file identity to key on."""
    if path is None:
        return glyph_height(img)
    try:
        st = os.stat(path)
        key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    except OSError:
        return glyph_height(img)
    if key in _GLYPH_CACHE:
        return _GLYPH_CACHE[key]
    val = glyph_height(img)
    if len(_GLYPH_CACHE) >= _GLYPH_CACHE_MAX:
        _GLYPH_CACHE.clear()
    _GLYPH_CACHE[key] = val
    return val


# Legacy (pre-bucket) model-input geometry. Every page in the corpus was
# rendered at 200 DPI and halved to 100 DPI — uniformly 1700x2200 -> 850x1100,
# i.e. a long edge of 1100 (verified across the test split: no other size
# occurs). Only reachable under SHREW_IMAGE_TRANSFORM=dpi.
TRAINED_LONG_EDGE = 1100


def _model_input_src_dpi(size, config, input_class: str) -> int:
    """The src_dpi to hand prepare_image so its output lands at the trained scale.

    prepare_image scales by a pure ratio target_dpi/src_dpi — correct only when
    the source really was rendered at src_dpi. That holds for pdf/office, which
    we rasterize ourselves at config.high_dpi.

    It does NOT hold for an uploaded bitmap: rasterizer.prepare_image_pages
    passes those through at their original size, so a 400-DPI scan arrives at
    3400x4400 and the fixed halving yields 1700x2200 — four times the trained
    pixel area, well out of distribution, and slow enough to hit the request
    timeout. Derive an effective DPI from the long edge instead.

    Never upscales: a small upload (a cropped figure, a thumbnail) has no detail
    to recover, so it is enhanced at its native size rather than blown up.
    """
    if input_class != "image":
        return config.high_dpi
    long_edge = max(size)
    if long_edge <= TRAINED_LONG_EDGE:
        return config.low_dpi  # ratio 1.0 — enhance in place, don't upscale
    return max(1, round(config.low_dpi * long_edge / TRAINED_LONG_EDGE))


def _kept_or_asked(page_no: int, name: str | None, ask, client, bucket, kept: list | None) -> dict:
    """The answer for one page: from an earlier try of the same document, or from the
    model. A transport failure (timeout under queue pressure, connection reset) on
    ONE page must surface as a page-level failure record, never crash the document
    (§5.2 discipline — same as parse/schema failures).
    ``kept`` collects the names, so that the pages go away after the delivery. Without
    it nothing is stored: nobody could delete it."""
    name = name if kept is not None else None
    answer = page_store.find(name)
    if answer is not None:
        kept.append((name, True))
        return _page_result(page_no, answer, bucket)
    start = time.monotonic()
    try:
        answer = ask()
        result = _page_result(page_no, answer, bucket)
        _note_transport(client, ok=True)
    except Exception as e:
        _note_transport(client, ok=False)
        refused = isinstance(getattr(e.args[0] if e.args else None, "reason", None), NewConnectionError)
        status = getattr(getattr(e, "response", None), "status_code", None)
        return {**_page_result(page_no, {
            "ok": False, "data": None, "status": "transport_error",
            "error": cause(e), "attempts": 0, "raw_len": 0,
        }, bucket), "unreached": refused or status in (503, 504), "retry_after": second_look.retry_after(e), "lost_at": time.monotonic(),
            "too_slow": status == 504 and time.monotonic() - start >= second_look.WAIT_S}     # see second_look
    if page_store.keep(name, answer):
        kept.append((name, False))
    return result


def _process_one_page(page_no: int, hires_path, config, output_dir: str, client,
                       input_class: str = "pdf", fallback_client=None, decode=None,
                       doc_id=None, kept: list | None = None) -> dict:
    """Prepare the model input image for one page and run extraction on it, or take
    the answer of an earlier try (page_store; ``kept`` collects the names)."""
    _t0 = time.time()
    pages_dir = os.path.join(output_dir, "pages")
    os.makedirs(pages_dir, exist_ok=True)

    # Auto-rotation: the page the model sees is turned upright when the detector
    # is confident. work_path is the hires page in that frame; hires_path stays
    # the original. Boxes are mapped back below.
    work_path, orient = rotation.orient_file(hires_path, pages_dir, page_no)
    applied_cw = orient["applied_cw"]

    with Image.open(work_path) as img:
        if IMAGE_TRANSFORM == "bucket":
            # §2.1: route on this page's own measured text size. Works on the
            # NATIVE render, which is why no DPI normalization is needed here —
            # a 400-DPI upload and a 200-DPI rasterization of the same page have
            # different pixel counts but land at the same effective glyph size.
            enh, bucket = prepare_image_bucketed(img, cached_glyph_height(img, work_path))
        else:
            src_dpi = _model_input_src_dpi(img.size, config, input_class)
            enh, bucket = prepare_image(img, config.low_dpi, src_dpi), "dpi"
    model_png = os.path.join(pages_dir, f"page_{page_no:04d}_model.png")
    enh.save(model_png)

    name = page_store.key(client, decode, page_no, bucket, files=(model_png, hires_path))

    def ask():
        return extract_page(model_png, client, page_no=page_no, decode=decode, doc_id=doc_id,
                            bucket=bucket, ink_source=hires_path)
    result = _kept_or_asked(page_no, name, ask, client, bucket, kept)

    # Optional rescue: a failed page goes to the fallback model with the
    # teacher-lineage prompt, rendered glyph-aware from the NATIVE hires page
    # (generic VLMs tile arbitrary resolutions themselves — the bucket
    # pinpoints are Granite-specific and do not transfer). A rescue can only
    # upgrade a page; on any fallback failure the primary record stands.
    if not result["ok"] and fallback_client is not None:
        from . import fallback as fb
        with Image.open(work_path) as _hires_img:
            glyph_px = cached_glyph_height(_hires_img, work_path)
        data = fb.extract_page_fallback(
            work_path, glyph_px,
            fallback_client,
            output_path=os.path.join(pages_dir, f"page_{page_no:04d}_fallback.png"),
            page_no=page_no,
        )
        if data is not None and decode is not None and is_v05(decode.contract):
            # The fallback speaks the v0.4 teacher schema (2-point boxes); v0.5
            # ships one box shape, so convert before it joins the document.
            normalize_v05(data)
        if data is not None:
            shrew_calls = result.get("model_calls") or 0
            result = _page_result(page_no, {
                "ok": True, "data": data, "status": "fallback_ok",
                "error": None, "attempts": 1, "raw_len": 0,
            }, bucket)
            result["fallback"] = True
            result["rescued_by"] = "fallback"
            result["model_calls"] = shrew_calls + 1     # the shrew rungs + the fallback call
    # Both the primary and the fallback model saw the turned page: their boxes
    # are in the turned frame. Everything downstream (crops, stitching, the
    # response) works on the original frame.
    if applied_cw:
        rotation.map_page_data_to_original(result.get("data"), applied_cw)
        result["turned"] = (work_path, applied_cw)
    result["orientation"] = orient
    result["seconds"] = round(time.time() - _t0, 2)
    return result


def _call_text_page(page_no: int, text: str, client, decode=None, doc_id=None, kept: list | None = None) -> dict:
    """Run extraction on one block of extracted text. A failure is a result."""
    _t0 = time.time()

    def ask():
        return extract_text_page(text, client, page_no=page_no, decode=decode, doc_id=doc_id)
    r = _kept_or_asked(page_no, page_store.key(client, decode, page_no, text=text), ask, client, None, kept)
    r["seconds"] = round(time.time() - _t0, 2)
    return r


def _process_one_text_page(page_no: int, text: str, client, decode=None, doc_id=None, kept: list | None = None) -> dict:
    """One block of a text file. When the model fails, the block's own text is
    the page: the server holds that text, so it is never lost. The page is marked
    (``source``, ``model_status``) and counted with the fallback pages."""
    r = _call_text_page(page_no, text, client, decode, doc_id, kept)
    if not r["ok"]:
        r.update(ok=True, status="file_text", source="file_text", model_status=r["status"],
                 data=cell_pages.text_page(text))
    r["block"] = text
    return r


def _note_transport(client, ok: bool) -> None:
    """Feed the readiness trip (vlm_client, GitLab #28) with this page's transport
    outcome. Advisory: a client without base_url/model (test fakes) is skipped."""
    base_url = getattr(client, "base_url", None); model = getattr(client, "model", None)
    if not base_url or model is None:
        return
    progress = getattr(client, "progress", None)
    if not ok and progress is not None and progress.is_cancelled():
        return      # the client left; the model server did nothing wrong
    try:
        from .vlm_client import note_transport_error, note_transport_ok
        (note_transport_ok if ok else note_transport_error)(base_url, model)
    except Exception:  # never let bookkeeping fail a page
        pass


def _count_rows(html: str) -> int:
    return (html or "").count("<tr")


# Per-attempt cap for the refinement model call. The verified-good case (RFQ
# real-table composite) completes well under this; anything slower is the
# model enumerating filler from a padded form-like region, and the row-append
# fallback is already in hand.
_REFINE_TIMEOUT_S = 120


def make_table_refiner(hires_images: dict, output_dir: str, client, stats: dict,
                       decode=None, doc_id=None, turned: dict | None = None):
    """Build the stitch_tables refine hook: re-extract a detected cross-page
    table from a composite of its two fragment crops.

    The composite (fragment crops heavily padded onto a full page-sized white
    canvas — exactly trained geometry) goes through the standard
    image-modality path: prepare_image then extract_page, same
    sentinel/sampling/gates as any page. The model resolves the seam properly
    (a row split across the break, rowspan structure), which row
    concatenation cannot. ONLY the re-extraction's tables are used; whatever
    metadata/summary/chunks/figures the model reads into the synthetic image
    are discarded.

    Declines (returns None -> deterministic row-append fallback) when the
    fragments cannot fit a page canvas at native text scale (never shrinks —
    sub-scale text empirically stalls the model), when extraction fails any
    gate, or when the re-extracted table lacks a word of one of the fragments
    (the model sometimes reads only the longer one again). On success
    returns (html, crop_path); the hires composite doubles as the merged
    table's crop.
    """
    def refine(prev: dict, nxt: dict):
        stats["attempted"] = stats.get("attempted", 0) + 1
        prev_hires = hires_images.get(prev["page"])
        next_hires = hires_images.get(nxt["page"])
        if not prev_hires or not next_hires:
            return None

        # A page that was turned for the model is cut from its turned copy, so
        # the composite is upright too; its boxes move to that frame.
        prev_box, next_box = prev["bbox"], nxt["bbox"]
        if turned and prev["page"] in turned:
            prev_hires, a = turned[prev["page"]]
            prev_box = rotation.map_box_to_turned(prev_box, a)
        if turned and nxt["page"] in turned:
            next_hires, a = turned[nxt["page"]]
            next_box = rotation.map_box_to_turned(next_box, a)

        with Image.open(prev_hires) as pi, Image.open(next_hires) as ni:
            composite = build_table_composite(pi, prev_box, ni, next_box)
            # Measured on the source page while it is open: the composite is
            # built from native-scale crops of it, so it inherits that page's
            # glyph height. Measuring the composite itself would be skewed by
            # the white padding that dominates the synthetic canvas.
            glyph = cached_glyph_height(pi, prev_hires)
        if composite is None:
            return None

        crops_dir = os.path.join(output_dir, "crops")
        os.makedirs(crops_dir, exist_ok=True)
        hires_path = os.path.join(crops_dir, f"{prev['table_id']}_stitched.png")
        composite.save(hires_path)

        model_png = os.path.join(crops_dir, f"{prev['table_id']}_stitched_model.png")
        bucket = None
        if IMAGE_TRANSFORM == "bucket":
            enh, bucket = prepare_image_bucketed(composite, glyph)
            enh.save(model_png)
        else:
            # Legacy: the canvas inherits the source page's pixel size, so a
            # 400-DPI scan gives a 3400x4400 canvas. Normalize by long edge
            # exactly like _model_input_src_dpi, never upscaling.
            eff_src = max(200, round(100 * max(composite.size) / TRAINED_LONG_EDGE))
            prepare_image(composite, 100, eff_src).save(model_png)

        # Refinement is an optional enhancement — it must never be able to
        # fail the document. Any transport error (timeout included) means
        # fall back to the row-append. The timeout is deliberately tighter
        # than the default: a composite that sends the model into a slow
        # enumeration (seen live on a form-heavy page) is not worth waiting
        # 300s for when a good deterministic merge is already in hand.
        try:
            # page_no identifies the FIRST page represented by the stitched
            # cross-page composite.
            res = extract_page(model_png, client, timeout=_REFINE_TIMEOUT_S,
                               page_no=prev.get("page"), decode=decode, doc_id=doc_id,
                               bucket=bucket)
        except Exception:
            return None
        if not res["ok"] or not res["data"]:
            return None
        tables = [t for t in res["data"].get("tables", []) if t.get("html")]
        if not tables:
            return None
        best = max(tables, key=lambda t: _count_rows(t["html"]))
        # The model may legitimately return FEWER rows than the two fragments
        # combined (it joins the seam row) — but fewer than the larger single
        # fragment means content was dropped.
        if _count_rows(best["html"]) < max(_count_rows(prev.get("html", "")),
                                            _count_rows(nxt.get("html", ""))):
            return None
        if not keeps_all_words(best["html"], prev, nxt):
            stats["model_lost_text"] = stats.get("model_lost_text", 0) + 1
            return None
        stats["model_refined"] = stats.get("model_refined", 0) + 1
        return best["html"], hires_path

    return refine


def _validate_document(doc: dict) -> None:
    """Guard the invariant the markdown/structured projection relies on: every
    figure carries a unique figure_id.

    assemble_document() stamps ids on page figures, but figures appended after
    it (embedded spreadsheet media) must be stamped by the caller. A missing or
    duplicate id is an assembly defect — fail loudly here, naming the offending
    figure, rather than as a bare ``KeyError: 'figure_id'`` deep inside
    synthesize_markdown() where it looks like model output (GitLab #8).
    """
    seen: set = set()
    for i, f in enumerate(doc.get("figures", [])):
        fid = f.get("figure_id")
        if not fid:
            raise ValueError(
                f"figure[{i}] has no figure_id (caption={f.get('caption')!r})")
        if fid in seen:
            raise ValueError(f"duplicate figure_id {fid!r} in assembled document")
        seen.add(fid)


def cut_pages(page_images: dict, total: int) -> list[dict]:
    """The entry of `content_cut` for a TIFF with more pages than IMAGE_MAX_FRAMES."""
    kept = len(page_images)
    return [{"sheet": None, "what": "pages", "kept": kept, "total": total}] if kept < total else []


def build_structured_json(doc: dict, total_pages: int, contract: str = V04) -> dict:
    """Build the back-compat structured.json shape (plus a new `tables` key)
    from a doc record produced by assemble_document.

    v0.5 differences, all confined to contract="v0.5" so a v0.4 response
    stays byte-identical: tables[].bbox / images[].bbox are the model's 4-corner
    quad; tables[] gain ``description``; images[] gain ``chart_data`` when the
    model emitted one.
    """
    metadata = dict(doc["metadata"])
    metadata["type"] = doc["metadata"].get("doc_type")
    metadata["id"] = doc["doc_id"]
    metadata["file_path"] = sent_name.of(doc["file_path"])
    metadata["source_pages"] = total_pages
    metadata["num_chunks"] = len(doc["chunks"])

    # `format` describes `data`, so it is only meaningful when a crop exists.
    # Text-modality pages have no render to crop from and the model returns
    # null bboxes there (§2), so every figure/table on that path is caption-only
    # — claiming "png" with data: null would advertise an image that cannot exist.
    tables = []
    for t in doc["tables"]:
        data = _b64(t.get("crop_path"))
        tables.append({
            "table_id": t["table_id"],
            "page": t["page"],
            "pages": t.get("pages", [t["page"]]),
            # Long tables are split into <=3-page segments so no single entry
            # outgrows an embedding/model context. Segments of one logical
            # table are linked both directions and each repeats the header
            # row: `continues` names the previous segment, `continued_by` the
            # next (null for ordinary tables / chain ends).
            "continues": t.get("continues"),
            "continued_by": t.get("continued_by"),
            "bbox": t["bbox"],
            "caption": t["caption"],
            "html": t["html"],
            "flat_text": t["flat_text"],
            "format": "png" if data else None,
            "data": data,
        })
        if is_v05(contract):
            tables[-1]["description"] = t.get("description")
            # A sign for the reader; the table itself stays as the model gave it.
            tables[-1]["rows_narrower_than_head"] = rows_narrower_than_head(t["html"]) if t.get("by_model") else None

    images = []
    for i, f in enumerate(doc["figures"], start=1):
        data = _b64(f.get("crop_path"))
        images.append({
            "index": i,
            "data": data,
            "format": "png" if data else None,
            "caption": f["caption"],
            # v0.3.13: the model's per-figure description now reaches the
            # output (and so the retrieval index). None when not emitted.
            "description": f.get("description"),
            "page": f["page"],
            "bbox": f["bbox"],
        })
        if is_v05(contract) and f.get("chart_data") is not None:
            images[-1]["chart_data"] = f["chart_data"]

    return {
        "metadata": metadata,
        "summary": doc["doc_summary"],
        "semantic_chunks": doc["chunks"],
        "tables": tables,
        "images": images,
    }


def _by_page(items: list) -> dict:
    """Bucket units (chunks/tables/figures, each carrying a `page`) by page."""
    out: dict = {}
    for it in items:
        out.setdefault(it["page"], []).append(it)
    return out


def _norm_caption(s) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower()).rstrip(".")


# A figure/table caption is very often ALSO emitted as a semantic chunk — 73.5%
# of ground-truth captions are (measured over 6k test labels), so it is a
# trained convention, not a model defect: the caption is both page text (a
# chunk, so it is retrievable) and figure metadata (a bbox, so it is croppable).
# We never drop it from structured_json.semantic_chunks — that is the eval'd
# surface. These helpers only de-duplicate the RENDERED markdown/raw views.
_CAPTION_MATCH_RATIO = 0.9


def _pages_of(item: dict) -> set:
    return set(item.get("pages") or [item.get("page")])


def _chunk_matches_caption(chunk: dict, caption_norm: str) -> bool:
    if not caption_norm:
        return False
    for field in (chunk.get("content"), chunk.get("title")):
        cn = _norm_caption(field)
        if cn and difflib.SequenceMatcher(None, cn, caption_norm).ratio() >= _CAPTION_MATCH_RATIO:
            return True
    return False


def _beyond_caption(text: str | None, caption: str | None) -> str:
    """What the text has beside the caption: "" when it only repeats it."""
    text, caption = text or "", caption or ""
    same = re.search(r"\s+".join(map(re.escape, caption.split())), text, re.I) if caption.split() else None
    rest = "\n\n".join(p for p in (text[:same.start()].strip(), text[same.end():].strip()) if p) if same else text.strip()
    found = coverage.words(rest)
    if same:
        return rest if found else ""
    return rest if set(found) - set(coverage.words(caption)) else ""


def _figure_placements(doc: dict) -> tuple[dict, set]:
    """Map a caption-placeholder chunk to the figure it echoes.

    The model emits a figure's caption both as a figures[] entry (with a bbox,
    so it can be cropped) and as a semantic_chunk (73.5% of GT captions do
    this). That chunk's position in reading order is the only within-page
    signal we have for WHERE the figure belongs — the 5-key output carries no
    other ordering. So we render the image ref at that chunk's position instead
    of dumping it at the page bottom.

    Returns (placements, placed): placements maps chunk_id -> (figure, caption);
    placed is the set of (figure_id, caption) that found a home inline. First match
    wins; each chunk and each caption is used at most once. Only a chunk of the same page counts: a
    list of figures has the same captions.
    """
    placements: dict = {}
    placed: set = set()
    used_chunks: set = set()
    for f in doc["figures"]:
        if not f.get("crop_path") or f.get("whole_page"):
            continue  # no image to link — nothing to place; a whole page takes the place of no line
        for caption in page_pictures.captions(f):
            cap = _norm_caption(caption)
            if not cap:
                continue
            for ch in doc["chunks"]:
                if ch["chunk_id"] in used_chunks:
                    continue
                if _pages_of(ch) & _pages_of(f) and _chunk_matches_caption(ch, cap):
                    placements[ch["chunk_id"]] = f, caption
                    used_chunks.add(ch["chunk_id"])
                    placed.add((f["figure_id"], caption))
                    break
    return placements, placed


def _picture_lines(figure: dict, number: int, placed: set) -> list[str]:
    """The lines at the end of a page for the captions of a picture that have no place in the text."""
    own = page_pictures.captions(figure) or [""]
    left = [c for c in own if (figure["figure_id"], c) not in placed]
    if figure.get("crop_path"):
        return [f"![{caption}](img:{number})" for caption in left]
    # No crop (null bbox, or a text-modality page with nothing to crop from). An
    # ![](img:N) ref here would point at an image that isn't in the response.
    return [f"[Figure: {caption or 'untitled'}]" for caption in left]


def _caption_placeholders(doc: dict) -> dict[str, str]:
    """{chunk_id: its text beside the caption} for the chunks that repeat the
    caption of a figure or table."""
    caps = [(c, _pages_of(x)) for x in [*doc["figures"], *doc["tables"]] if not x.get("whole_page") for c in page_pictures.captions(x) if _norm_caption(c)]
    found: dict[str, str] = {}
    for ch in doc["chunks"]:
        cap = next((c for c, pages in caps if pages & _pages_of(ch) and _chunk_matches_caption(ch, _norm_caption(c))), None)
        if cap is not None:
            found[ch["chunk_id"]] = _beyond_caption(ch.get("content"), cap)
    return found


# A title of only these words is the model's label for a caption, not a heading.
_CAPTION_LABELS = {"caption", "figure", "photo", "image", "picture"}


def synthesize_markdown(doc: dict) -> str:
    """Deterministic reconstruction of a document's markdown, one block per
    page wrapped in ``<page N> ... </page N>`` tags (matching the legacy
    pipeline's output shape). Within each page: its chunks as headed sections
    (verbatim — this is the retrieval-eval'd surface), then its tables (html
    verbatim, below the caption if no chunk of the page has it; between the
    chunks when the file proves the place, see table_place), then a ``![caption](img:index)`` reference per figure.

    When a figure's caption already appears as a chunk on the page, the image
    ref drops the redundant caption (``![](img:N)``) rather than printing it a
    second time; the image link and the chunk both survive.

    The per-page 5-key model gives no within-page ordering, so a page's
    chunks/tables/figures are emitted in that fixed order; a chunk stitched
    across a page break is emitted under its origin page.
    """
    fig_index = {f["figure_id"]: i for i, f in enumerate(doc["figures"], start=1)}
    chunks_by_page = _by_page(doc["chunks"])
    tables_by_page = _by_page(doc["tables"])
    figures_by_page = _by_page(doc["figures"])
    placements, placed = _figure_placements(doc)

    blocks = []
    for page in doc["pages"]:
        p = page["page"]
        parts, text_at = [], set()      # text_at: the parts that are text of the page
        for chunk in chunks_by_page.get(p, []):
            if chunk["chunk_id"] in placements:
                # This chunk is a figure's caption echoed in reading order.
                # Render the image ref HERE, where the figure belongs. The
                # caption rides along as the image's alt text, so it is not
                # repeated; a heading of its own and other text stay.
                fig, caption = placements[chunk["chunk_id"]]
                title = chunk.get("title") or ""
                there = _CAPTION_LABELS.union(coverage.words(caption))
                own = [w for w in coverage.words(title) if w not in there]
                if len(own) > 1 or own and not any(w.startswith(own[0]) for w in there):    # a cut title ends in half a word
                    parts.append(f"## {title}")
                parts.append(f"![{caption}](img:{fig_index[fig['figure_id']]})")
                if rest := _beyond_caption(chunk.get("content"), caption):
                    text_at.add(len(parts))
                    parts.append(rest)
                continue
            title = chunk.get("title")
            if title:
                parts.append(f"## {title}")
            content = chunk.get("content") or ""
            if content:
                text_at.add(len(parts))
                parts.append(content)
        shown = f" {' '.join(coverage.words(' '.join(parts)))} "
        # The text of a text file has its tables already.
        tables = []
        for t in [] if p in doc.get("exact_pages", ()) else tables_by_page.get(p, []):
            caption = (t.get("caption") or "").strip()
            has_caption = not caption or f" {' '.join(coverage.words(caption))} " in shown
            tables.append((t["html"] if has_caption else f"{caption}\n\n{t['html']}",
                           t.get("between") if len(t.get("pages") or [p]) == 1 else None))
        parts = table_place.put([(part, i in text_at) for i, part in enumerate(parts)], tables)
        for f in figures_by_page.get(p, []):
            parts += _picture_lines(f, fig_index[f["figure_id"]], placed)
        parts += [page_pictures.line_of_not_made(f) for f in doc.get("not_made", ()) if f["page"] == p]
        inner = "\n\n".join(parts)
        blocks.append(f"<page {p}>\n{inner}\n</page {p}>")

    # Figures with no home in the page loop above — embedded spreadsheet media
    # carry page=None (nothing was rasterized), so they fall under no real page.
    # Emit them in a trailing block at the document end so the markdown retains
    # them (GitLab #8). The <page N> tag must stay numeric — the UI parser only
    # matches /^<page (\d+)>$/ — so we use the page after the last rendered one.
    rendered = {page["page"] for page in doc["pages"]}
    orphans = [line for f in doc["figures"] if f["page"] not in rendered
               for line in _picture_lines(f, fig_index[f["figure_id"]], placed)]
    if orphans:
        p = max((x for x in rendered if isinstance(x, int)), default=0) + 1
        inner = "\n\n".join(orphans)
        blocks.append(f"<page {p}>\n{inner}\n</page {p}>")

    return "\n\n".join(blocks).strip()


def _texts_of_pages(doc: dict):
    """A function: the markdown of one page."""
    parts = {part: _by_page(doc[part]) for part in ("pages", "chunks", "tables", "figures")}
    return lambda page: synthesize_markdown({**doc, **{part: of_page.get(page, []) for part, of_page in parts.items()}})


_META_LABELS = (
    ("title", "Title"),
    ("authors", "Authors"),
    ("organization", "Organization"),
    ("year", "Year"),
    ("doc_type", "Type"),
)

# Fixed section order. Every one is emitted on every document, even when empty,
# so a consumer can split on /^# / and rely on finding the same headers rather
# than probing for which ones happen to be present.
RAW_SECTIONS = ("Metadata", "Summary", "Content", "Tables", "Figures")

_EMPTY_SECTION = "(none)"

# Chunk content is arbitrary markdown and routinely contains its own headings —
# a title page comes back with a literal "# <document title>" in the body. Left
# alone those collide with the section headers above and break the /^# / split
# that makes fixed sections worth having. Demote every heading inside a section
# body one level (capped at h6) so nothing but a section starts at h1.
_HEADING_RX = re.compile(r"^(#{1,5})(\s)", re.M)


def _demote_headings(text: str) -> str:
    return _HEADING_RX.sub(r"#\1\2", text)


def render_raw_text(doc: dict) -> str:
    """Flatten a doc record into a plain readable text document.

    The `raw` rendering, in fixed sections:

        # Metadata   title/authors/organization/year/type, one per line
        # Summary    the joined document summary
        # Content    chunks, in <page N> blocks
        # Tables     each table's flat_text, tagged with its page
        # Figures    each figure's caption, tagged with its page

    Tables and figures live in their own sections rather than inline so the
    layout is deterministic, and each entry carries "(page N)" so page
    locality survives the move. No base64, no HTML — flat_text is the
    linearized "Header | Header / cell | cell" projection.
    """
    meta = doc.get("metadata") or {}
    sections: dict[str, str] = {}

    # ── Metadata ────────────────────────────────────────────────────────────
    meta_lines = []
    for key, label in _META_LABELS:
        value = meta.get(key)
        if not value:
            continue
        if isinstance(value, list):
            value = ", ".join(str(v) for v in value)
        meta_lines.append(f"{label}: {value}")
    meta_lines.append(f"Pages: {len(doc.get('pages') or [])}")
    sections["Metadata"] = "\n".join(meta_lines)

    # ── Summary ─────────────────────────────────────────────────────────────
    sections["Summary"] = doc.get("doc_summary") or ""

    # ── Content ─────────────────────────────────────────────────────────────
    # Content is chunk *content* only — no chunk titles (the model's section
    # labels add noise to a flat reading), and a caption that is also a chunk is
    # left out, because it appears once in the Tables/Figures sections below.
    chunks_by_page = _by_page(doc["chunks"])
    placeholders = _caption_placeholders(doc)
    blocks = []
    for page in doc["pages"]:
        p = page["page"]
        parts: list[str] = []
        for chunk in chunks_by_page.get(p, []):
            content = placeholders.get(chunk["chunk_id"], chunk.get("content"))
            if content:
                parts.append(_demote_headings(content))
        if parts:
            blocks.append(f"<page {p}>\n" + "\n\n".join(parts) + f"\n</page {p}>")
    sections["Content"] = "\n\n".join(blocks)

    # ── Tables ──────────────────────────────────────────────────────────────
    table_blocks = []
    for i, t in enumerate(doc["tables"], start=1):
        tpages = t.get("pages", [t["page"]])
        where = (f"page {t['page']}" if len(tpages) == 1
                 else f"pages {tpages[0]}–{tpages[-1]}")
        head = f"## Table {i} ({where})"
        if t.get("caption"):
            head += f" — {t['caption']}"
        # flat_text already leads with the caption when there is one, so use
        # it verbatim under the heading.
        table_blocks.append(f"{head}\n\n{t['flat_text'] or ''}".rstrip())
    sections["Tables"] = "\n\n".join(table_blocks)

    # ── Figures ─────────────────────────────────────────────────────────────
    figure_blocks = []
    for i, f in enumerate(doc["figures"], start=1):
        caption = f.get("caption") or "untitled"
        figure_blocks.append(f"## Figure {i} (page {f['page']}) — {caption}")
    sections["Figures"] = "\n\n".join(figure_blocks)

    out = []
    for name in RAW_SECTIONS:
        body = sections.get(name, "").strip()
        out.append(f"# {name}\n\n{body or _EMPTY_SECTION}")
    return "\n\n".join(out).strip()


def rescued_by_counts(page_results: list[dict]) -> dict:
    """Per-document tally of which rung produced each page (every value present,
    zeros included, so an absent rung is visibly zero rather than missing)."""
    from .structured_page import RESCUED_BY
    out = {k: 0 for k in RESCUED_BY}
    for pr in page_results:
        k = pr.get("rescued_by", "none")
        out[k] = out.get(k, 0) + 1
    return out


def attempt_counts(page_results: list[dict]) -> dict:
    """Per-document attempt histogram ({"1": n, "2": n, ...}, historical
    `attempts` values) and the exact total of VLM calls."""
    hist: dict = {}
    for pr in page_results:
        a = pr.get("attempts")
        if a is not None:
            hist[str(a)] = hist.get(str(a), 0) + 1
    calls = sum(pr.get("model_calls") or 0 for pr in page_results)
    return {"attempts": dict(sorted(hist.items())), "model_calls": calls}


_PAGE_FIELDS = ("page", "ok", "status", "bucket", "rescued_by", "model_calls",
                "repetition_abort", "degenerate", "json_close", "schema_coerced",
                "seconds", "error", "trail", "near_blank", "orientation",
                "source", "model_status", "asked_again", "incomplete")


def page_telemetry(page_results: list[dict]) -> list[dict]:
    """processing_log.pages (v0.5): one record per page, in page order — status,
    rescue rung, exact model calls, loop-guard outcome, wall seconds, and the
    per-call trail (rung, finish_reason, verdict, chars, abort_at_chars,
    max_window_ratio, seconds). Benchmarks read loop/retry behaviour from here."""
    out = []
    for pr in page_results:
        rec = {k: pr.get(k) for k in _PAGE_FIELDS}
        rec["fallback"] = bool(pr.get("fallback"))
        out.append(rec)
    return out


def fallback_page_numbers(page_results: list[dict]) -> list[int]:
    return [pr["page"] for pr in page_results
            if pr.get("status") in ("fallback_ok", "file_text") or pr.get("incomplete")]


def gate_metrics(page_results: list[dict]) -> dict:
    """§3/§5 health signals, per document.

    first-pass parse-fail rate, zlib-hit rate and coerced-retry success rate
    are the preview's live health signals; drift against the §6 baselines
    (parse-fail ~0.010, degeneration ~0.005) is the early warning that the
    serving input distribution shifted.
    """
    n = len(page_results)
    coerced = sum(1 for pr in page_results if pr.get("schema_coerced"))
    degenerate = sum(1 for pr in page_results if pr.get("degenerate"))
    aborted = sum(1 for pr in page_results if pr.get("repetition_abort"))
    buckets: dict = {}
    for pr in page_results:
        if pr.get("bucket"):
            buckets[pr["bucket"]] = buckets.get(pr["bucket"], 0) + 1
    # On a "file_text" page the model's own failure is what the gates count.
    statuses = [pr.get("model_status") or pr.get("status") for pr in page_results]
    # A page needed the retry tier iff it was coerced or ended in any failure.
    retried = coerced + sum(1 for s in statuses
                            if s in {"failed", "degenerate", "overlong_failed",
                                     "empty_completion"})
    return {
        "pages": n,
        "first_pass_ok": sum(1 for s in statuses if s == "ok"),
        "schema_coerced": coerced,
        "degenerate": degenerate,
        # Loops caught mid-generation by the §5.2 streaming guard. These are a
        # SUBSET of `degenerate` — the abort is what marks the page looped, so a
        # rising split between the two says the guard is doing the catching and
        # the whole-string §5.1 gate is only seeing what got past it.
        "repetition_aborted": aborted,
        # Prefill cost varies ~3.5x across buckets, so throughput planning and
        # any batching heuristic keys off this distribution (§2.1).
        "buckets": buckets,
        "oversize_filtered": sum(1 for s in statuses if s == "oversize"),
        # Pages whose stream exceeded the wall-clock bound (varied-gibberish
        # grind the zlib guard cannot see). Not counted in `retried` — the
        # abort deliberately skips the enforcement retry.
        "wall_clock_aborts": sum(1 for s in statuses if s == "wall_clock_abort"),
        # Coerced retries rejected by the density floor — well-formed JSON whose
        # content was hallucination slop (~1% of the page's real text). Counted
        # failed so they never poison retrieval silently.
        "coerced_empty": sum(1 for s in statuses if s == "coerced_empty"),
        # Pages where shrew failed and the page came another way: from the
        # fallback model (teacher-lineage prompt), or, in a text file, from the
        # file's own text. Downstream can filter on this.
        "fallback_pages": len(fallback_page_numbers(page_results)),
        "empty_completions": sum(1 for s in statuses if s == "empty_completion"),
        # Pages whose stream was stopped by the JSON-close guard (top-level
        # object closed, generation still going). Counted even when zero so a
        # guard that never fires is visibly never firing, not silently absent.
        "json_close_stops": sum(1 for pr in page_results if pr.get("json_close")),
        "overlong_failed": sum(1 for s in statuses if s == "overlong_failed"),
        "first_pass_fail_rate": round((n - sum(1 for s in statuses if s == "ok")) / n, 4) if n else 0.0,
        "degeneration_rate": round(degenerate / n, 4) if n else 0.0,
        "coerce_success_rate": round(coerced / retried, 4) if retried else None,
    }


def _raw_deterministic(file_path, output_dir, config, input_class,
                        start_time, progress) -> PipelineResult:
    """raw mode for the text family: return the deterministic parse as-is.

    No model call — see the call site for why. `total_pages` is 1 because the
    extractor produces one continuous document, not paginated output.
    """
    if progress is not None:
        progress.emit(10, f"Reading {input_class} input...")

    cuts: list[dict] = []
    clean_markdown = extract_text(file_path, input_class, output_dir, cuts=cuts)

    with open(os.path.join(output_dir, "clean.md"), "w", encoding="utf-8") as f:
        f.write(clean_markdown)

    if progress is not None:
        progress.emit(95, "Document extracted")

    return PipelineResult(clean_markdown, {}, {
        "total_pages": 1,
        "total_figures": 0,
        "total_time_seconds": round(time.time() - start_time, 2),
        "failed_pages": 0,
        "failed_page_numbers": [],
        "content_cut": cuts,
        "page_notes": [],
        "modality": "deterministic",
        "gates": gate_metrics([]),
    })


def _extract_and_caption_media(file_path, output_dir, client, decode=None,
                               doc_id=None, cuts: list | None = None) -> list[dict]:
    """Embedded workbook pictures -> image-modality captions.

    The picture goes through the normal bucket prep + extract_page, and we
    keep ONLY the caption-ish output (first figure caption, else the page
    summary) — the model is the semantics source here, never the data source.
    A failed caption still ships the image, uncaptioned.
    """
    from .spreadsheet_extract import extract_spreadsheet_media

    try:
        media = extract_spreadsheet_media(file_path, output_dir, cuts=cuts)
    except Exception as e:
        logger.warning(f"embedded-media extraction failed: {e}")
        return []

    out = []
    for m in media:
        caption = None
        try:
            with Image.open(m["path"]) as img:
                enh, _bucket = prepare_image_bucketed(img.convert("RGB"))
            prepped = m["path"] + ".prepped.png"
            enh.save(prepped)
            res = extract_page(prepped, client, decode=decode, doc_id=doc_id, bucket=_bucket,
                               ink_source=m["path"])
            if res.get("ok") and res.get("data"):
                sj = res["data"]
                figs = [f for f in (sj.get("figures") or [])
                        if isinstance(f, dict) and f.get("caption")]
                caption = (figs[0]["caption"] if figs else None) or sj.get("summary")
        except Exception as e:
            logger.warning(f"caption call failed for {m['path']}: {e}")
        prefix = f"Embedded image (sheet '{m['sheet']}')"
        m["caption"] = f"{prefix}: {caption}" if caption else prefix
        out.append(m)
    return out


def _select_text_blocks(blocks, page_range):
    """Pick the (page_no, block) pairs inside a 1-indexed inclusive page_range.

    Mirrors the image modality (rasterizer._raster_worker): page numbers stay
    the original block indices, bounds are clamped to [1, len(blocks)], and a
    range starting past the last block — or reversed — selects nothing. None
    means the whole document.
    """
    numbered = list(enumerate(blocks, start=1))
    if not page_range:
        return numbered
    start, end = page_range
    start = max(1, start)
    end = min(end, len(blocks))
    return [pair for pair in numbered if start <= pair[0] <= end]


def _extract_text_pages(file_path, output_dir, config, input_class, client, progress,
                        decode=None, doc_id=None, pagination: dict | None = None, kept=None,
                        cuts: list | None = None):
    """Text modality: deterministic extractor -> paginate -> per-page model call.

    Honors config.page_range (1-indexed inclusive) exactly like the image
    modality: only blocks inside the range are scheduled for model work, page
    numbers keep their original block indices, and the returned total_pages is
    always the whole document's block count (matching prepare_pages(), which
    reports len(doc) regardless of the requested slice). Without this a
    spreadsheet that expands to thousands of blocks submitted every one — a
    pages=1-3 request would still run the full workbook.
    """
    if progress is not None:
        progress.emit(5, f"Reading {input_class} input...")

    text = extract_text(file_path, input_class, output_dir, cuts=cuts)
    from .contract import V05_TEXT_PAGE_MAX_TOKENS
    from .structured_page import DecodePolicy as _DecodePolicy
    text_v05 = is_v05((decode or _DecodePolicy.from_env()).contract)
    blocks = paginate_text(text, max_tokens=V05_TEXT_PAGE_MAX_TOKENS if text_v05 else None,
                           stats=pagination)
    total_pages = len(blocks)
    if text_v05 and pagination is not None:
        pagination.update(pages=total_pages, max_tokens=V05_TEXT_PAGE_MAX_TOKENS,
                          split_oversize_line=pagination.get("split_oversize_line", 0),
                          data_uri_payloads_removed=pagination.get("data_uri_payloads_removed", 0))
        if pagination["split_oversize_line"]:
            logger.info("text pagination: %d line(s) over the page bound were split "
                        "(split_oversize_line)", pagination["split_oversize_line"])

    # Bound model work to the requested range BEFORE anything is submitted.
    check_page_range(config.page_range, len(blocks))
    selected = _select_text_blocks(blocks, config.page_range)

    if progress is not None:
        progress.emit(10, f"Extracting pages (0/{len(selected)})...", pages_done=0, pages_failed=0, total_pages=len(selected))

    results: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=max(1, config.vlm_concurrency)) as pool:
        futures = {
            pool.submit(_process_one_text_page, i, block, client, decode, doc_id, kept): i
            for i, block in selected
        }
        done = 0
        for fut in as_completed(futures):
            results[futures[fut]] = fut.result()
            done += 1
            if progress is not None:
                progress.emit(10 + int(75 * done / max(1, len(selected))),
                              f"Extracting pages ({done}/{len(selected)})...",
                              pages_done=done, pages_failed=0, total_pages=len(selected))
                if progress.is_cancelled():
                    for pending in futures:
                        pending.cancel()
                    raise CancelledException()

    # The model server gave no answer for any block: that is an outage, and the
    # caller must hear it and try again. (One lost connection is only a marked page.)
    if results and all(r.get("model_status") == "transport_error" for r in results.values()):
        raise ModelBackendDownError(
            f"There is no answer from the model server for any of {len(results)} text pages. {TRY_AGAIN}")

    return [results[i] for i in sorted(results)], total_pages, text


def _cell_pages(file_path, output_dir, config, input_class, client, progress,
                decode=None, doc_id=None, summary_mode=None, summary_max_chars=None):
    """A workbook or a CSV: pages straight from the cells.

    The model is asked once, for the summary and the metadata, on a short
    extract. When that call fails, no cell is touched: the summary is the list of
    the sheets, and the report has ``mode_used`` = ``sheet_list``.

    Returns (page results, total pages, summary, summary report, workbook report,
    cuts).
    """
    if progress is not None:
        progress.emit(5, f"Reading {input_class} input...")
    sheets = ([read_csv(file_path)] if input_class == "csv"
              else read_workbook(file_path, output_dir))
    pages, sheet_report = cell_pages.build_pages(sheets)
    check_page_range(config.page_range, len(pages))
    selected = _select_text_blocks(pages, config.page_range)
    results = [_page_result(n, {"ok": True, "data": data, "status": "ok", "attempts": 0,
                                "model_calls": 0, "source": "cells"})
               for n, data in selected]
    for r in results:
        r["seconds"] = 0.0

    if progress is not None:
        progress.emit(50, "Writing the summary...")
        if progress.is_cancelled():
            raise CancelledException()
    summary, report = _cell_summary(sheets, results, client, decode, doc_id,
                                    summary_mode, summary_max_chars)
    return results, len(pages), summary, report, sheet_report, cell_pages.content_cut(sheets)


def _cell_summary(sheets, results, client, decode, doc_id, mode, max_chars) -> tuple[str | None, dict]:
    """One model call for summary and metadata. The metadata goes on the first page."""
    mode = mode or DOC_SUMMARY_MODE
    budget = DOC_SUMMARY_MAX_CHARS if max_chars is None else max_chars
    if not results or not any(s.rows or s.charts for s in sheets):
        return None, {"status": "disabled", "mode": mode, "mode_used": "none", "chars": 0, "calls": 0}
    answer = _call_text_page(1, cell_pages.digest(sheets), client, decode, doc_id)
    report = {"status": "ok", "mode": mode, "mode_used": "model_extract",
              "calls": answer.get("model_calls") or 0, "error": answer.get("error")}
    summary = None
    if answer["ok"]:
        results[0]["data"]["metadata"] = answer["data"]["metadata"]
        summary = _cut_to_budget(answer["data"].get("summary") or "", budget)
    if mode == "off":
        report.update(status="disabled", mode_used="none", chars=0)
        return None, report
    if not summary:
        report["mode_used"] = "sheet_list"
        summary = cell_pages.sheet_list(sheets)
        if len(summary) > budget:
            summary = summary[:max(0, budget - 3)].rstrip() + "..."
    report["chars"] = len(summary)
    return summary, report


def _trace_page(trace, page_no, pr, ms):
    """Record one page's completion — number + status enum only, never content.
    Telemetry is advisory: a bad status or a write failure must never surface
    into the conversion."""
    try:
        status = pr.get("status") if pr.get("status") in telemetry.PAGE_STATUSES else "failed"
        trace.page(page_no, status, ms, bucket=pr.get("bucket"),
                   retry_tier="coerced" if pr.get("schema_coerced") else None,
                   fallback=bool(pr.get("fallback_used")))
    except Exception:  # noqa: BLE001 — telemetry never breaks a conversion
        pass


def run_structured_pipeline(file_path, output_dir, config, *, progress=None,
                             client=None, raw=False, trace=None,
                             summary_mode=None, summary_max_chars=None,
                             decode=None) -> PipelineResult:
    """Turn an uploaded file into a shrew-ocr-preview PipelineResult.

    Image modality (pdf/image/office):
      1. Rasterize pages (display + hires PNGs).
      2. Per page (concurrent, ascending-order collection): build the 100-DPI
         enhanced model input from the hires render, run extract_page.

    Text modality (text/csv/spreadsheet):
      1. Run the format's deterministic extractor (xlsx via openpyxl, .msg via
         the MAPI reader, html via bs4, ...).
      2. Paginate to page-sized blocks, run extract_text_page on each.

    Either way: assemble_document stitches/aggregates the per-page 5-key
    results into one doc record (cropping figures/tables from the hires images
    when there are any), then the doc record is rendered either as markdown +
    structured.json, or — with raw=True — as a flat text document.
    """
    start_time = time.time()
    os.makedirs(output_dir, exist_ok=True)
    input_class = classify_file(file_path)
    trace = trace or telemetry.NullTrace()
    # One decode policy per document (env defaults unless the request overrode it).
    decode = decode or DecodePolicy.from_env()
    if raw and os.path.splitext(file_path)[1].lower() in RAW_DETERMINISTIC_EXTENSIONS:
        return _raw_deterministic(file_path, output_dir, config, input_class,
                                   start_time, progress)

    # The document id (content hash) is known up front so guard log lines from
    # concurrently streaming pages can be joined to their document.
    with open(file_path, "rb") as f:
        doc_id = hashlib.sha256(f.read()).hexdigest()[:16]

    client = client or VLMClient(
        base_url=config.vlm_url, model=config.vlm_model, api_key=config.api_key,
        default_timeout=1200,
    )
    from . import fallback as _fb
    fallback_client = _fb.make_fallback_client()
    client.progress = progress          # a cancelled document ends its call to the model
    if fallback_client is not None:
        fallback_client.progress = progress

    if progress is not None and progress.is_cancelled():
        raise CancelledException()

    hires_images: dict[int, str] | None = None
    text_pagination: dict = {}
    workbook_report = cell_summary = None
    kept: list[tuple[str, bool]] = []       # pages in page_store: (name, was there already)
    cuts: list[dict] = []
    page_notes: list[dict] = []
    spreadsheet_media: list[dict] = []

    if input_class in CELL_CLASSES:
        trace.phase("transcribe_start")
        page_results, total_pages, *cell_summary, workbook_report, cuts = _cell_pages(
            file_path, output_dir, config, input_class, client, progress, decode, doc_id,
            summary_mode, summary_max_chars,
        )
        trace.mark_pages_done(len(page_results))
        trace.phase("transcribe_done")
        if input_class == "spreadsheet":
            spreadsheet_media = _extract_and_caption_media(file_path, output_dir, client,
                                                           decode, doc_id, cuts=cuts)
    elif input_class in TEXT_CLASSES:
        trace.phase("transcribe_start")
        page_results, total_pages, _ = _extract_text_pages(
            file_path, output_dir, config, input_class, client, progress, decode, doc_id,
            pagination=text_pagination, kept=kept, cuts=cuts,
        )
        trace.mark_pages_done(len(page_results))
        trace.phase("transcribe_done")
        if not total_pages and os.path.getsize(file_path):
            with open(file_path, "rb") as f:
                if f.read().strip():
                    raise NoTextError("The file has content, but no text was found in it. Make sure "
                                      "that the file opens and shows the text.")
    else:
        trace.phase("rasterize_start")
        with rasterizer.RASTERIZE_LOCK:
            page_images, total_pages, page_dims = prepare_pages(
                file_path, output_dir,
                low_dpi=config.low_dpi, high_dpi=config.high_dpi,
                page_range=config.page_range,
            )
        trace.phase("rasterize_done")
        if input_class != "image":           # the range is not used for a picture
            check_page_range(config.page_range, total_pages)

        page_numbers = sorted(page_images.keys())
        n_pages = len(page_numbers)
        page_notes = getattr(page_images, "notes", [])
        if input_class == "image":
            cuts = cut_pages(page_images, total_pages)

        if progress is not None:
            progress.emit(5, f"Extracting pages (0/{n_pages})...", pages_done=0, pages_failed=0, total_pages=n_pages)

        trace.phase("transcribe_start")
        page_results_map: dict[int, dict] = {}
        down_streak = int(os.environ.get("SHREW_BACKEND_DOWN_STREAK",
                                         str(BACKEND_DOWN_STREAK)))
        consecutive_transport = 0
        with ThreadPoolExecutor(max_workers=max(1, config.vlm_concurrency)) as pool:
            submitted_at = time.time()
            futures = {
                pool.submit(
                    _process_one_page, pno, page_images[pno][1], config, output_dir,
                    client, input_class, fallback_client, decode, doc_id, kept,
                ): pno
                for pno in page_numbers
            }
            pages_done = pages_failed = 0
            for fut in as_completed(futures):
                pno = futures[fut]
                pr = fut.result()
                # Abort on client disconnect: cancel pending pages and stop. First,
                # because a cancelled call to the model looks like a lost connection.
                if progress is not None and progress.is_cancelled():
                    for pending in futures:
                        pending.cancel()
                    raise CancelledException()
                page_results_map[pno] = pr
                pages_done += 1
                pages_failed += not pr["ok"]
                # Latency here is queue+exec wall time — a rising trend across
                # completions is the signal that the model server is backing up.
                _trace_page(trace, pno, pr, int((time.time() - submitted_at) * 1000))
                trace.mark_pages_done(pages_done)
                if progress is not None:
                    pct = 5 + int(80 * pages_done / n_pages)
                    progress.emit(pct, f"Extracting pages ({pages_done}/{n_pages})...",
                                  pages_done=pages_done, pages_failed=pages_failed, total_pages=n_pages)
                # Circuit-break on a dead backend: a run of consecutive
                # transport failures is the engine gone, not a page stumble.
                # Abort loudly (the server maps this to a 5xx) rather than
                # failing every remaining page and faking a 200 (GitLab #25).
                if pr.get("status") == "transport_error":
                    consecutive_transport += 1
                    if consecutive_transport >= down_streak:
                        for pending in futures:
                            pending.cancel()
                        trace.died("transcribe_start",
                                   ModelBackendDownError("backend down"))
                        raise ModelBackendDownError(
                            f"There is no answer from the model server: {consecutive_transport} transport errors one after "
                            f"the other (through page {pno}). The conversion stopped, and the other pages were not "
                            f"converted. {TRY_AGAIN}")
                else:
                    consecutive_transport = 0
        lost = [pr for _, pr in sorted(page_results_map.items()) if second_look.is_lost(pr)]
        if lost and hasattr(client, "probe"):
            trace.phase("second_look")

            def ask_lost(pno):
                return _process_one_page(pno, page_images[pno][1], config, output_dir,
                                         client, input_class, fallback_client, decode, doc_id, kept)

            def show(left=len(lost)):
                if progress is not None:
                    progress.emit(85, f"Extracting pages ({n_pages}/{n_pages})..." + f" {left} to read again" * bool(left),
                                  pages_done=n_pages, total_pages=n_pages,
                                  pages_failed=sum(not pr["ok"] for pr in page_results_map.values()))

            def save(pr):
                page_results_map[pr["page"]] = pr
                _trace_page(trace, pr["page"], pr, int((time.time() - submitted_at) * 1000))
            second_look.look(lost, ask_lost, lambda: client.probe(timeout=3, do_inference=False)[0] == "ok",
                             config.vlm_concurrency, save, show,
                             progress.cancelled.wait if progress is not None else time.sleep,
                             progress.is_cancelled if progress is not None else lambda: False)
            if progress is not None and progress.is_cancelled():
                raise CancelledException()
            show(0)
        trace.phase("transcribe_done")

        # Collect in ascending page order regardless of completion order.
        # A page without a picture goes nowhere near the model; it can still get the file's own text.
        page_results_map.update({note["page"]: _page_result(note["page"], {
            "ok": False, "data": None, "status": "failed", "error": note["note"], "attempts": 0, "not_drawn": True})
            for note in page_notes if note["dpi"] is None})
        page_results = [page_results_map[pno] for pno in sorted(page_results_map)]
        hires_images = {n: str(hires) for n, (disp, hires) in page_images.items()}

    # Before pages are joined: is all text of the file in the page that has it?
    trace.phase("missing_text")
    _stop_on_empty_answers(page_results, file_path, output_dir, input_class, hires_images)
    other_seed = replace(decode, try1_temp=decode.try1_temp or 0.4,
                         seed_policy=decode.seed_policy + 1 if isinstance(decode.seed_policy, int)
                         else "random" if decode.seed_policy == "random" else _SECOND_ASK_SEED)
    blocks = {pr["page"]: pr["block"] for pr in page_results if pr.get("block")}
    ask_again = None
    if blocks:
        def ask_again(page_no):
            return _process_one_text_page(page_no, blocks[page_no], client, other_seed, doc_id, kept)
    elif hires_images:
        def ask_again(page_no):
            return _process_one_page(page_no, hires_images[page_no], config, output_dir, client,
                                     input_class, fallback_client, other_seed, doc_id, kept)
    missing_text_report, added_chunks = _check_missing_text(
        page_results, file_path, output_dir, input_class, ask_again, config.vlm_concurrency)
    if not added_chunks:
        _stop_without_content(page_results, hires_images)
    if page_notes and not any(pr["ok"] for pr in page_results) and all(pr.get("not_drawn") for pr in page_results):
        raise Refusal(" ".join(["The document was not converted.", *(note["note"] for note in page_notes[:3])]), "not_readable")
    without_text = _not_readable(page_results)
    added_chunks += [{"chunk_id": f"p{note['page']}_not_drawn", "pages": [note["page"]], "page": note["page"], "title": None,
                      "content": f"[{note['note']}]", "keywords": [], "section_type": "other"}
                     for note in page_notes if note["page"] in without_text]
    exact = input_class in TEXT_CLASSES and input_class not in CELL_CLASSES
    if exact:
        for pr in page_results:
            if pr["ok"] and pr["source"] == "model":
                pr["data"] = exact_text.from_file(pr["data"], pr["block"])

    # Model-refined table stitching needs the hires renders — image modality
    # only (text-modality tables have null bboxes and never stitch anyway).
    trace.phase("assemble_start")
    stitch_stats: dict = {}
    turned_pages = {pr["page"]: pr["turned"] for pr in page_results if pr.get("turned")}
    table_refiner = (make_table_refiner(hires_images, output_dir, client, stitch_stats,
                                        decode=decode, doc_id=doc_id, turned=turned_pages)
                     if hires_images else None)

    doc = assemble_document(
        doc_id, file_path, input_class, page_results,
        hires_images=hires_images, stitch=not exact,    # joined pages would lose a line break
        crops_dir=os.path.join(output_dir, "crops"),
        table_refiner=table_refiner,
    )
    doc["exact_pages"] = {pr["page"] for pr in page_results} if exact else set()

    # v0.5 post-process : wrap bare LaTeX in math delimiters, chunk text
    # only, deterministic. v0.5 contract only (v0.4 stays byte-identical); on by default,
    # SHREW_LATEX_WRAP=0 turns it off, SHREW_LATEX_WRAP_MIXED=display|inline picks how an
    # environment inside a prose line is wrapped.
    latex_wrap_report = None
    from .latex_wrap import env_settings as _latex_env
    _latex_on, mixed = _latex_env()
    model_text = input_class not in TEXT_CLASSES        # the text of a file stays as it is
    if is_v05(decode.contract) and _latex_on and model_text:
        changed = 0
        exact_pages = {pr["page"] for pr in page_results if pr["source"] == "file_text"}
        for chunk in doc["chunks"]:
            if chunk["page"] in exact_pages:
                continue                    # the file's own text stays as it is
            new_content = wrap_bare_latex(chunk.get("content"), mixed=mixed)
            if new_content != chunk.get("content"):
                chunk["content"] = new_content
                changed += 1
        latex_wrap_report = {"chunks_changed": changed, "mixed": mixed}

    # v0.5 tool passes: on by default in v0.5, switchable.
    # Before the media append: only model-transcribed figures are classified.
    figure_check_report = heading_fix_report = None
    if is_v05(decode.contract) and decode.figure_check and model_text:
        trace.phase("figure_check")
        figure_check_report = v05_tools.figure_check(doc, client,
                                                     concurrency=config.vlm_concurrency,
                                                     decode=decode)
    if is_v05(decode.contract) and decode.heading_fix and model_text:
        trace.phase("heading_fix")
        heading_fix_report = v05_tools.heading_fix(doc, client, decode=decode)
    lost_in_document, last_chunks = _last_look(page_results, doc, figure_check_report)
    added_chunks = [*added_chunks, *last_chunks]

    if spreadsheet_media:
        # Embedded workbook pictures ride the figures list so the response
        # projection ships them in images[] with their crop data. bbox stays
        # null: nothing was rendered, so there is no page geometry. They are
        # appended AFTER assemble_document(), which is the only thing that
        # stamps figure_id, so we stamp them here — deterministically, from the
        # doc_id, with an embedded-media suffix that cannot collide with the
        # page figures' ``{doc_id}_p{page}_f{i}`` scheme. synthesize_markdown()
        # indexes every figure by figure_id (GitLab #8: a missing one KeyError'd
        # the whole conversion).
        doc["figures"].extend({
            "figure_id": f"{doc_id}_embedded_f{i}",
            "caption": m["caption"], "page": None, "bbox": None,
            "description": None,  # captioned by prefix, no model description
            "crop_path": m["path"],
        } for i, m in enumerate(spreadsheet_media, start=1))

    # Fidelity cross-check BEFORE rendering: evidence-backed identifier
    # corrections must land in the doc record so markdown/structured.json
    # ship the corrected spellings.
    trace.phase("fidelity")
    for chunk in added_chunks:
        chunk["title_source"] = titles.ADDED
        _insert_chunk(doc["chunks"], chunk)
    for cut in cuts:
        if cut["what"] == "pages" and page_results:
            first = min(pr["page"] for pr in page_results)
            _insert_chunk(doc["chunks"], {
                "chunk_id": f"p{first}_pages", "pages": [first], "page": first, "title": None,
                "content": f"Only the first {cut['kept']} of {cut['total']} pages of this file are in this answer.",
                "keywords": [], "section_type": "other", "title_source": None})
        if cut["what"] == "images" and page_results:
            first = min(pr["page"] for pr in page_results)
            _insert_chunk(doc["chunks"], {
                "chunk_id": f"p{first}_pictures", "pages": [first], "page": first, "title": None,
                "content": f"Only {cut['kept']} of {cut['total']} pictures of this workbook are in this answer.",
                "keywords": [], "section_type": "other"})
    fidelity_report = _fidelity_check(
        doc, file_path, output_dir, input_class, sorted({pr["page"] for pr in page_results} - {*_not_readable(page_results)}))
    hidden_slides: list[int] = []
    if input_class == "office":
        notes, notes_cut, hidden_slides = _speaker_notes(file_path, output_dir, page_results)
        remarks, remarks_cut = _changes_and_comments(file_path, output_dir, page_results)
        notes, cuts = [*notes, *remarks], [*cuts, *notes_cut, *remarks_cut]
        for chunk in notes:
            chunk["title_source"] = titles.ADDED
            _insert_chunk(doc["chunks"], chunk)

    # Fail fast on an assembly defect (e.g. a figure with no figure_id) with a
    # descriptive error rather than a bare KeyError inside the projection.
    _validate_document(doc)
    page_pictures.same_picture_once(doc)
    not_made: list[dict] = []
    if hires_images and is_v05(decode.contract) and not raw:
        by_model = {pr["page"]: hires_images[pr["page"]] for pr in page_results
                    if pr["ok"] and pr["source"] == "model" and pr["page"] in hires_images}
        drawing_page.pictures(doc, page_dims, by_model, os.path.join(output_dir, "crops"), _texts_of_pages(doc))
        # After it: a picture that cannot be made also says that the page is a drawing.
        not_made = page_pictures.take_out_not_made(doc, hires_images)

    # Bounded document-level summary (platform ops 2026-09-23): the joined
    # per-page summaries grew linearly with page count (1.1 MB on a 3,501-page
    # handbook). Multi-page documents get ONE legacy-style summary call over
    # the first ~8k-token section; any failure yields summary: null, never a
    # concatenation. Single-page documents are untouched.
    trace.phase("doc_summary")
    markdown = functools.lru_cache(1)(lambda: synthesize_markdown(doc))
    results = {pr["page"]: pr for pr in page_results}

    def compose_summary():
        if cell_summary is not None:
            doc["doc_summary"], report = cell_summary
            return report
        return apply_document_summary(doc, markdown(), client, mode=summary_mode, max_chars=summary_max_chars,
                                      contract=decode.contract)
    doc_summary_report = summary_values.apply(
        doc, compose_summary,
        lambda page, turn: summary_values.new_summary(results[page], os.path.join(output_dir, "pages", f"page_{page:04d}_model.png"),
                                                      client, decode, turn),
        _texts_of_pages(doc), markdown, progress.is_cancelled if progress is not None else lambda: False)

    trace.phase("json_build")
    if raw:
        # Flat text rendering: no structured.json, so the server omits the
        # stage-3 keys rather than returning empty ones.
        clean_markdown = render_raw_text(doc)
        structured_json = {}
    else:
        structured_json = build_structured_json(doc, total_pages, decode.contract)
        clean_markdown = synthesize_markdown(doc)

    if progress is not None:
        progress.emit(95, "Document assembled")

    elapsed = time.time() - start_time
    processing_log = {
        "total_pages": total_pages,
        "total_figures": len(doc["figures"]),
        "total_time_seconds": round(elapsed, 2),
        # Pages whose text is NOT in the answer, as a count and by number.
        "failed_pages": sum(1 for pr in page_results if not pr["ok"]),
        "failed_page_numbers": [pr["page"] for pr in page_results if not pr["ok"]],
        "fallback_page_numbers": fallback_page_numbers(page_results),
        # What a limit cut away or the file does not hold; empty = nothing.
        "content_cut": cuts,
        # Pages that were drawn smaller (dpi) or not at all (dpi null), each with a sentence for the reader.
        "page_notes": page_notes,
        "modality": "text" if input_class in TEXT_CLASSES else "image",
        "gates": gate_metrics(page_results),
        # How the pages were decoded (temperature per rung, seed policy), so a
        # sampled run's output is attributable and reproducible from the log.
        "decode": {**decode.describe(), "rescued_by": rescued_by_counts(page_results),
                   **attempt_counts(page_results)},
        "table_stitch": {
            "attempted": stitch_stats.get("attempted", 0),
            "model_refined": stitch_stats.get("model_refined", 0),
            "model_lost_text": stitch_stats.get("model_lost_text", 0),
        },
    }

    if missing_text_report is not None:
        processing_log.update(missing_text_report)
    if lost_in_document:
        processing_log["lost_in_document"] = lost_in_document[:_MISSING_TEXT_MAX]
    if not_made:
        processing_log["pictures_not_made"] = not_made
    if hidden_slides:
        processing_log["hidden_slides"] = hidden_slides[:_MOST_HIDDEN_SLIDES]
        processing_log["hidden_slides_count"] = len(hidden_slides)
    if input_class == "spreadsheet":
        processing_log["workbook"] = {"sheets": workbook_report}
    if is_v05(decode.contract):
        processing_log["pages"] = page_telemetry(page_results)
        if input_class in TEXT_CLASSES and text_pagination:
            # split_oversize_line: lines over the page bound that were split, not refused
            processing_log["text_pagination"] = text_pagination
    if figure_check_report is not None:
        processing_log["figure_check"] = figure_check_report
    if heading_fix_report is not None:
        processing_log["heading_fix"] = heading_fix_report
    if latex_wrap_report is not None:
        processing_log["latex_wrap"] = latex_wrap_report
    processing_log["doc_summary"] = doc_summary_report
    restored = [change for pr in page_results for change in pr.get("restored") or []]
    processing_log["titles"] = titles.report(doc["chunks"])
    joined = [change for pr in page_results for change in pr.get("joined") or []]
    if fidelity_report is not None or restored or joined:
        processing_log["fidelity"] = {**(fidelity_report or {}), "restored": restored, "joined": joined}
    if joined:
        logger.info("fidelity: %d broken word(s) are whole again", len(joined))
    if restored:
        logger.warning("fidelity: %d number(s) with a look-alike character have the spelling of the file", len(restored))

    earlier = sum(was_there for _, was_there in kept)
    if earlier:
        logger.info("%d of %d pages came from an earlier try", earlier, len(page_results))
    # A page without an answer from the model server: the next try needs the others, so they stay (see page_store).
    lost = any(pr["status"] == "transport_error" for pr in page_results)
    return PipelineResult(clean_markdown, structured_json, processing_log, kept_pages=[] if lost else [name for name, _ in kept])


def _text_layer_pdf(file_path, output_dir, input_class) -> str | None:
    """The PDF whose text layer belongs to the document, if there is one."""
    if input_class == "pdf":
        path = file_path
    elif input_class == "office":
        stem = os.path.splitext(os.path.basename(file_path))[0]
        path = os.path.join(output_dir, f"{stem}.pdf")
    else:
        return None
    return path if os.path.exists(path) else None


# Lines in the report; a document with more has a larger problem than lost lines.
_MISSING_TEXT_MAX = 500
_MOST_HIDDEN_SLIDES = 500
# Labels inside figures are no fault: one large drawing has some hundred tags, and a
# search finds the drawing by them. The answer grows by about the size of the PDF's text.
_PICTURE_TEXT_MAX, _PICTURE_TEXT_MAX_CHARS = 20_000, 2_000_000
# With the fixed seed policy a second call would give the same answer again.
_SECOND_ASK_SEED = 622


def _source_lines(page_results, file_path, output_dir, input_class) -> dict[int, dict] | None:
    """{page: {"scan", "lines"}} from the file itself; None for a picture."""
    if input_class in TEXT_CLASSES:
        return {pr["page"]: {"scan": False, "lines": coverage.text_lines(pr["block"])}
                for pr in page_results if pr.get("block")}
    pdf = _text_layer_pdf(file_path, output_dir, input_class)
    if pdf is None:
        return None
    pages = rasterizer.extract_pdf_lines(pdf, [pr["page"] for pr in page_results if not pr.get("not_drawn")])
    for page in (pr["page"] for pr in page_results if pr.get("not_drawn")):
        try:
            pages.update(rasterizer.extract_pdf_lines(pdf, [page]))
        except RuntimeError as e:       # its content alone can need all the memory
            logger.warning("page %d: its own text cannot be read: %s", page, str(e).splitlines()[0])
    pages = dict(sorted(pages.items()))
    coverage.single_margin_lines({n: p["lines"] for n, p in pages.items()})
    return pages


def _stop_on_empty_answers(page_results, file_path, output_dir, input_class, hires_images) -> None:
    """Raise ModelEmptyAnswersError when the model gave an empty answer for every
    page with text or ink, and there are two or more of them. One page is not
    enough to say so; it keeps its own text and is named in the answer."""
    def is_empty(pr):
        return (pr.get("model_status") or pr["status"]) == "empty_completion"

    asked = [pr for pr in page_results if pr.get("source") != "cells"]
    empty = [pr for pr in asked if is_empty(pr)]
    if len(empty) < 2:
        return
    try:
        source = _source_lines(page_results, file_path, output_dir, input_class) or {}
    except Exception as e:  # noqa: BLE001 - then the ink of the page decides
        logger.warning("empty answers: the file's own text cannot be read: %s", type(e).__name__)
        source = {}

    def has_content(pr):
        if any(line["kind"] in ("body", "once") for line in (source.get(pr["page"]) or {}).get("lines", [])):
            return True
        ink = _blank_page_ink((hires_images or {}).get(pr["page"]))
        return ink is not None and ink >= BLANK_INK_MAX

    if any(not is_empty(pr) and has_content(pr) for pr in asked):
        return
    expected = sum(has_content(pr) for pr in empty)
    if expected >= 2:
        raise ModelEmptyAnswersError(
            f"{expected} of {expected} pages that have text or a picture got an empty answer. The model server is up. "
            f"{TRY_AGAIN}")


def _stop_without_content(page_results, hires_images) -> None:
    """The last check: raise when no page has text or a picture in the answer, and
    one of them has ink on it. A blank scan is no error. A blank form is no error
    too: the model answered well and found nothing to read. The reader then gets
    the picture of the page. An outage comes first: nobody has looked at the pages,
    so nobody can say that they are blank."""
    asked = [pr for pr in page_results if not pr.get("not_drawn")]
    if asked and all(not pr["ok"] and (pr.get("model_status") or pr["status"]) == "transport_error" for pr in asked):
        raise ModelBackendDownError(f"There is no answer from the model server for any page. {TRY_AGAIN}")
    if not hires_images or not page_results:
        return
    if any(pr["ok"] and (coverage.page_text(pr["data"]).strip() or pr["data"].get("figures")) for pr in page_results):
        return
    inks = [_blank_page_ink(hires_images.get(pr["page"])) for pr in page_results]
    with_ink = sum(ink is not None and ink >= BLANK_INK_MAX for ink in inks)
    if not with_ink:
        return
    if all(pr["ok"] for pr in page_results):
        for pr, ink in zip(page_results, inks):
            if ink is not None and ink >= BLANK_INK_MAX:
                pr.update(page_image=True, model_status="no_text")
        return
    kinds = sorted({str(pr.get("model_status") or pr["status"]) for pr in page_results})
    if kinds == ["empty_completion"]:
        raise ModelEmptyAnswersError(
            f"{with_ink} of {with_ink} pages that have text or a picture got an empty answer. The model server is up. "
            f"{TRY_AGAIN}")
    raise NoTextError(f"The result has no text, but {with_ink} of {len(page_results)} pages have text or a picture "
                      f"(page status: {', '.join(kinds)}). Convert the document again.")


def _compare(page: dict, data: dict) -> coverage.PageCheck:
    try:
        return coverage.check_page(page["lines"], data, picture=page.get("picture", False))
    except Exception as e:  # noqa: BLE001 - a check must never cost the document
        logger.warning("missing text check: a page cannot be compared: %s", type(e).__name__)
        return coverage.PageCheck()


def _restore_numbers(pr: dict, data: dict, source: dict[int, dict], file_tokens: set[str]) -> None:
    """Office files: numbers with a look-alike character get the spelling of the file (see lookalike)."""
    try:
        pr["restored"] = [{"page": pr["page"], **change}
                          for change in lookalike.restore(source[pr["page"]]["lines"], data, file_tokens)]
    except Exception as e:  # noqa: BLE001 - a correction must never cost the document
        logger.warning("numbers are not compared with the file: %s", type(e).__name__)


def _correct_page(pr: dict, data: dict, source: dict[int, dict], file_tokens: set[str], input_class: str) -> None:
    if input_class == "office":
        _restore_numbers(pr, data, source, file_tokens)
    try:                                    # "Odaly s" is "Odalys" in the text of the page
        pr["joined"] = [{"page": pr["page"], **change}
                        for change in lookalike.join_broken_words(source[pr["page"]]["lines"], data, file_tokens)]
    except Exception as e:  # noqa: BLE001 - a correction must never cost the document
        logger.warning("broken words are not looked for: %s", type(e).__name__)


def _use_own_text(pr: dict, text: str) -> None:
    """A page that the model failed on gets the text of the file."""
    pr.update(ok=True, status="file_text", source="file_text", model_status=pr["status"],
              data=cell_pages.text_page(text), page_image=True)


def _boxes_without_mark(page_results, source: dict[int, dict], add: bool = False) -> list[dict]:
    """The set check boxes and radio buttons of a form whose state is not in the answer. With ``add``, the mark goes
    into the text when the page shows it and its place is without doubt. The others are named."""
    out = []
    for pr in page_results:
        boxes = (source.get(pr["page"]) or {}).get("boxes")
        if not pr["ok"] or not boxes:
            continue
        try:
            found = set_boxes.lost(boxes, coverage.page_text(pr["data"]))
        except Exception as e:  # noqa: BLE001 - a check must never cost the document
            logger.warning("check boxes: a page cannot be compared: %s", type(e).__name__)
            continue
        lines = [line["text"] for line in source[pr["page"]].get("lines") or [] if line["kind"] != "hidden"]
        for box in found:
            added = add and "write" in box and set_boxes.write(pr["data"], lines, *box["write"])
            out.append({"page": pr["page"], "text": box["text"], "added": added,
                        **({"numbers": box["numbers"]} if "numbers" in box and not added else {})})
    return out


def _still_short(page: dict, data: dict, added: list[dict]) -> bool:
    """With the added lines too, the page has less than half of the file's text. A check that fails proves nothing: True."""
    check = _compare(page, {**data, "semantic_chunks": [*(data.get("semantic_chunks") or []), *added]})
    return check.incomplete or not check.usable


def _joined_tags(pr: dict, source: dict[int, dict], labels: list[str]) -> list[str]:
    """Tags from the circles of a drawing that are not in the answer in one piece."""
    page = source.get(pr["page"]) or {}
    if page.get("scan") or not page.get("tags"):
        return []
    text = "\n".join([coverage.page_text(pr.get("data") or {}), *labels])
    return [tag for tag in page["tags"] if not re.search(rf"(?<!\w){tag.replace('-', '[- ]?')}(?!\w)", text)]


def _first_labels(labels: list[dict]) -> list[dict]:
    room, kept = _PICTURE_TEXT_MAX_CHARS, []
    for label in labels[:_PICTURE_TEXT_MAX]:
        room -= len(label["text"])
        if room < 0:
            break
        kept.append(label)
    return kept


def _outside_page_text(source: dict[int, dict]) -> dict:
    """The status fields for text that the file holds outside of the visible page. It never goes into the answer's text."""
    found = {n: page["outside"] for n, page in sorted(source.items()) if page.get("outside")}
    return {
        "outside_page_text": [{"page": n, **entry} for n, outside in found.items() for entry in outside["texts"]][:rasterizer.OUTSIDE_LINES],
        "outside_page_text_lines": sum(outside["count"] for outside in found.values()),
    } if found else {}


def _check_missing_text(page_results, file_path, output_dir, input_class,
                        ask_again=None, concurrency=1) -> tuple[dict | None, list[dict]]:
    """Compare each page with the file's own text, before pages are joined.

    - A page that has less than half of the text is asked for once more
      (``ask_again``), and the better answer is used. When it is still incomplete,
      it is named with the fallback pages. ``incomplete_pages`` names it only when
      it has less than half of the text after the lines are added, too.
    - A failed page of a PDF with good text gets that text, but not when a picture
      covers the page: a stamp on a scan must not stand for the page.
    - A block of a text file that stays incomplete gets the text of the file.
    - The other blocks of a text file need no line: their text is cut from the file
      afterwards (exact_text).
    - A line that is surely missing goes on the returned list of chunks, for the
      end of its page. Other lines are only reported.

    Page results are changed in place. Returns (report, chunks); the report is
    None when the file has no text of its own to compare. Never fails a
    conversion. SHREW_MISSING_TEXT=0 turns the check off, "report" adds nothing.
    """
    mode = os.environ.get("SHREW_MISSING_TEXT", "add").strip().lower()
    if mode in ("0", "off", "false"):
        return None, []
    add = mode != "report"
    is_text = input_class in TEXT_CLASSES
    try:
        source = _source_lines(page_results, file_path, output_dir, input_class)
    except Exception as e:  # noqa: BLE001 - a check must never cost the document
        logger.warning("missing text check: the file's own text cannot be read: %s", type(e).__name__)
        source = {}
    if source is None:
        return None, []

    may_correct = os.environ.get("SHREW_FIDELITY", "1") != "0" and os.environ.get("SHREW_FIDELITY_CORRECT", "1") != "0"
    file_tokens = {t for page in source.values() for line in page["lines"] for t, _, _ in lookalike.tokens(line["text"])
                   } if may_correct else set()

    checks: dict[int, coverage.PageCheck] = {}
    asked = [pr for pr in page_results if not pr.get("not_drawn")]
    outage = bool(asked) and all(pr["status"] == "transport_error" for pr in asked)
    for pr in page_results:
        page = source.get(pr["page"]) or {"scan": True, "lines": []}
        if pr["ok"] and pr["source"] == "model":
            if may_correct and not page["scan"]:
                _correct_page(pr, pr["data"], source, file_tokens, input_class)
            checks[pr["page"]] = coverage.PageCheck() if page["scan"] else _compare(page, pr["data"])
        elif not pr["ok"] and add and not is_text and not outage and not (page["scan"] or page["picture"]):
            text = coverage.own_text(page["lines"])
            if coverage.is_sound(text):
                _use_own_text(pr, text)

    again = [pr for pr in page_results if pr["page"] in checks and checks[pr["page"]].incomplete]
    if again and ask_again is not None:
        def ask(pr):
            try:
                return ask_again(pr["page"])
            except Exception as e:  # noqa: BLE001 - the first answer stays
                logger.warning("missing text check: page %d, second call: %s", pr["page"], type(e).__name__)
                return {"ok": False}

        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            for pr, new in zip(again, pool.map(ask, again)):
                calls = (pr.get("model_calls") or 0) + (new.get("model_calls") or 0)
                if new["ok"]:
                    if may_correct:
                        new["page"] = pr["page"]
                        _correct_page(new, new["data"], source, file_tokens, input_class)
                    check = _compare(source[pr["page"]], new["data"])
                    if check.usable and check.lost < checks[pr["page"]].lost:
                        pr.update(new)
                        checks[pr["page"]] = check
                pr.update(asked_again=True, model_calls=calls)

    for pr in page_results:
        if pr["page"] in checks:
            page = source.get(pr["page"]) or {"scan": True, "lines": []}
            try:
                titles.mark(pr["data"], page["lines"], not (page["scan"] or page.get("picture")))
            except Exception as e:  # noqa: BLE001 - then the titles count as not checked
                logger.warning("the titles of page %d are not checked: %s", pr["page"], type(e).__name__)
            try:
                table_place.mark(pr["data"], page["lines"])
            except Exception as e:  # noqa: BLE001 - then the tables stand at the end of the page
                logger.warning("the place of the tables of page %d is not known: %s", pr["page"], type(e).__name__)

    missing: list[dict] = []
    labels: list[dict] = []
    for pr in page_results:
        n = pr["page"]
        found = checks[n].labels if n in checks else []
        labels += [{"page": n, "text": text} for text in [*found, *_joined_tags(pr, source, found)]]
    chunks: list[dict] = []
    short: list[int] = []
    for pr in page_results:
        n, check = pr["page"], checks.get(pr["page"])
        if check is None:
            continue
        pr["incomplete"] = check.incomplete
        if check.incomplete and is_text and add:
            # The block is exact and in order: better than a short answer with lines after it.
            pr.update(status="file_text", source="file_text", model_status="incomplete",
                      data=cell_pages.text_page(pr["block"]))
            if _still_short(source[n], pr["data"], []):
                short.append(n)
            continue
        if is_text:
            if check.incomplete:
                short.append(n)
            continue                        # its text comes from the file (exact_text): nothing is missing
        sure = [line["text"] for line in check.lines if line["sure"]] if add else []
        if sure:
            chunks.append({"chunk_id": f"p{n}_added", "pages": [n], "page": n, "title": coverage.ADDED_TITLE,
                           "content": "\n\n".join(sure), "keywords": [], "section_type": "other"})
        if check.incomplete and _still_short(source[n], pr["data"], chunks[-1:] if sure else []):
            short.append(n)
        missing += [{"page": n, "text": line["text"], "added": add and line["sure"],
                     **({"numbers": line["numbers"]} if line.get("numbers") else {})} for line in check.lines]
    missing = sorted([*missing, *_boxes_without_mark(page_results, source, add)], key=lambda line: line["page"])
    letters_report = {}
    lost = _undrawn_letters(page_results, file_path, output_dir) if input_class == "office" else []
    if lost:
        by_page: dict[int, list[str]] = {}
        for paragraph in lost:
            by_page.setdefault(paragraph["page"], []).append(paragraph["text"])
        if add:
            chunks += [{"chunk_id": f"p{n}_letters", "pages": [n], "page": n, "title": coverage.ADDED_TITLE,
                        "content": "\n\n".join(texts), "keywords": [], "section_type": "other"} for n, texts in by_page.items()]
        scripts = sorted({undrawn.script(c) for paragraph in lost for c in paragraph["letters"]})
        letters_report = {"letters_without_font": {"paragraphs": len(lost), "pages": sorted(by_page), "scripts": scripts}}
        logger.warning("no font for some letters (%s) in %d paragraph(s) of the file", ", ".join(scripts), len(lost))
    if missing:
        logger.warning("missing text: the model left out %d line(s) on %d page(s); %d added",
                       len(missing), len({m["page"] for m in missing}), sum(m["added"] for m in missing))
    # A slide has its own page. In a text document, the page is that of the text before the paragraph.
    on_slide = os.path.splitext(file_path)[1].lower() in rasterizer.SLIDE_EXTENSIONS
    missing += [{"page": p["page"], "text": p["text"], "added": add, **({} if on_slide else {"page_estimated": True})}
                for p in lost]
    no_points = [n for n, c in checks.items() if not c.numbers_compared]
    return {
        **letters_report,
        **(_outside_page_text(source) if input_class == "pdf" else {}),
        **({"numbers_not_compared_pages": no_points} if no_points else {}),
        "missing_text": missing[:_MISSING_TEXT_MAX],
        "missing_text_lines": len(missing),
        "picture_text": _first_labels(labels),
        "picture_text_lines": len(labels),
        "incomplete_pages": short,
        "not_compared_pages": [n for n, c in checks.items() if not c.usable or (source.get(n) or {}).get("covered")],
    }, chunks


def _last_look(page_results, doc, figure_check_report) -> tuple[list[dict], list[dict]]:
    """(text of the pages that the finished document does not have, chunks with it)."""
    mode = os.environ.get("SHREW_MISSING_TEXT", "add").strip().lower()
    if mode in ("0", "off", "false"):
        return [], []
    try:
        dropped = [f.get("caption") for f in (figure_check_report or {}).get("dropped") or []]
        lost = last_look.lost(page_results, doc, dropped)
    except Exception as e:  # noqa: BLE001 - a check must never cost the document
        logger.warning("last look: the document cannot be compared with its pages: %s", type(e).__name__)
        return [], []
    if not lost:
        return [], []
    by_page: dict[int, list[str]] = {}
    for piece in lost:
        if piece.get("sure", True):
            by_page.setdefault(piece["page"], []).append(piece["text"])
    logger.warning("last look: %d piece(s) of text on %d page(s) were not in the finished document", len(lost), len({p["page"] for p in lost}))
    add = mode != "report"
    chunks = [{"chunk_id": f"p{n}_last", "pages": [n], "page": n, "title": coverage.ADDED_TITLE,
               "content": "\n\n".join(texts), "keywords": [], "section_type": "other"} for n, texts in by_page.items()] if add else []
    return [{"page": p["page"], "text": p["text"], "added": add and p.get("sure", True)} for p in lost], chunks


def _not_readable(page_results) -> list[int]:
    """Pages that were not drawn and whose text was not read. No other step opens them."""
    return [pr["page"] for pr in page_results if pr.get("not_drawn") and not pr["ok"]]


def _undrawn_letters(page_results, file_path, output_dir) -> list[dict]:
    """The paragraphs of an Office file with letters that no font of the image has (see undrawn)."""
    pdf = _text_layer_pdf(file_path, output_dir, "office")
    if pdf is None:
        return []
    try:
        source = rasterizer.printed_file(file_path, output_dir)
        check_workbook_zip_size(source)
        pages = dict(enumerate(rasterizer.extract_pdf_pages(pdf, _not_readable(page_results)), start=1))
        # A letter that the model read is on the picture, also when the text of the PDF lacks it.
        read = "\n".join(coverage.page_text(pr["data"]) for pr in page_results if pr["ok"])
        asked = {pr["page"] for pr in page_results}
        return [p for p in undrawn.find(source, "\n".join([*pages.values(), read]), pages) if p["page"] in asked]
    except Exception as e:  # noqa: BLE001 - a check must never cost the document
        logger.warning("letters without a font: the file cannot be compared: %s", type(e).__name__)
        return []


def _speaker_notes(file_path, output_dir, page_results) -> tuple[list[dict], list[dict], list[int]]:
    """(a chunk for each slide with speaker notes, and for each hidden slide; what
    could not be read; the numbers of the hidden slides). The page picture does not show them, so the model cannot."""
    stem, ext = os.path.splitext(os.path.basename(file_path))
    if ext.lower() not in rasterizer.SLIDE_EXTENSIONS:
        return [], [], []
    try:
        if ext.lower() != ".pptx":
            rasterizer.run_libreoffice("pptx", file_path, output_dir)
            file_path = os.path.join(output_dir, f"{stem}.pptx")
        check_workbook_zip_size(file_path)
        slides = ooxml.slide_notes(file_path)
    except Exception as e:  # noqa: BLE001 - the notes must never cost the slides
        logger.warning("the speaker notes cannot be read: %s", type(e).__name__)
        return [], [{"sheet": None, "what": "speaker_notes", "kept": 0, "total": 1}], []
    chunks, hidden = [], []
    for n, slide in enumerate(slides, start=1):
        if not any(pr["page"] == n for pr in page_results):
            continue
        if slide["hidden"]:
            hidden.append(n)
        for title, text in (("Hidden slide", "This slide is hidden in the presentation." if slide["hidden"] else ""),
                            ("Speaker notes", slide["notes"]), ("Comments", "\n\n".join(slide["comments"]))):
            if text:
                chunks.append({"chunk_id": f"p{n}_{title.split()[0].lower()}", "pages": [n], "page": n, "title": title,
                               "content": text, "keywords": [], "section_type": "other"})
    return chunks, [], hidden


def _changes_and_comments(file_path, output_dir, page_results) -> tuple[list[dict], list[dict]]:
    """(a line on the first page of a text document that has tracked changes, and
    its comments after the last page; what could not be read)."""
    if os.path.splitext(file_path)[1].lower() not in rasterizer.TEXT_DOCUMENTS or not page_results:
        return [], []
    try:
        source = rasterizer.word_file(file_path, output_dir)
        check_workbook_zip_size(source)
        changed, comments = word_text.has_changes(source), word_text.comments(source)
    except Exception as e:  # noqa: BLE001 - they must never cost the pages
        logger.warning("tracked changes and comments cannot be read: %s", type(e).__name__)
        return [], [{"sheet": None, "what": "changes_and_comments", "kept": 0, "total": 1}]
    pages = [pr["page"] for pr in page_results]
    chunks = []
    cuts = []
    if changed:
        accepted = rasterizer.changes_were_accepted(output_dir)
        how = ("The text here is the text after the changes. Deleted text is left out."
               if accepted else
               "Deleted and new text can stand side by side here: check each number in the original file.")
        chunks.append((min(pages), "Tracked changes", f"This file has tracked changes. {how}"))
        cuts.append({"sheet": None, "what": "tracked_changes", "kept": 0 if accepted else 1, "total": 1})
    if comments:
        chunks.append((max(pages), "Comments", "\n\n".join(comments)))
    return [{"chunk_id": f"p{n}_{title.split()[0].lower()}", "pages": [n], "page": n, "title": title,
             "content": text, "keywords": [], "section_type": "other"} for n, title, text in chunks], cuts


def _insert_chunk(chunks: list[dict], chunk: dict) -> None:
    """Put a chunk after the last one of its page."""
    at = next((i for i, c in enumerate(chunks) if c["page"] > chunk["page"]), len(chunks))
    chunks.insert(at, chunk)


def _fidelity_check(doc, file_path, output_dir, input_class, only=None) -> dict | None:
    """Cross-check model output against the source's deterministic text layer,
    and apply evidence-backed identifier corrections to the doc in place.

    Available for born-digital PDFs and office docs (the LibreOffice PDF that
    prepare_pages produced carries a text layer; it sits in output_dir).
    Scanned PDFs and image uploads have no deterministic source → None, and
    the response carries no fidelity key: "unavailable", never "all clear".
    Best-effort — a failure here must never fail a conversion. Corrections
    (unique-match identifiers only — see fidelity.apply_corrections) are
    recorded per flag; SHREW_FIDELITY_CORRECT=0 keeps flags but rewrites
    nothing; SHREW_FIDELITY=0 disables the whole layer.
    """
    if os.environ.get("SHREW_FIDELITY", "1") == "0":
        return None
    src_pdf = _text_layer_pdf(file_path, output_dir, input_class)
    if src_pdf is None:
        return None
    try:
        from .fidelity import apply_corrections, check_document
        source_text = rasterizer.extract_pdf_text(src_pdf, only)
        report = check_document(doc, source_text)
        if report is not None:
            report["corrected"] = apply_corrections(doc, report)
        return report
    except Exception as e:  # noqa: BLE001 — advisory layer, never fatal
        logger.warning(f"fidelity check skipped: {e}")
        return {"not_compared": "The text of this document was not compared with the text of its file: the comparison failed."}
