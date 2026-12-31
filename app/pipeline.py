"""Pipeline orchestrator — VLM transcription pipeline.

Flow: Prepare pages → per-page (VLM transcription ∥ figure detection) → assemble → structured extraction

Produces: {markdown, images[], metadata, summary, chunks}
"""

import base64
import io
import json
import logging
import os
import re
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .generation import get_generation_params
from PIL import Image

from .docling_client import create_figure_converter, detect_figures
from .models import PipelineConfig, PipelineResult
from .prompts import DIRECT_CONVERT_PROMPT, FIGURE_CLASSIFY_PROMPT
from .rasterizer import RASTERIZE_LOCK, classify_file, prepare_pages
from .refusal import Refusal, check_page_range
from .text_extract import extract_text
from .structured import (
    _approx_tokens,
    chunk_one_section,
    extract_metadata,
    generate_summary,
    load_chunk_pipeline,
    patch_chunk_headings,
    semantic_chunk,
)
from . import rotation
from .vlm_client import VLMClient, make_image_content, make_text_content


_STREAM_STAGE3 = os.environ.get("SHREW_STREAM_STAGE3", "true").lower() in ("true", "1", "yes")

logger = logging.getLogger("shrew.pipeline")

# pypdfium2 uses a C library that is not thread-safe — serialize all rasterization.
# Shared with structured_pipeline.py via rasterizer.RASTERIZE_LOCK so legacy and
# v2 pipelines can't drive pdfium concurrently.
_rasterize_lock = RASTERIZE_LOCK

# Padding in pixels added to detected bboxes when cropping figures
FIGURE_CROP_PAD_X = 15
FIGURE_CROP_PAD_Y = 30


class CancelledException(Exception):
    """Raised when client disconnects and processing should stop."""
    pass


class VLMTranscriptionError(Exception):
    """Retryable VLM transcription failure."""
    def __init__(self, message: str, elapsed: float):
        super().__init__(message)
        self.elapsed = elapsed


# ── Adaptive repetition loop detection ─────────────────────────────────────

_METRICS_PATH = Path(__file__).parent / "page_metrics.json"


class PageMetrics:
    """Persistent per-page VLM metrics with adaptive thresholds.

    Persists max_time and max_chars across documents in a JSON file.
    Thresholds linearly tighten from generous defaults to learned values
    over the first 10 documents.
    """

    INITIAL_TIMEOUT = 600.0      # seconds, used for doc 1
    INITIAL_CHAR_LIMIT = 10_000  # chars, used for doc 1
    MARGIN = float(os.environ.get("VLM_TIMEOUT_MARGIN", "1.5"))
    RAMP_DOCS = 10               # docs to fully tighten thresholds

    # ONE lock for every instance: each request builds its own PageMetrics
    # over the same on-disk file, so a per-instance lock serialized nothing —
    # concurrent docs raced the read-modify-write and could regress the
    # learned timeouts (audit issue #13).
    _SHARED_LOCK = threading.Lock()

    def __init__(self, vlm_concurrency: int = 4):
        self._lock = PageMetrics._SHARED_LOCK
        self._vlm_concurrency = vlm_concurrency
        self._concurrency_changed = False
        # Persistent state (loaded from / saved to disk)
        self.docs_processed: int = 0
        self.pages_processed: int = 0
        self.max_time_s: float = 0.0
        self.max_chars: int = 0
        # Per-document session state (not persisted)
        self._session_times: list[float] = []
        self._session_sizes: list[int] = []
        self._load()

    def _load(self) -> None:
        try:
            if _METRICS_PATH.exists():
                data = json.loads(_METRICS_PATH.read_text())
                self.docs_processed = data.get("docs_processed", 0)
                self.pages_processed = data.get("pages_processed", 0)
                self.max_time_s = data.get("max_time_s", 0.0)
                self.max_chars = data.get("max_chars", 0)
                stored_concurrency = data.get("vlm_concurrency", 4)
                if stored_concurrency != self._vlm_concurrency and self.max_time_s > 0:
                    scale = self._vlm_concurrency / stored_concurrency
                    logger.info(
                        f"Concurrency changed {stored_concurrency} → {self._vlm_concurrency}, "
                        f"scaling max_time_s {self.max_time_s:.1f}s → {self.max_time_s * scale:.1f}s"
                    )
                    self.max_time_s *= scale
                    self._concurrency_changed = True
                logger.info(
                    f"Loaded page metrics: {self.docs_processed} docs, "
                    f"max_time={self.max_time_s:.1f}s, max_chars={self.max_chars}"
                )
        except Exception as e:
            logger.warning(f"Failed to load page metrics: {e}")

    def _save(self) -> None:
        try:
            data = {
                "docs_processed": self.docs_processed,
                "pages_processed": self.pages_processed,
                "max_time_s": round(self.max_time_s, 2),
                "max_chars": self.max_chars,
                "vlm_concurrency": self._vlm_concurrency,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            # Atomic replace: a reader must never observe a half-written file
            # (a truncate-then-write mid-read reset the whole learned ramp).
            tmp = _METRICS_PATH.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, indent=2))
            os.replace(tmp, _METRICS_PATH)
        except Exception as e:
            logger.warning(f"Failed to save page metrics: {e}")

    def _lerp(self, initial: float, learned: float) -> float:
        if self.docs_processed >= self.RAMP_DOCS or learned <= 0:
            return learned if learned > 0 else initial
        t = self.docs_processed / self.RAMP_DOCS
        return initial + (learned - initial) * t

    @property
    def timeout(self) -> float:
        with self._lock:
            if self.max_time_s <= 0:
                return self.INITIAL_TIMEOUT
            learned = self.max_time_s * self.MARGIN
            return max(30.0, self._lerp(self.INITIAL_TIMEOUT, learned))

    @property
    def char_threshold(self) -> int:
        with self._lock:
            if self.max_chars <= 0:
                return self.INITIAL_CHAR_LIMIT
            learned = int(self.max_chars * self.MARGIN)
            return max(5000, int(self._lerp(self.INITIAL_CHAR_LIMIT, learned)))

    def record_page(self, elapsed: float, chars: int) -> None:
        with self._lock:
            self._session_times.append(elapsed)
            self._session_sizes.append(chars)

    def is_outlier(self, chars: int) -> bool:
        return chars > self.char_threshold

    def is_time_outlier(self, elapsed: float) -> bool:
        if self.max_time_s <= 0:
            return False
        return elapsed > self.max_time_s * self.MARGIN

    def finish_document(self) -> None:
        with self._lock:
            if not self._session_times:
                return
            session_max_time = max(self._session_times)
            session_max_chars = max(self._session_sizes)
            if self._concurrency_changed:
                # First doc at new concurrency — replace time, don't merge
                self.max_time_s = session_max_time
                self._concurrency_changed = False
            else:
                self.max_time_s = max(self.max_time_s, session_max_time)
            self.max_chars = max(self.max_chars, session_max_chars)
            self.docs_processed += 1
            self.pages_processed += len(self._session_times)
            self._session_times.clear()
            self._session_sizes.clear()
            self._save()
            logger.info(
                f"Updated page metrics: {self.docs_processed} docs, "
                f"max_time={self.max_time_s:.1f}s, max_chars={self.max_chars}"
            )


def _has_repetition_loop(text: str, window: int = 200, min_repeats: int = 3) -> bool:
    """Detect repetitive text loops in VLM output."""
    if len(text) < window * min_repeats:
        return False
    tail = text[-window:]
    return text.count(tail) >= min_repeats


class _StreamingSectioner:
    """Incremental version of structured._section_document.

    Pages arrive in order. We accumulate paragraphs until adding the next
    paragraph would exceed `max_tokens`, then emit a section and seed the
    next section with `overlap_tokens` worth of trailing paragraphs.
    Final partial section is returned by `flush()`.
    """

    def __init__(self, max_tokens: int = 9000, overlap_tokens: int = 1000):
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self._paras: list[str] = []
        self._tokens: int = 0
        self._overlap = ""

    def _emit_current(self) -> dict:
        content = "\n\n".join(self._paras)
        section = {
            "content": content,
            "section_index": -1,  # caller assigns
            "total_sections": -1,
            "token_count": self._tokens,
            "overlap": self._overlap,
        }
        # Seed next section with overlap from end of current
        overlap_paras: list[str] = []
        overlap_tok = 0
        for p in reversed(self._paras):
            pt = _approx_tokens(p)
            if overlap_tok + pt > self.overlap_tokens:
                break
            overlap_paras.insert(0, p)
            overlap_tok += pt
        self._paras = overlap_paras
        self._tokens = overlap_tok
        self._overlap = "\n\n".join(overlap_paras)
        return section

    def add_text(self, text: str) -> list[dict]:
        """Append text to the buffer; return any sections that became complete."""
        emitted: list[dict] = []
        for para in text.split("\n\n"):
            para = para.strip()
            if not para:
                continue
            para_tokens = _approx_tokens(para)
            if self._tokens + para_tokens > self.max_tokens and self._paras:
                emitted.append(self._emit_current())
            self._paras.append(para)
            self._tokens += para_tokens
        return emitted

    def flush(self) -> list[dict]:
        """Return any remaining buffered text as a final section."""
        if not self._paras:
            return []
        content = "\n\n".join(self._paras)
        section = {
            "content": content,
            "section_index": -1,
            "total_sections": -1,
            "token_count": self._tokens,
            "overlap": self._overlap,
        }
        self._paras = []
        self._tokens = 0
        self._overlap = ""
        return [section]


# ── Per-page helpers ────────────────────────────────────────────────────────


def number_images(markdown: str, count: int, offset: int) -> str:
    """Change the picture numbers of a page (0 to count - 1) to those of the document, each one once."""
    return re.sub(r"\(img:(\d+)\)", lambda m: f"(img:{int(m[1]) + offset})" if int(m[1]) < count else m[0], markdown)


def without_wrapper(answer: str) -> str:
    """The answer without the ``` lines that the model put around all of it. A code block of the page stays."""
    text = answer.strip()
    lines = text.split("\n")
    if not re.fullmatch(r"```(?:markdown|md)?\s*", lines[0], re.I):
        return text
    fences = [i for i, line in enumerate(lines) if line.lstrip().startswith("```")]
    if len(fences) % 2:                     # the wrapper has no end
        return "\n".join(lines[1:]).strip()
    if fences[-1] != len(lines) - 1 or len(fences) > 2 and lines[0].strip() == "```" and lines[fences[1]].strip() == "```":
        return text                         # the page begins with a code block
    return "\n".join(lines[1:-1]).strip()


def _vlm_transcribe_one_page(
    page_no: int,
    hires_path: Path,
    total_pages: int,
    config: PipelineConfig,
    timeout: int | None = None,
    max_tokens: int = 24576,
    notes: dict | None = None,
) -> tuple[str, float]:
    """Transcribe one page directly from its image via VLM.

    Returns (text, elapsed_seconds).
    """
    logger.info(f"VLM transcribe: starting page {page_no}")
    vlm = VLMClient(
        base_url=config.vlm_url,
        model=config.vlm_model,
        api_key=config.api_key,
    )

    user_content = [
        make_image_content(hires_path, detail="high"),
        make_text_content(f"Page {page_no} of {total_pages}."),
    ]

    params = get_generation_params(config.vlm_model, "transcribe")
    start = time.time()
    try:
        result = vlm.simple_completion(
            system_prompt=DIRECT_CONVERT_PROMPT,
            user_content=user_content,
            max_tokens=max_tokens,
            timeout=timeout,
            **params,
        )
        text = without_wrapper(result)
        if notes is not None:
            notes.pop(page_no, None)
            if vlm.last_finish_reason == "length":
                logger.warning(f"VLM transcribe: page {page_no} is cut at {max_tokens} tokens")
                notes[page_no] = "cut_at_max_tokens"
            elif vlm.last_finish_reason == "repetition":
                logger.warning(f"VLM transcribe: the model server stopped page {page_no}, because its text repeated")
                notes[page_no] = "repeated_text"

        elapsed = time.time() - start
        logger.info(f"VLM transcribe: page {page_no} -> {len(text)} chars in {elapsed:.1f}s")
        return text, elapsed

    except Exception as e:
        elapsed = time.time() - start
        logger.error(f"VLM transcribe failed on page {page_no} after {elapsed:.1f}s: {e}")
        raise VLMTranscriptionError(str(e), elapsed) from e


def _classify_figure_crop(
    crop_image: Image.Image,
    config: PipelineConfig,
) -> bool:
    """Classify a cropped region as figure (True) or artifact (False) via VLM."""
    buf = io.BytesIO()
    crop_image.save(buf, format="PNG")
    b64_data = base64.b64encode(buf.getvalue()).decode("utf-8")
    data_uri = f"data:image/png;base64,{b64_data}"

    # Use Doc Processing model when available, fall back to main VLM
    if not config.accurate and config.shrew_vllm_url:
        vlm = VLMClient(base_url=config.shrew_vllm_url, model="Qwen3.5-2B")
    else:
        vlm = VLMClient(
            base_url=config.vlm_url,
            model=config.vlm_model,
            api_key=config.api_key,
        )

    user_content = [
        {"type": "image_url", "image_url": {"url": data_uri, "detail": "low"}},
        make_text_content("Classify this cropped region."),
    ]

    params = get_generation_params(vlm.model, "classify_figure")

    # llama.cpp requires LoRA adapters in every request (even at scale 0)
    if config.shrew_lora_format == "llamacpp" and config.shrew_lora_map:
        extra = params.get("extra_params") or {}
        extra["lora"] = [{"id": aid, "scale": 0.0} for aid in config.shrew_lora_map.values()]
        params["extra_params"] = extra
    try:
        result = vlm.simple_completion(
            system_prompt=FIGURE_CLASSIFY_PROMPT,
            user_content=user_content,
            max_tokens=16,
            **params,
        )
        answer = result.strip().lower()
        is_figure = answer.startswith("figure")
        logger.debug(f"Figure classification: {answer} -> {'keep' if is_figure else 'discard'}")
        return is_figure
    except Exception as e:
        logger.warning(f"Figure classification failed: {e} — keeping crop")
        return True


def _crop_and_filter_figures(
    display_path: Path,
    figures: list[dict],
    page_no: int,
    config: PipelineConfig,
    output_dir: str,
) -> list[dict]:
    """Crop detected figure bboxes from the display image, filter via VLM.

    Returns list of image dicts:
        [{"data": "<base64>", "format": "png", "caption": "...", "page": N}, ...]
    """
    if not figures:
        return []

    # Decode to a detached copy so the file handle closes NOW instead of being
    # held open across the per-figure VLM classification calls below.
    with Image.open(display_path) as _src:
        img = _src.convert("RGB")
    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    results = []
    for i, fig in enumerate(figures):
        bbox = fig["bbox"]
        l = int(bbox["l"])
        t = int(bbox["t"])
        r = int(bbox["r"])
        b = int(bbox["b"])

        # Pad
        l -= FIGURE_CROP_PAD_X
        t -= FIGURE_CROP_PAD_Y
        r += FIGURE_CROP_PAD_X
        b += FIGURE_CROP_PAD_Y

        # Clamp to image bounds
        l = max(0, l)
        t = max(0, t)
        r = min(img.width, r)
        b = min(img.height, b)

        if r <= l or b <= t:
            continue

        crop = img.crop((l, t, r, b))

        if crop.width < 20 or crop.height < 20:
            continue

        is_figure = _classify_figure_crop(crop, config)
        if not is_figure:
            logger.info(f"Page {page_no}: discarded crop {i} as artifact")
            continue

        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        b64_data = base64.b64encode(buf.getvalue()).decode("utf-8")

        caption = fig.get("caption", "")

        results.append({
            "data": b64_data,
            "format": "png",
            "caption": caption,
            "page": page_no,
            "bbox": {"l": l, "t": t, "r": r, "b": b},
        })

        crop.save(os.path.join(figures_dir, f"figure_page{page_no}_{i}.png"))

    logger.info(f"Page {page_no}: {len(results)} figures kept from {len(figures)} detected")
    return results


def _process_one_page(
    page_no: int,
    display_path: Path,
    hires_path: Path,
    page_dims: tuple[float, float],
    total_pages: int,
    config: PipelineConfig,
    figure_converter,
    output_dir: str,
    metrics: PageMetrics | None = None,
    orientation_log: dict | None = None,
    notes: dict | None = None,
) -> tuple[int, str, list[dict]]:
    """Process a single page: parallel VLM transcription + figure detection.
    ``notes`` gets the pages whose text is perhaps not complete.

    Returns (page_no, markdown, images_list).
    """
    MAX_ERROR_RETRIES = 2
    RETRY_BACKOFF = 2.0  # seconds
    OUTLIER_CONFIRM_RATIO = 0.7  # retry >= 70% of original = confirmed valid

    more = {} if notes is None else {"notes": notes}
    figures = []
    markdown = ""
    elapsed = 0.0
    error_type = None
    timeout = int(metrics.timeout) if metrics else None

    # Auto-rotation: the VLM gets the page turned upright when the detector is
    # confident. Figure detection and cropping stay on the original display
    # page, so no box needs mapping in this path.
    vlm_path, orient = rotation.orient_file(
        hires_path, os.path.join(output_dir, "pages"), page_no)
    if orientation_log is not None:
        orientation_log[page_no] = orient

    with ThreadPoolExecutor(max_workers=2) as mini_pool:
        vlm_future = mini_pool.submit(
            _vlm_transcribe_one_page, page_no, vlm_path,
            total_pages, config, timeout=timeout, **more,
        )

        if figure_converter is not None:
            fig_future = mini_pool.submit(detect_figures, display_path, figure_converter)
        else:
            fig_future = None

        try:
            markdown, elapsed = vlm_future.result()
        except VLMTranscriptionError as e:
            markdown, elapsed = "", e.elapsed
            error_type = type(e).__name__

        if fig_future is not None:
            try:
                figures = fig_future.result()
            except Exception as e:
                logger.warning(f"Page {page_no}: figure detection failed: {e}")
                figures = []

    # ── Error retry (timeout / bad response / etc) ────────────────────────
    needed_retry = False
    if error_type is not None:
        for attempt in range(1, MAX_ERROR_RETRIES + 1):
            time.sleep(RETRY_BACKOFF * attempt)
            retry_margin = 2.0 * attempt  # attempt 1 → 2x, attempt 2 → 4x
            retry_timeout = int(timeout * retry_margin) if timeout else None
            if retry_timeout and attempt == MAX_ERROR_RETRIES:      # the learned limit must not lock out a dense page
                retry_timeout = max(retry_timeout, int(PageMetrics.INITIAL_TIMEOUT))
            logger.info(
                f"Page {page_no}: error retry {attempt}/{MAX_ERROR_RETRIES} "
                f"(reason: {error_type})"
            )
            try:
                markdown, elapsed = _vlm_transcribe_one_page(
                    page_no, vlm_path, total_pages, config,
                    timeout=retry_timeout, **more,
                )
                error_type = None
                needed_retry = True
                break
            except VLMTranscriptionError as e:
                markdown, elapsed = "", e.elapsed
                error_type = type(e).__name__
                logger.warning(f"Page {page_no}: retry {attempt} failed: {e}")
        if error_type is not None:
            logger.error(
                f"Page {page_no}: all {MAX_ERROR_RETRIES} retries exhausted"
            )

    # ── Repetition loop / outlier detection and retry ─────────────────────
    is_loop = _has_repetition_loop(markdown)
    is_outlier = metrics.is_outlier(len(markdown)) if metrics else False
    is_slow = metrics.is_time_outlier(elapsed) if metrics and not needed_retry else False

    if markdown and (is_loop or is_outlier or is_slow):
        reason = (
            "repetition loop" if is_loop
            else f"size outlier ({len(markdown)} > {metrics.char_threshold})" if is_outlier
            else f"time outlier ({elapsed:.1f}s > {metrics.max_time_s * metrics.MARGIN:.1f}s)"
        )
        logger.warning(
            f"Page {page_no}: {reason} detected "
            f"({len(markdown)} chars, {elapsed:.1f}s). Retrying..."
        )
        first, note = markdown, (notes or {}).get(page_no)
        try:
            retry_text, retry_elapsed = _vlm_transcribe_one_page(
                page_no, vlm_path, total_pages, config,
                timeout=timeout, max_tokens=24576, **more,
            )
        except VLMTranscriptionError as e:
            logger.warning(f"Page {page_no}: outlier retry failed: {e}")
            retry_text, retry_elapsed = "", e.elapsed
        if is_loop and (not retry_text or _has_repetition_loop(retry_text)):
            # Two bad answers prove nothing about the page. The shorter one stays, and the page is named.
            logger.warning(f"Page {page_no}: the text repeats itself in both answers")
            markdown = min(filter(None, (markdown, retry_text)), key=len)
            if notes is not None:
                notes[page_no] = "repeated_text"
        elif is_loop:
            markdown, elapsed = retry_text, retry_elapsed
        elif retry_text and len(retry_text) < len(markdown) and not _has_repetition_loop(retry_text):
            if len(retry_text) >= len(markdown) * OUTLIER_CONFIRM_RATIO:
                # Retry is similar length — page is genuinely dense, not a glitch
                logger.info(
                    f"Page {page_no}: retry similar size "
                    f"({len(retry_text)} vs {len(markdown)} chars), "
                    f"confirmed valid — keeping original"
                )
                if metrics:
                    metrics.record_page(elapsed, len(markdown))
            else:
                # Retry is significantly shorter — original was a glitch
                logger.info(
                    f"Page {page_no}: retry shorter "
                    f"({len(retry_text)} vs {len(markdown)} chars), using retry"
                )
                markdown, elapsed = retry_text, retry_elapsed
        else:
            logger.info(
                f"Page {page_no}: keeping original ({len(markdown)} chars)"
            )
        if notes is not None and not is_loop and markdown is first:     # the note is about the answer that stays
            notes.pop(page_no, None)
            notes.update({page_no: note} if note else {})
        # Don't record outlier stats unless confirmed valid (handled above)
    elif metrics and error_type is None:
        metrics.record_page(elapsed, len(markdown))

    # ── Figure cropping and image tag insertion ────────────────────────────
    page_images = _crop_and_filter_figures(
        display_path, figures, page_no, config, output_dir,
    )

    if page_images:
        img_lines = []
        for idx, img_info in enumerate(page_images):
            caption = img_info.get("caption", "Figure")
            if not caption:
                caption = "Figure"
            img_lines.append(f"![{caption}](img:{idx})")
        markdown = markdown.rstrip() + "\n\n" + "\n".join(img_lines)

    pages_dir = os.path.join(output_dir, "pages")
    os.makedirs(pages_dir, exist_ok=True)
    dirty_path = os.path.join(pages_dir, f"page_{page_no:04d}_dirty.md")
    with open(dirty_path, "w", encoding="utf-8") as f:
        f.write(markdown)

    failed = error_type is not None
    return page_no, markdown, page_images, failed


# ── VLM Pipeline ────────────────────────────────────────────────────────────


def _build_stage3_client(config: PipelineConfig):
    """Build (stage3_vlm, s3_kwargs, s3_fallback_kwargs) for Stage 3 calls.

    Mirrors the setup used by the main pipeline path.
    """
    main_vlm_fallback: Optional[VLMClient] = None
    if not config.accurate and config.shrew_vllm_url:
        logger.info("Structured extraction: fast mode via Shrew vLLM")
        stage3_vlm = VLMClient(
            base_url=config.shrew_vllm_url, model="Qwen3.5-2B",
        )
        s3_lora = config.shrew_lora_map
        s3_lora_fmt = config.shrew_lora_format
        main_vlm_fallback = VLMClient(
            base_url=config.vlm_url, model=config.vlm_model,
            api_key=config.api_key,
        )
    else:
        logger.info("Structured extraction: main VLM")
        stage3_vlm = VLMClient(
            base_url=config.vlm_url, model=config.vlm_model,
            api_key=config.api_key,
        )
        s3_lora = None
        s3_lora_fmt = "none"
    s3_kwargs = dict(lora_adapters=s3_lora, lora_format=s3_lora_fmt)
    s3_fallback_kwargs = dict(
        fallback_vlm_client=main_vlm_fallback,
        fallback_lora_adapters=None,
        fallback_lora_format="none",
    )
    return stage3_vlm, s3_kwargs, s3_fallback_kwargs


def _run_text_pipeline(
    input_path: str,
    output_dir: str,
    config: PipelineConfig,
    input_class: str,
    start_time: float,
    basename: str,
    progress=None,
) -> PipelineResult:
    """Pipeline for text-family inputs (txt/md/rtf/html/csv/eml/msg/xlsx/xls/ods).

    Bypasses rasterization and VLM transcription. Reads the source directly
    into clean_markdown and runs Stage 3 (skipping semantic_chunk for tabular
    classes — csv and spreadsheet — via config.skip_chunking).
    """
    if progress:
        progress.emit(10, f"Reading {input_class} input...")

    extract_start = time.time()
    cuts: list[dict] = []
    clean_markdown = extract_text(input_path, input_class, output_dir, cuts=cuts)
    extract_time = time.time() - extract_start
    logger.info(
        f"Text extraction complete: {input_class}, "
        f"{len(clean_markdown)} chars ({extract_time:.2f}s)"
    )

    md_out_path = os.path.join(output_dir, "clean.md")
    with open(md_out_path, "w", encoding="utf-8") as f:
        f.write(clean_markdown)

    structured_json: dict = {}
    stage3_time = 0.0
    n_pages = 1

    if not config.skip_stage3:
        if progress:
            progress.emit(30, "Running structured extraction...")

        stage3_start = time.time()
        stage3_vlm, s3_kwargs, s3_fallback_kwargs = _build_stage3_client(config)

        metadata = extract_metadata(
            clean_markdown, basename, input_path, stage3_vlm, n_pages,
            **s3_kwargs, **s3_fallback_kwargs,
        )
        if progress:
            progress.emit(60, "Generating summary...")
        summary = generate_summary(
            clean_markdown, stage3_vlm,
            **s3_kwargs, **s3_fallback_kwargs,
        )

        if config.skip_chunking:
            logger.info("semantic_chunk: SKIPPED (skip_chunking)")
            chunks: list = []
        else:
            if progress:
                progress.emit(85, "Chunking document...")
            chunks = semantic_chunk(
                clean_markdown, stage3_vlm,
                section_max_tokens=config.section_max_tokens,
                **s3_kwargs, **s3_fallback_kwargs,
            )

        metadata["num_chunks"] = len(chunks)
        stage3_time = time.time() - stage3_start
        logger.info(
            f"Structured extraction complete: {len(chunks)} chunks, "
            f"{stage3_time:.1f}s"
        )

        structured_json.update({
            "metadata": metadata,
            "summary": summary,
            "semantic_chunks": chunks,
        })

        json_out_path = os.path.join(output_dir, "structured.json")
        with open(json_out_path, "w", encoding="utf-8") as f:
            json.dump(structured_json, f, indent=2)
    else:
        logger.info("Structured extraction: SKIPPED (--skip-stage3)")

    total_time = time.time() - start_time
    processing_log = {
        "input_file": input_path,
        "output_dir": output_dir,
        "total_pages": n_pages,
        "total_figures": 0,
        "failed_page_numbers": [],
        "content_cut": cuts,
        "page_notes": [],
        "raster_time_seconds": 0.0,
        "figure_init_seconds": 0.0,
        "process_time_seconds": extract_time,
        "stage3_time_seconds": stage3_time,
        "total_time_seconds": total_time,
        "config": {
            "vlm_url": config.vlm_url,
            "vlm_model": config.vlm_model,
            "high_dpi": config.high_dpi,
            "vlm_concurrency": config.vlm_concurrency,
        },
    }
    log_path = os.path.join(output_dir, "processing_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(processing_log, f, indent=2)

    logger.info(f"{'=' * 60}")
    logger.info(f"PIPELINE COMPLETE: {basename} ({input_class})")
    logger.info(f"  Time: {total_time:.1f}s")
    logger.info(f"{'=' * 60}")

    return PipelineResult(
        clean_markdown=clean_markdown,
        structured_json=structured_json,
        processing_log=processing_log,
    )


def run_pipeline(
    input_path: str,
    output_dir: str,
    config: PipelineConfig,
    figure_converter=None,
    progress=None,
    vlm_pool=None,
) -> PipelineResult:
    """Run VLM pipeline: prepare pages → (VLM transcription ∥ figure detection) → assemble.

    Supports PDF, image, and office document inputs.

    Args:
        input_path: Path to input file (PDF, image, or office document).
        output_dir: Directory for all outputs.
        config: Pipeline configuration.
        figure_converter: Optional shared heron-101 converter for figure detection.
        progress: Optional ProgressReporter for SSE streaming.
        vlm_pool: Optional shared ThreadPoolExecutor for VLM concurrency.

    Returns:
        PipelineResult with clean markdown, images, and structured JSON.
    """
    start_time = time.time()
    os.makedirs(output_dir, exist_ok=True)

    basename = os.path.basename(input_path)
    logger.info(f"{'=' * 60}")
    logger.info(f"SHREW PIPELINE: {basename}")
    logger.info(f"{'=' * 60}")

    # ── Text-family early branch: bypass rasterize + transcribe ─────────────
    input_class = classify_file(input_path)
    if input_class in {"text", "csv", "spreadsheet"}:
        return _run_text_pipeline(
            input_path, output_dir, config,
            input_class=input_class,
            start_time=start_time,
            basename=basename,
            progress=progress,
        )

    # ── Step 1: Prepare page images ─────────────────────────────────────────
    if progress:
        progress.emit(0, "Preparing pages...")

    raster_start = time.time()
    with _rasterize_lock:
        page_images, total_pages, page_dims = prepare_pages(
            input_path, output_dir,
            low_dpi=config.low_dpi, high_dpi=config.high_dpi,
            page_range=config.page_range,
        )

    if config.page_range:
        start_p, end_p = config.page_range
    else:
        start_p, end_p = 1, total_pages
    check_page_range(config.page_range, total_pages)
    lacking = [note["note"] for note in getattr(page_images, "notes", []) if note["dpi"] is None]
    if lacking:                         # this pipeline gives no document with a page less
        raise Refusal(" ".join(["The document was not converted.", *lacking[:3]]), "not_readable")
    page_numbers = [n for n in range(start_p, min(end_p, total_pages) + 1) if n in page_images]
    logger.info(f"Processing pages {page_numbers[0]}-{page_numbers[-1]} "
                f"({len(page_numbers)} pages)")

    raster_time = time.time() - raster_start
    logger.info(f"Page preparation complete: {len(page_images)} pages ({raster_time:.1f}s)")

    # ── Step 2: Initialize figure detector (CPU, layout-only) ───────────────
    if figure_converter is not None:
        figure_init_time = 0.0
    else:
        figure_start = time.time()
        figure_converter = create_figure_converter()
        figure_init_time = time.time() - figure_start
    if figure_converter:
        logger.info(f"Figure detector ready ({figure_init_time:.1f}s)")
    else:
        logger.info("Figure detection disabled")

    if progress:
        progress.emit(5, "Rasterization complete")
        if progress.is_cancelled():
            raise CancelledException()

    # ── Step 3: Process pages concurrently (with optional streaming Stage 3) ──
    _local_pool = None
    try:
        if vlm_pool is None:
            _local_pool = ThreadPoolExecutor(max_workers=config.vlm_concurrency)
            vlm_pool = _local_pool
        process_start = time.time()
        orientation_log: dict[int, dict] = {}
        page_notes: dict[int, str] = {}          # pages whose text is perhaps not complete

        page_results: dict[int, tuple[str, list[dict], bool]] = {}
        n_pages = len(page_numbers)
        skip_stage3 = config.skip_stage3
        metrics = PageMetrics(vlm_concurrency=config.vlm_concurrency)

        # ── Streaming Stage 3 setup ────────────────────────────────────────
        streaming_active = (
            _STREAM_STAGE3 and not skip_stage3 and not config.skip_chunking
        )
        page_completed = threading.Condition()
        cancel_event = threading.Event()
        section_queue: queue.Queue = queue.Queue()
        chunk_lock = threading.Lock()
        all_chunks: list[dict] = []
        sections_chunked = [0]
        sections_emitted_total = [0]
        first_section_event = threading.Event()
        first_section_text_holder = [""]
        metadata_result_holder: list = [None]
        summary_result_holder: list = [None]
        metadata_done_event = threading.Event()
        summary_done_event = threading.Event()
        streamer_threads: list[threading.Thread] = []
        stage3_vlm = None
        s3_lora = None
        s3_lora_fmt = "none"
        s3_kwargs: dict = {}
        chunk_pipeline_cfg = None

        main_vlm_fallback: Optional[VLMClient] = None
        if not skip_stage3:
            # Build the Stage 3 client once — used by streaming workers and
            # by the non-streaming fallback path below.
            if not config.accurate and config.shrew_vllm_url:
                logger.info("Structured extraction: fast mode via Shrew vLLM")
                stage3_vlm = VLMClient(
                    base_url=config.shrew_vllm_url, model="Qwen3.5-2B",
                )
                s3_lora = config.shrew_lora_map
                s3_lora_fmt = config.shrew_lora_format
                # Fallback to the main VLM when shrew can't produce valid output
                main_vlm_fallback = VLMClient(
                    base_url=config.vlm_url, model=config.vlm_model,
                    api_key=config.api_key,
                )
            else:
                logger.info("Structured extraction: main VLM")
                stage3_vlm = VLMClient(
                    base_url=config.vlm_url, model=config.vlm_model,
                    api_key=config.api_key,
                )
                # Already using main VLM — no fallback needed
            s3_kwargs = dict(lora_adapters=s3_lora, lora_format=s3_lora_fmt)
            s3_fallback_kwargs = dict(
                fallback_vlm_client=main_vlm_fallback,
                fallback_lora_adapters=None,
                fallback_lora_format="none",
            )

        if streaming_active:
            chunk_pipeline_cfg = load_chunk_pipeline()

            def _emit_section(section_dict: dict) -> None:
                idx = sections_emitted_total[0]
                section_dict["section_index"] = idx
                section_queue.put((idx, section_dict))
                sections_emitted_total[0] = idx + 1
                if idx == 0:
                    first_section_text_holder[0] = section_dict["content"]
                    first_section_event.set()

            def page_streamer() -> None:
                sectioner = _StreamingSectioner(
                    max_tokens=config.section_max_tokens,
                    overlap_tokens=1000,
                )
                global_img_offset_local = 0
                try:
                    for pno in page_numbers:
                        if pno not in page_images:
                            continue
                        if cancel_event.is_set():
                            return
                        with page_completed:
                            while pno not in page_results and not cancel_event.is_set():
                                page_completed.wait(timeout=1.0)
                            entry = page_results.get(pno)
                        if cancel_event.is_set() or entry is None:
                            return
                        md, page_imgs, failed = entry
                        if failed:
                            cancel_event.set()
                            return
                        if page_imgs:
                            md = number_images(md, len(page_imgs), global_img_offset_local)
                            global_img_offset_local += len(page_imgs)
                        page_text = f"<page {pno}>\n{md}\n</page {pno}>\n\n"
                        for section in sectioner.add_text(page_text):
                            _emit_section(section)
                    if not cancel_event.is_set():
                        for section in sectioner.flush():
                            _emit_section(section)
                finally:
                    # Always unblock metadata/summary workers, then sentinel-close
                    if not first_section_event.is_set():
                        first_section_event.set()
                    section_queue.put(None)

            def chunk_worker() -> None:
                next_chunk_id = 1
                last_chunk_content: Optional[str] = None
                while True:
                    item = section_queue.get()
                    if item is None:
                        break
                    if cancel_event.is_set():
                        continue
                    idx, section = item
                    try:
                        chunks, next_chunk_id, last_chunk_content = chunk_one_section(
                            section,
                            is_first=(idx == 0),
                            last_chunk_content=last_chunk_content,
                            next_chunk_id=next_chunk_id,
                            vlm_client=stage3_vlm,
                            lora_adapters=s3_lora,
                            lora_format=s3_lora_fmt,
                            pipeline=chunk_pipeline_cfg,
                            section_label=f"section {idx + 1} (streaming)",
                            fallback_vlm_client=main_vlm_fallback,
                        )
                        with chunk_lock:
                            all_chunks.extend(chunks)
                            sections_chunked[0] += 1
                    except Exception as e:
                        logger.error(f"Streaming chunk worker failed on section {idx}: {e}")

            def metadata_worker() -> None:
                try:
                    first_section_event.wait()
                    if cancel_event.is_set() or not first_section_text_holder[0]:
                        return
                    try:
                        metadata_result_holder[0] = extract_metadata(
                            first_section_text_holder[0], basename, input_path,
                            stage3_vlm, n_pages, **s3_kwargs, **s3_fallback_kwargs,
                        )
                    except Exception as e:
                        logger.error(f"Streaming metadata worker failed: {e}")
                finally:
                    metadata_done_event.set()

            def summary_worker() -> None:
                try:
                    first_section_event.wait()
                    if cancel_event.is_set() or not first_section_text_holder[0]:
                        return
                    try:
                        summary_result_holder[0] = generate_summary(
                            first_section_text_holder[0], stage3_vlm,
                            **s3_kwargs, **s3_fallback_kwargs,
                        )
                    except Exception as e:
                        logger.error(f"Streaming summary worker failed: {e}")
                finally:
                    summary_done_event.set()

            for tgt in (page_streamer, chunk_worker, metadata_worker, summary_worker):
                t = threading.Thread(target=tgt, name=f"shrew_{tgt.__name__}", daemon=True)
                t.start()
                streamer_threads.append(t)

            logger.info("Streaming Stage 3: workers spawned")

        if progress:
            progress.emit(5, f"Transcribing pages (0/{n_pages})...")

        futures = {}
        for pno in page_numbers:
            if pno not in page_images:
                logger.warning(f"No image for page {pno}, skipping")
                continue
            display_path, hires_path = page_images[pno]
            dims = page_dims.get(pno, (612.0, 792.0))
            fut = vlm_pool.submit(
                _process_one_page, pno, display_path, hires_path, dims,
                total_pages, config, figure_converter, output_dir, metrics,
                orientation_log, page_notes,
            )
            futures[fut] = pno

        # Populate page_results immediately on completion so the streamer
        # can advance — independent of the as_completed loop below, which
        # exists primarily to drive progress and detect failures.
        def _on_page_done(fut):
            pno = futures[fut]
            try:
                _, md, imgs, failed = fut.result()
            except Exception as e:
                logger.error(f"Page {pno} done_callback caught: {e}")
                md, imgs, failed = "", [], True
            with page_completed:
                page_results[pno] = (md, imgs, failed)
                page_completed.notify_all()

        for fut in futures:
            fut.add_done_callback(_on_page_done)

        pages_done = 0
        failed_pages = []
        for fut in as_completed(futures):
            pno = futures[fut]
            # Wait for the done_callback to populate page_results — there's a small
            # race window between "future done" and "callback fired."
            with page_completed:
                while pno not in page_results:
                    page_completed.wait(timeout=1.0)
                entry = page_results[pno]
            if entry[2]:
                failed_pages.append(pno)
            pages_done += 1
            if progress:
                if streaming_active:
                    page_pct = pages_done / n_pages
                    est_sections = max(
                        sections_emitted_total[0],
                        sections_chunked[0],
                        1,
                    )
                    chunk_pct = sections_chunked[0] / est_sections if est_sections else 0
                    combined = page_pct * 0.7 + chunk_pct * 0.3
                    # Cap at 80 to leave 80-90 for the per-task drain phase
                    # (metadata/summary/chunking section X/N).
                    pct = 5 + int(75 * min(combined, 1.0))
                else:
                    upper = 85 if skip_stage3 else 60
                    pct = 5 + int((upper - 5) * pages_done / n_pages)
                progress.emit(pct, f"Transcribing pages ({pages_done}/{n_pages})...")
                if progress.is_cancelled():
                    cancel_event.set()
                    # Cancel everything still queued: when the caller passed
                    # the SHARED server-wide pool, orphaned page tasks would
                    # otherwise keep grinding VLM calls for hours and starve
                    # every other request (audit issue #12).
                    for pending in futures:
                        pending.cancel()
                    raise CancelledException()

        metrics.finish_document()
        process_time = time.time() - process_start
        logger.info(f"Page processing complete: {process_time:.1f}s")

        if failed_pages:
            cancel_event.set()
            section_queue.put(None)  # ensure chunk worker exits
            for t in streamer_threads:
                t.join(timeout=10)
            failed_pages.sort()
            raise Refusal(
                f"{len(failed_pages)} of {len(page_numbers)} pages have no text after all attempts "
                f"(pages: {failed_pages}). Convert the document again."
            )

        # Drain streaming workers with per-task progress.
        # Workers ran in parallel with transcription; whatever's still alive
        # now is the trailing tail — surface it as discrete progress messages
        # instead of one opaque "Finishing structured extraction".
        if streaming_active:
            last_emitted: Optional[tuple] = None

            def _drain_emit(pct: int, msg: str) -> None:
                nonlocal last_emitted
                key = (pct, msg)
                if key != last_emitted and progress:
                    progress.emit(pct, msg)
                    last_emitted = key

            while any(t.is_alive() for t in streamer_threads):
                if progress and progress.is_cancelled():
                    cancel_event.set()
                    raise CancelledException()
                if not metadata_done_event.is_set():
                    _drain_emit(80, "Extracting metadata...")
                elif not summary_done_event.is_set():
                    _drain_emit(83, "Generating summary...")
                else:
                    n = sections_emitted_total[0]
                    x = min(sections_chunked[0] + 1, n) if n else 0
                    if n > 0:
                        pct = 83 + int(7 * sections_chunked[0] / n)
                        _drain_emit(pct, f"Chunking section {x}/{n}...")
                    else:
                        _drain_emit(89, "Finalizing chunks...")
                time.sleep(0.25)

            for t in streamer_threads:
                t.join(timeout=5)
            logger.info(
                f"Streaming Stage 3 drained: {len(all_chunks)} chunks across "
                f"{sections_emitted_total[0]} sections"
            )

        # ── Step 4: Assemble final document with global image numbering ─────
        all_images: list[dict] = []
        global_img_offset = 0
        parts = []
        # A TIFF with more pages than IMAGE_MAX_FRAMES. A page range is for PDF files only.
        cut = classify_file(input_path) == "image" and len(page_images) < total_pages
        content_cut = [{"sheet": None, "what": "pages", "kept": len(page_images), "total": total_pages}] if cut else []
        if cut:
            parts += [f"Only the first {len(page_images)} of {total_pages} pages of this file are in this answer.", ""]

        for pno in page_numbers:
            entry = page_results.get(pno, ("", [], False))
            md, page_imgs = entry[0], entry[1]

            if page_imgs:
                md = number_images(md, len(page_imgs), global_img_offset)
                for local_idx, img_info in enumerate(page_imgs):
                    global_idx = global_img_offset + local_idx
                    all_images.append({
                        "index": global_idx,
                        "data": img_info["data"],
                        "format": img_info["format"],
                        "caption": img_info.get("caption", ""),
                        "page": pno,
                    })
                global_img_offset += len(page_imgs)

            parts.append(f"<page {pno}>")
            parts.append(md)
            parts.append(f"</page {pno}>")
            parts.append("")

        clean_markdown = "\n".join(parts)

        from .postprocess import postprocess_markdown
        clean_markdown = postprocess_markdown(clean_markdown)

        # VLM-based heading hierarchy fix
        heading_changes: dict = {}
        if not skip_stage3:
            from .structured import fix_heading_hierarchy
            if not config.accurate and config.shrew_vllm_url:
                heading_vlm = VLMClient(
                    base_url=config.shrew_vllm_url, model="Qwen3.5-2B",
                )
                heading_fallback = VLMClient(
                    base_url=config.vlm_url, model=config.vlm_model,
                    api_key=config.api_key,
                )
            else:
                heading_vlm = VLMClient(
                    base_url=config.vlm_url, model=config.vlm_model,
                    api_key=config.api_key,
                )
                heading_fallback = None
            if streaming_active:
                clean_markdown, heading_changes = fix_heading_hierarchy(
                    clean_markdown,
                    vlm_client=heading_vlm,
                    fallback_vlm_client=heading_fallback,
                    lora_adapters=config.shrew_lora_map,
                    lora_format=config.shrew_lora_format,
                    return_changes=True,
                )
            else:
                clean_markdown = fix_heading_hierarchy(
                    clean_markdown,
                    vlm_client=heading_vlm,
                    fallback_vlm_client=heading_fallback,
                    lora_adapters=config.shrew_lora_map,
                    lora_format=config.shrew_lora_format,
                )

        clean_path = os.path.join(output_dir, "clean.md")
        with open(clean_path, "w", encoding="utf-8") as f:
            f.write(clean_markdown)

        dirty_parts = []
        for pno in page_numbers:
            entry = page_results.get(pno, ("", [], False))
            md = entry[0]
            dirty_parts.append(f"<page {pno}>\n{md}\n</page {pno}>")
        with open(os.path.join(output_dir, "dirty.md"), "w", encoding="utf-8") as f:
            f.write("\n\n".join(dirty_parts))

        pages_dir = os.path.join(output_dir, "pages")
        os.makedirs(pages_dir, exist_ok=True)
        for pno in page_numbers:
            entry = page_results.get(pno, ("", [], False))
            md = entry[0]
            clean_page_path = os.path.join(pages_dir, f"page_{pno:04d}_clean.md")
            with open(clean_page_path, "w", encoding="utf-8") as f:
                f.write(md)

        total_figures = len(all_images)
        logger.info(f"Assembled: {len(page_numbers)} pages, {total_figures} figures")

        if progress:
            pct = 90 if skip_stage3 else 70
            progress.emit(pct, f"Document assembled ({total_figures} figures)")
            if progress.is_cancelled():
                raise CancelledException()

        # ── Step 5: Structured extraction (finalize or run) ─────────────────
        structured_json: dict = {}
        stage3_time = 0.0

        if all_images:
            structured_json["images"] = all_images

        if not skip_stage3:
            stage3_start = time.time()

            if streaming_active:
                from .structured import _dedup_consecutive_chunks
                if config.skip_chunking:
                    logger.info("semantic_chunk: SKIPPED (skip_chunking, streaming)")
                    chunks: list = []
                else:
                    if heading_changes and all_chunks:
                        edits = patch_chunk_headings(all_chunks, heading_changes)
                        if edits:
                            logger.info(
                                f"Patched {edits} heading levels in chunk content "
                                f"after final fix_heading_hierarchy"
                            )
                    chunks = _dedup_consecutive_chunks(list(all_chunks))
                metadata = metadata_result_holder[0] or {
                    "title": None, "authors": [], "organization": None,
                    "year": None, "type": None, "keywords": [],
                }
                summary = summary_result_holder[0] or ""
                # Streaming metadata is computed from first section only —
                # backfill the document-level fields the existing extract_metadata
                # adds (id, source_pages) in case the worker fell back to defaults.
                if not metadata.get("id"):
                    import hashlib as _hashlib
                    sha = _hashlib.sha256()
                    with open(input_path, "rb") as f:
                        for chunk in iter(lambda: f.read(65536), b""):
                            sha.update(chunk)
                    metadata["id"] = sha.hexdigest()[:16]
                if not metadata.get("source_pages"):
                    metadata["source_pages"] = n_pages
                logger.info(
                    f"Streaming Stage 3: {len(chunks)} chunks, "
                    f"metadata={'ok' if metadata_result_holder[0] else 'fallback'}, "
                    f"summary={'ok' if summary_result_holder[0] else 'fallback'}"
                )
            elif config.shrew_async_stage3:
                if progress:
                    progress.emit(70, "Running structured extraction (async)...")
                    if progress.is_cancelled():
                        raise CancelledException()

                if config.skip_chunking:
                    logger.info("Structured extraction: running metadata + summary in parallel (chunking skipped)")
                    with ThreadPoolExecutor(max_workers=2) as s3_exec:
                        meta_f = s3_exec.submit(extract_metadata, clean_markdown, basename, input_path, stage3_vlm, n_pages, **s3_kwargs, **s3_fallback_kwargs)
                        summ_f = s3_exec.submit(generate_summary, clean_markdown, stage3_vlm, **s3_kwargs, **s3_fallback_kwargs)
                        metadata = meta_f.result()
                        summary = summ_f.result()
                        chunks = []
                else:
                    logger.info("Structured extraction: running metadata + summary + chunking in parallel")
                    with ThreadPoolExecutor(max_workers=3) as s3_exec:
                        meta_f = s3_exec.submit(extract_metadata, clean_markdown, basename, input_path, stage3_vlm, n_pages, **s3_kwargs, **s3_fallback_kwargs)
                        summ_f = s3_exec.submit(generate_summary, clean_markdown, stage3_vlm, **s3_kwargs, **s3_fallback_kwargs)
                        chunk_f = s3_exec.submit(semantic_chunk, clean_markdown, stage3_vlm, section_max_tokens=config.section_max_tokens, **s3_kwargs, **s3_fallback_kwargs)
                        metadata = meta_f.result()
                        summary = summ_f.result()
                        chunks = chunk_f.result()
            else:
                if progress:
                    progress.emit(70, "Extracting metadata...")
                    if progress.is_cancelled():
                        raise CancelledException()

                metadata = extract_metadata(clean_markdown, basename, input_path, stage3_vlm, n_pages, **s3_kwargs, **s3_fallback_kwargs)

                if progress:
                    progress.emit(80, "Generating summary...")
                    if progress.is_cancelled():
                        raise CancelledException()

                summary = generate_summary(clean_markdown, stage3_vlm, **s3_kwargs, **s3_fallback_kwargs)

                if config.skip_chunking:
                    logger.info("semantic_chunk: SKIPPED (skip_chunking)")
                    chunks = []
                else:
                    if progress:
                        progress.emit(90, "Chunking document...")
                        if progress.is_cancelled():
                            raise CancelledException()

                    chunks = semantic_chunk(clean_markdown, stage3_vlm, section_max_tokens=config.section_max_tokens, **s3_kwargs, **s3_fallback_kwargs)

            metadata["num_chunks"] = len(chunks)
            stage3_time = time.time() - stage3_start
            logger.info(f"Structured extraction complete: {len(chunks)} chunks, {stage3_time:.1f}s")

            structured_json.update({
                "metadata": metadata,
                "summary": summary,
                "semantic_chunks": chunks,
            })

            json_out_path = os.path.join(output_dir, "structured.json")
            with open(json_out_path, "w", encoding="utf-8") as f:
                json.dump(structured_json, f, indent=2)
        else:
            logger.info("Structured extraction: SKIPPED (--skip-stage3)")

        # ── Processing log ──────────────────────────────────────────────────
        total_time = time.time() - start_time

        processing_log = {
            "input_file": input_path,
            "output_dir": output_dir,
            "total_pages": len(page_numbers),
            "total_figures": total_figures,
            "raster_time_seconds": raster_time,
            "figure_init_seconds": figure_init_time,
            "process_time_seconds": process_time,
            "stage3_time_seconds": stage3_time,
            "total_time_seconds": total_time,
            "config": {
                "vlm_url": config.vlm_url,
                "vlm_model": config.vlm_model,
                "high_dpi": config.high_dpi,
                "vlm_concurrency": config.vlm_concurrency,
            },
            "orientation": {str(k): v for k, v in sorted(orientation_log.items())},
            "unsure_pages": [{"page": k, "reason": v} for k, v in sorted(page_notes.items())],
            "content_cut": content_cut,
        }

        log_path = os.path.join(output_dir, "processing_log.json")
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(processing_log, f, indent=2)

        fig_note = f", {total_figures} figures" if total_figures else ""
        logger.info(f"{'=' * 60}")
        logger.info(f"PIPELINE COMPLETE: {basename}")
        logger.info(f"  Time: {total_time:.1f}s (raster: {raster_time:.1f}s, "
                    f"process: {process_time:.1f}s)")
        logger.info(f"  Pages: {len(page_numbers)}{fig_note}")
        logger.info(f"  Output: {output_dir}")
        logger.info(f"{'=' * 60}")

        return PipelineResult(
            clean_markdown=clean_markdown,
            structured_json=structured_json,
            processing_log=processing_log,
        )
    finally:
        if _local_pool is not None:
            _local_pool.shutdown(wait=False)
