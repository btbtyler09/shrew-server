"""Shrew HTTP server — FastAPI wrapper around the pipeline.

Endpoints:
    POST /v1/convert         — convert a document to markdown + structured JSON
    POST /v1/convert/stream  — same, with SSE progress streaming
    GET  /health             — readiness probe
"""

import asyncio
import ctypes
import json
import logging
import os
import queue
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor as _ThreadPoolExecutor

import requests
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from sse_starlette.sse import EventSourceResponse
from starlette.background import BackgroundTask

from . import __version__
from . import concurrency as _leases
from . import page_store, sent_name
from . import scratch as _scratch

# Route EVERY temp file (our uploads/output dirs, Starlette's multipart spool,
# third-party tempfile users, child processes via TMPDIR) into the RAM-only
# scratch dir before any request can create one (`shrew serve` also calls
# configure() before importing the pipeline). lifespan() then refuses to start
# if that dir is not tmpfs/ramfs (see app/scratch.py, README "Data handling").
_scratch.configure()
from . import telemetry as _tel
from .cli import parse_page_range
from .models import PipelineConfig, PipelineResult
from .pipeline import CancelledException, run_pipeline
from . import rasterizer
from .rasterizer import (
    CSV_EXTENSION,
    IMAGE_EXTENSIONS,
    OFFICE_EXTENSIONS,
    SPREADSHEET_EXTENSIONS,
    TEXT_EXTENSIONS,
    classify_file,
    warn_without_fonts,
    unsupported_file_type,
)
from .progress import ProgressReporter
from .refusal import Refusal, body, sentence
from .contract import V05_TOKEN_BUDGET, default_contract, is_v05
from .structured_page import (
    DecodePolicy,
    EMPTY_200_ALERT_THRESHOLD,
    MAX_MODEL_LEN,
    MAX_TOKENS,
    STREAM_GUARD_CONSECUTIVE,
    STREAM_GUARD_ENABLED,
    STREAM_GUARD_RATIO,
    STREAM_GUARD_WINDOW_CHARS,
    v05_guard_params,
    v05_runaway_cut_status,
    check_output_budget,
    empty_200_streak,
    warn_if_budget_unreachable,
)
from .doc_summary import validate_max_chars as validate_summary_max_chars
from .doc_summary import validate_mode as validate_summary_mode
from .structured_pipeline import (
    IMAGE_TRANSFORM,
    ModelBackendDownError,
    ModelEmptyAnswersError,
    run_structured_pipeline,
)
from .ui import UI_HTML
from .vlm_client import VLMClient

logger = logging.getLogger("shrew.server")

NOT_READY = "The server is not ready. Try again in some minutes."
MODEL_SERVER_DOWN = "There is no answer from the model server at the moment. Try again in some minutes."
DOC_MODEL_SERVER_DOWN = "There is no answer from the Doc Processing model server at the moment. Try again in some minutes."

# Upload byte cap, env-tunable. Enforced twice: a Content-Length middleware
# rejects before the framework spools the body, and _save_upload counts bytes
# as a backstop for chunked bodies with no declared length.
MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", "100"))
MAX_FILE_SIZE = int(MAX_UPLOAD_MB * 1024 * 1024)


# ── Adapter constants ───────────────────────────────────────────────────────

UNIFIED_ADAPTER_NAMES = ("doc_processing", "shrew")
STAGE3_TASKS = ("extract_metadata", "summarize_document", "semantic_chunk")


def _normalize_unified_adapter(adapter_map: dict) -> Optional[tuple[dict, str]]:
    """Expand a unified adapter (one entry named `doc_processing` or `shrew`)
    into a per-task map. Returns (expanded_map, detected_name) or None."""
    for name in UNIFIED_ADAPTER_NAMES:
        if name in adapter_map:
            expanded = {task: adapter_map[name] for task in STAGE3_TASKS}
            return expanded, name
    return None


# ── Configuration ────────────────────────────────────────────────────────────


@dataclass
class ServerConfig:
    """Server configuration loaded from environment variables."""

    vlm_url: str = "http://localhost:8000"
    vlm_model: str = ""
    api_key: Optional[str] = None
    host: str = "0.0.0.0"
    port: int = 8080
    workers: int = 1
    vlm_concurrency: int = 4
    pipeline_concurrency: int = 3
    shrew_vllm_url: Optional[str] = None

    @classmethod
    def from_env(cls) -> "ServerConfig":
        return cls(
            vlm_url=os.environ.get("VLM_URL", "http://localhost:8000"),
            vlm_model=os.environ.get("VLM_MODEL", ""),
            api_key=os.environ.get("VLM_API_KEY"),
            host=os.environ.get("SHREW_HOST", "0.0.0.0"),
            port=int(os.environ.get("SHREW_PORT", "8080")),
            workers=int(os.environ.get("SHREW_WORKERS", "1")),
            vlm_concurrency=int(os.environ.get("VLM_CONCURRENCY", "4")),
            pipeline_concurrency=int(os.environ.get("PIPELINE_CONCURRENCY", "3")),
            shrew_vllm_url=os.environ.get("SHREW_VLLM_URL"),
        )


# ── Global state ─────────────────────────────────────────────────────────────

_config: Optional[ServerConfig] = None
_figure_converter = None
_shrew_lora_map: Optional[dict] = None
_shrew_lora_format: str = "none"
_vlm_pool = None
# Questions to the model server ("are you there?") have threads of their own, so
# that a silent model server holds none of the common pool.
_ready_pool = _ThreadPoolExecutor(max_workers=4, thread_name_prefix="shrew-ready")
_ready_asked: dict = {}
_model_name_asked = None
_model_name_lock = threading.Lock()
HEALTH_WAIT_S = 1.0     # /health does not wait longer for a silent model server


async def _is_ready(vlm, wait_s: float | None = None) -> bool:
    """VLMClient.is_ready() without holding up the event loop, one question for
    all who ask at the same time. After `wait_s` the last known state counts,
    in the same way as after a question without an answer."""
    loop = asyncio.get_running_loop()
    key = (vlm.base_url, vlm.model)
    asked = _ready_asked.get(key)
    if asked is None or asked[0] is not loop or asked[1].done():
        asked = _ready_asked[key] = (loop, loop.run_in_executor(_ready_pool, vlm.is_ready), vlm)
    try:
        ready = await asyncio.wait_for(asyncio.shield(asked[1]), wait_s)
        # The first client runs the probe; share its definite model fault with waiters.
        if not ready and getattr(asked[2], "not_served", False):
            vlm.not_served = True
        return ready
    except asyncio.TimeoutError:
        known = vlm.readiness_snapshot()
        return bool(known.get("ever_ok")) and not known.get("transport_errors", {}).get("tripped")
# ONE per-worker pipeline gate shared by /v1/convert AND /v1/convert/stream.
# (Until v0.3.7 the two routes had separate semaphores of the same size, so
# the real per-worker cap was 2x PIPELINE_CONCURRENCY.)
_pipeline_gate: Optional[threading.Semaphore] = None
# First come, first served: only the first document in this line may take a place.
_waiting_line = _leases.WaitingLine()
# One place more in each worker, only for a file up to this size: it does not wait for
# minutes behind long documents. The number of model calls at once stays the same. 0: no such place.
SMALL_FILE_MB = float(os.environ.get("SHREW_SMALL_FILE_MB", "1") or 0)
_small_gate = threading.Semaphore(1)
_LOOK_S = 0.1       # how often a waiting document looks if it is its turn
# Context length the VLM is actually serving, read from /v1/models at startup.
# None means the probe failed; the configured constant is used as a fallback.
_served_max_model_len: Optional[int] = None


def _ask_for_model() -> bool:
    """Take the model name, when none is set, and the context length from the model server.
    False: no answer. Then the server asks again: the two can start at the same time."""
    global _served_max_model_len
    try:
        headers = {"Authorization": f"Bearer {_config.api_key}"} if _config.api_key else {}
        resp = requests.get(f"{_config.vlm_url.rstrip('/')}/v1/models", timeout=5, headers=headers)
        resp.raise_for_status()
        models = resp.json().get("data", [])
    except Exception as e:
        logger.warning(f"Failed to query VLM /v1/models: {e}")
        return False
    if models:
        if not _config.vlm_model:
            _config.vlm_model = models[0].get("id")
            logger.info(f"Auto-detected VLM model: {_config.vlm_model}")
        served = next((m.get("max_model_len") for m in models if m.get("id") == _config.vlm_model), None)
        _served_max_model_len = served or models[0].get("max_model_len")
    return True


def _model_name_question():
    """Submit one question, or return the question already running."""
    global _model_name_asked
    with _model_name_lock:
        if _model_name_asked is None or _model_name_asked.done():
            _model_name_asked = _ready_pool.submit(_ask_for_model)
        return _model_name_asked


async def _ask_for_model_shared():
    asked = _model_name_question()
    return await asyncio.shield(asyncio.wrap_future(asked))


async def _model_name() -> None:
    """The model server did not answer at the start of this server: ask it now."""
    if not _config.vlm_model:
        if not await _ask_for_model_shared():
            raise Refusal(MODEL_SERVER_DOWN, "model_backend_unavailable")
    if not _config.vlm_model:
        raise HTTPException(
            status_code=400,
            detail='No model is set. Set VLM_MODEL on the server, or send the "model" field.',
        )


def _is_small(path: str) -> bool:
    try:
        return SMALL_FILE_MB > 0 and os.path.getsize(path) <= SMALL_FILE_MB * 1024 * 1024
    except OSError:
        return False


def _take_place(ticket: _leases.Ticket) -> Optional[threading.Semaphore]:
    """The gate that gave the document a place, or None. Who gets it must release it."""
    if _waiting_line.is_first(ticket) and _pipeline_gate.acquire(blocking=False):
        return _pipeline_gate
    if ticket.small and _waiting_line.is_first_small(ticket) and _small_gate.acquire(blocking=False):
        return _small_gate
    return None


# ── Lifespan ─────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models at startup, clean up on shutdown."""
    global _config, _figure_converter, _vlm_pool, _pipeline_gate

    log_level = os.environ.get("LOG_LEVEL", "INFO").upper()
    shrew_logger = logging.getLogger("shrew")
    shrew_logger.setLevel(getattr(logging, log_level, logging.INFO))
    if not shrew_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(name)s  %(message)s"))
        shrew_logger.addHandler(handler)

    _scratch.enforce()          # refuse to start unless uploads stay in RAM
    warn_without_fonts()
    start = time.time()
    _config = ServerConfig.from_env()
    # Fail fast on a malformed SHREW_TRY1_TEMP / SHREW_TRY2_TEMP / SHREW_SEED_POLICY /
    # SHREW_TRY2_ENFORCE
    # rather than on the first page of the first request.
    logger.info("decode policy: %s", DecodePolicy.from_env().describe())
    from .latex_wrap import env_settings as _latex_env
    _latex_env()                                   # same: a bad SHREW_LATEX_WRAP* stops the boot
    _sweep_stale_tmp()

    # Every throttle in this process (VLM gate, rasterize lock, pipeline
    # semaphores, the /health empty-200 streak) is PER-PROCESS: uvicorn
    # spawns workers rather than forking, so nothing is shared. Effective
    # concurrency multiplies by the worker count (audit issue #14).
    workers = int(os.environ.get("SHREW_WORKERS", "1") or 1)
    if workers > 1:
        logger.warning(
            f"SHREW_WORKERS={workers}: the pipeline gate and rasterization "
            f"memory throttle are per-worker (effective pipeline concurrency "
            f"= {workers}x PIPELINE_CONCURRENCY). The VLM gate is "
            f"cross-process: VLM_CONCURRENCY bounds in-flight model calls "
            f"across all workers combined.")

    from concurrent.futures import ThreadPoolExecutor
    _vlm_pool = ThreadPoolExecutor(max_workers=_config.vlm_concurrency)
    _pipeline_gate = threading.Semaphore(_config.pipeline_concurrency)

    if _trim is not None:
        threading.Thread(target=_give_memory_back, name="shrew-memory", daemon=True).start()
    else:
        logger.info("this system has no malloc_trim: free memory stays with the C library")

    # Conversion-activity leases (/health "concurrency"): sweep footprints of
    # crashed workers; live workers' leases hold their flocks and survive.
    try:
        _leases.prune_stale()
    except Exception as e:  # noqa: BLE001 — advisory, never blocks startup
        logger.warning(f"lease-dir startup prune failed: {e}")

    # Auto-detect the VLM model name and the served context length. The context
    # length is not cosmetic: `max_model_len` bounds prompt + output together, so
    # a server started with too small a value silently truncates large-bucket
    # pages below the configured max_tokens (§3.1 — misdiagnosed as model
    # truncation twice). Check the real server, not our own constant.
    _ask_for_model()

    _c = default_contract()
    logger.warning("=" * 72)
    logger.warning("ACTIVE MODEL CONTRACT: %s  (%s)", _c,
                   f"for the shrew-ocr-preview {_c} model" if is_v05(_c) else
                   "for the shrew-ocr-preview v0.4 / v0.4.1 models; the v0.5 / v0.6 models need SHREW_CONTRACT=v0.5 / v0.6")
    logger.warning("A model served under the wrong contract returns failed or empty pages. "
                   "Set SHREW_CONTRACT=v0.4|v0.5|v0.6, or send the form field 'contract' per request.")
    logger.warning("=" * 72)
    if is_v05(_c):
        if (_served_max_model_len or MAX_MODEL_LEN) < V05_TOKEN_BUDGET:
            logger.error("v0.5 contract: served max_model_len %s is below the %s-token "
                         "in-distribution budget; long pages will truncate",
                         _served_max_model_len or MAX_MODEL_LEN, V05_TOKEN_BUDGET)
        from .contract import v05_budget_status
        b, cut = v05_budget_status(), v05_runaway_cut_status()
        tk = b["tokenizer"]
        (logger.info if tk["exact"] else logger.error)(
            "v0.5 budget: %s tokens; prompt counts are %s (tokenizer %s, sha256 %s)",
            b["token_budget"], "EXACT" if tk["exact"] else "a UTF-8 BYTE UPPER BOUND, not exact",
            tk["source"], (tk["sha256"] or "?")[:12])
        if cut["configured"] == "tokens":
            logger.info("v0.5 runaway cut: OUTPUT TOKENS %s from the usage vLLM reports on the "
                        "stream; a stream with no usage falls back to the %s-character cap "
                        "(counted in /health loop_guard_v05.runaway_cut)",
                        cut["token_cut"], cut["char_cap"])
        else:
            logger.warning("v0.5 runaway cut: CHARACTERS (%s); the token cut is off "
                           "(SHREW_V05_STREAM_USAGE=0)", cut["char_cap"])
    else:
        warn_if_budget_unreachable(_served_max_model_len or MAX_MODEL_LEN)

    logger.info("=" * 60)
    logger.info("SHREW SERVER STARTING")
    logger.info(f"  VLM: {_config.vlm_url} / {_config.vlm_model}")
    logger.info(f"  Context: max_model_len={_served_max_model_len or 'unknown'} "
                f"max_tokens={MAX_TOKENS} transform={IMAGE_TRANSFORM}")
    logger.info(f"  VLM concurrency: {_config.vlm_concurrency}")
    logger.info(f"  Pipeline concurrency: {_config.pipeline_concurrency}")
    logger.info("=" * 60)
    from .rasterizer import limits_too_large
    too_large = limits_too_large(places=workers * (2 if SMALL_FILE_MB > 0 else 1))
    if too_large:
        logger.warning(too_large)

    # The heron-101 figure detector is a LEGACY-pipeline dependency only —
    # the structured path gets figure bboxes from the OCR model itself. Load
    # it lazily on the first conventional/vlm request instead of paying ~5s
    # and several GB of RAM at startup for a model the default path never uses.
    logger.info("Figure detector: lazy (loads on first legacy-mode request)")

    # Discover LoRA adapters from Shrew vLLM server
    if _config.shrew_vllm_url:
        global _shrew_lora_map, _shrew_lora_format
        url = _config.shrew_vllm_url.rstrip("/")

        # Try vLLM first (adapters exposed as model IDs)
        try:
            resp = requests.get(f"{url}/v1/models", timeout=5)
            resp.raise_for_status()
            models = resp.json().get("data", [])
            lora_models = [m for m in models if m.get("parent")]
            if lora_models:
                _shrew_lora_map = {m["id"]: m["id"] for m in lora_models}
                _shrew_lora_format = "openai"
        except Exception:
            pass

        # Fall back to llama.cpp
        if not _shrew_lora_map:
            try:
                resp = requests.get(f"{url}/lora-adapters", timeout=5)
                resp.raise_for_status()
                adapters = resp.json()
                _shrew_lora_map = {}
                for a in adapters:
                    name = os.path.splitext(os.path.basename(a["path"]))[0]
                    _shrew_lora_map[name] = a["id"]
                _shrew_lora_format = "llamacpp"
            except Exception:
                pass

        if _shrew_lora_map:
            logger.info(f"Doc Processing model: {_config.shrew_vllm_url} ({_shrew_lora_format} format)")
            logger.info(f"  Adapters: {list(_shrew_lora_map.keys())}")
            normalized = _normalize_unified_adapter(_shrew_lora_map)
            if normalized is not None:
                _shrew_lora_map, detected = normalized
                logger.info(f"  Unified adapter detected: {detected} → routing all Stage 3 tasks")
            else:
                logger.warning(
                    f"  No unified adapter ({' or '.join(UNIFIED_ADAPTER_NAMES)}) "
                    f"found among {list(_shrew_lora_map.keys())} — falling back to main VLM"
                )
                _shrew_lora_map = None
                _config.shrew_vllm_url = None       # as the log says: all requests go to the main VLM
        else:
            logger.warning(f"Doc Processing model: {_config.shrew_vllm_url} — no adapters found")

    # Background readiness refresher (audit issue #17): keeps a readiness stamp
    # warm so the per-request gate consults the cache instead of running an
    # inference that would queue behind real OCR under load and false-503.
    # Runs the deep probe (optionally incl. a tiny inference) off the request
    # path, so admission never pays for it.
    from .vlm_client import READINESS_TTL_S

    async def _readiness_refresher():
        interval = max(5.0, READINESS_TTL_S / 2)
        loop = asyncio.get_running_loop()
        while True:
            try:
                if not _config.vlm_model or _served_max_model_len is None and time.time() - start < 3600:
                    await _ask_for_model_shared()
                probe = VLMClient(base_url=_config.vlm_url, model=_config.vlm_model,
                                  api_key=_config.api_key)
                await loop.run_in_executor(_ready_pool, probe.probe)
                if _config.shrew_vllm_url:
                    sp = VLMClient(base_url=_config.shrew_vllm_url, model="Qwen3.5-2B")
                    await loop.run_in_executor(_ready_pool, sp.probe)
            except Exception as e:
                logger.warning(f"Readiness refresher error: {e}")
            await asyncio.sleep(interval)

    _readiness_task = asyncio.ensure_future(_readiness_refresher())

    page_store.start()
    startup_time = time.time() - start
    logger.info(f"Server ready in {startup_time:.1f}s")
    logger.info("=" * 60)

    yield

    _readiness_task.cancel()
    if _vlm_pool:
        _vlm_pool.shutdown(wait=True)
    logger.info("Shrew server stopped")


# ── App ──────────────────────────────────────────────────────────────────────

async def _body_parse_full_handler(request: Request, exc: HTTPException):
    from fastapi.exception_handlers import http_exception_handler
    if exc.status_code == 507 or (exc.status_code == 400 and exc.__cause__ is not None
                                  and _scratch.is_full_error(exc.__cause__)):
        return JSONResponse(status_code=507, content=_scratch.full_body())
    if isinstance(exc.detail, str):
        return JSONResponse(status_code=exc.status_code, content=body(exc.detail), headers=exc.headers)
    return await http_exception_handler(request, exc)


async def _refused(request: Request, exc: Refusal):
    return _refusal(exc)


def _refusal(e: Refusal) -> JSONResponse:
    # Only for the start of the server: a model server can be off for hours.
    later = {"Retry-After": "10"} if e.reason == "not_ready" else None
    return JSONResponse(status_code=e.code, content=body(str(e), e.reason), headers=later)


async def _wrong_field(request: Request, exc: RequestValidationError):
    """A field of the request is missing or has a wrong value. FastAPI gives a list, and some callers show a text."""
    faults = "; ".join(f"{error['loc'][-1]}: {error['msg']}" for error in exc.errors()[:5])
    return JSONResponse(status_code=422, content=body(f"The request is not complete or not valid ({faults})."))


app = FastAPI(
    title="Shrew",
    description="Document to markdown + structured JSON",
    version=__version__,
    lifespan=lifespan,
)
from starlette.exceptions import HTTPException as _StarletteHTTPException  # noqa: E402
app.add_exception_handler(_StarletteHTTPException, _body_parse_full_handler)
app.add_exception_handler(Refusal, _refused)
app.add_exception_handler(RequestValidationError, _wrong_field)


class _RejectOversizeUploads:
    """Reject oversized convert bodies from the Content-Length header, BEFORE
    the framework spools the multipart body to disk (it spools first, so the
    in-handler cap alone still pays the full disk/RAM cost). Chunked bodies
    without a length fall through to _save_upload's byte-count backstop.

    Not ``@app.middleware("http")``: its wrapper hides from ``is_disconnected()``
    that the client left, and /v1/convert went on for nobody."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"].startswith("/v1/convert"):
            try:
                declared = int(dict(scope["headers"]).get(b"content-length", b"0"))
            except ValueError:
                declared = 0
            # 1 MiB margin for multipart framing around the file part.
            if declared > MAX_FILE_SIZE + 1024 * 1024:
                answer = _refusal(Refusal(f"The request body is {declared // (1024*1024)} MB. The limit is "
                                          f"MAX_UPLOAD_MB={MAX_UPLOAD_MB:.0f}. Send a smaller file, or increase "
                                          "MAX_UPLOAD_MB on the server.", "file_too_large", 413))
                return await answer(scope, receive, send)
        await self.app(scope, receive, send)


app.add_middleware(_RejectOversizeUploads)


# ── Endpoints ────────────────────────────────────────────────────────────────


@app.get("/", include_in_schema=False)
async def index():
    return RedirectResponse(url="/ui")


@app.get("/ui", include_in_schema=False)
async def ui():
    """Built-in conversion viewer: upload a document, watch progress, view
    the result as rendered document / markdown / JSON. Self-contained page,
    no external assets."""
    return HTMLResponse(UI_HTML)


def _fallback_health() -> dict:
    from . import fallback as fb
    if not fb.enabled():
        return {"enabled": False}
    return {"enabled": True, "model": fb.FALLBACK_MODEL or "(auto)",
            "glyph_target": fb.FALLBACK_GLYPH_TARGET,
            "max_long_edge": fb.FALLBACK_MAX_LONG_EDGE}


# What /health reads from folders. Lease files and telemetry can be on a disk, and
# a disk can stand still: one thread for each question, and /health does not wait
# longer than HEALTH_WAIT_S. It then shows the last known state.
_folder_pool = _ThreadPoolExecutor(max_workers=4, thread_name_prefix="shrew-folder")
_folder_asked: dict = {}
_folder_known: dict = {}


async def _from_folder(name: str, read, nothing):
    """(value, True), or (the last known value, False) without an answer in time."""
    loop = asyncio.get_running_loop()
    asked = _folder_asked.get(name)
    if asked is None or asked[0] is not loop or asked[1].done():
        asked = _folder_asked[name] = (loop, loop.run_in_executor(_folder_pool, read))
    try:
        _folder_known[name] = await asyncio.wait_for(asyncio.shield(asked[1]), HEALTH_WAIT_S)
        return _folder_known[name], True
    except Exception as e:  # noqa: BLE001 — /health must never fail on this
        logger.warning(f"/health: no answer for {name}: {type(e).__name__}")
        return _folder_known.get(name, nothing), False


async def _concurrency_health() -> dict:
    """Non-secret capacity + live activity for /health. The pipeline gate is
    PER WORKER (uvicorn workers are separate processes), so its effective
    limit multiplies by the worker count. The VLM gate is CROSS-PROCESS
    (flock slot files, v0.3.8): VLM_CONCURRENCY bounds in-flight model calls
    across all workers combined, and in_flight reports the live machine-wide
    count. Conversion counts aggregate across all workers via the lease
    directory — no live inference involved."""
    if _config is not None:
        workers = _config.workers
        pl, vl = _config.pipeline_concurrency, _config.vlm_concurrency
    else:
        workers = int(os.environ.get("SHREW_WORKERS", "1") or 1)
        pl = int(os.environ.get("PIPELINE_CONCURRENCY", "3"))
        vl = int(os.environ.get("VLM_CONCURRENCY", "4"))
    asked = {"conversions": (_leases.snapshot, {"running": 0, "queued": 0}),
             "vlm": (_leases.vlm_in_flight, 0),
             "active": (lambda: _tel.read_live(), [])}
    answers = await asyncio.gather(*(_from_folder(name, *question) for name, question in asked.items()))
    (conversions, in_flight, live), late = [value for value, _ in answers], [
        name for name, (_, answered) in zip(asked, answers) if not answered]
    # Live in-flight run telemetry (GitLab #24): phase + progress + RSS for
    # each running conversion, so a long book can be watched in real time.
    # Content-free; advisory (a live worker's own liveness is not proven).
    conversions = {**conversions, "active": [
        {k: r.get(k) for k in ("phase", "pages_done", "total_pages", "rss_mb", "elapsed_s")}
        for r in live]}
    return {
        "workers": workers,
        "pipeline": {"per_worker_limit": pl, "effective_limit": workers * pl,
                     "small_file_places": workers if SMALL_FILE_MB > 0 else 0},
        "vlm": {"limit": vl, "cross_process": True, "in_flight": in_flight},
        "conversions": conversions,
        **({"no_answer_from": late} if late else {}),
    }


@app.get("/health")
async def health():
    concurrency = await _concurrency_health()
    scratch, _ = await _from_folder("scratch", _scratch.status, {})
    unavailable = []
    if not _config.vlm_model:
        try:
            await asyncio.wait_for(_model_name(), HEALTH_WAIT_S)
        except (HTTPException, Refusal, asyncio.TimeoutError):
            pass
    vlm = VLMClient(base_url=_config.vlm_url, model=_config.vlm_model, api_key=_config.api_key)
    if not _config.vlm_model or not await _is_ready(vlm, HEALTH_WAIT_S):
        unavailable.append("vlm")
    if _config.shrew_vllm_url:
        shrew_vlm = VLMClient(base_url=_config.shrew_vllm_url, model="Qwen3.5-2B")
        if not await _is_ready(shrew_vlm, HEALTH_WAIT_S):
            unavailable.append("shrew_vlm")
    transport = vlm.readiness_snapshot().get("transport_errors", {})
    if unavailable:
        # v0.3.15 (GitLab #28): a tripped readiness (consecutive transport errors
        # AND a failed socket re-probe) is reported as "degraded" with the counts,
        # so a dead backend behind a warm cache can no longer read as "ok".
        if transport.get("tripped"):
            return JSONResponse(
                status_code=503,
                content={"server_version": __version__, "status": "degraded", "unavailable": unavailable,
                         "detail": (f"There is no answer from the model server: {transport.get('consecutive')} transport errors one "
                                    "after the other, and the connection test failed. Start the model server again."),
                         "transport_errors": transport, "concurrency": concurrency, "scratch": scratch},
            )
        return JSONResponse(
            status_code=503,
            content={"server_version": __version__, "status": "unhealthy", "unavailable": unavailable,
                     "transport_errors": transport, "concurrency": concurrency, "scratch": scratch},
        )

    # §5.3 empty-200 watch: consecutive blank completions returned with HTTP
    # 200 are the TP-rank-desync signature. The model server answers health
    # checks normally while producing nothing, so this is the only signal.
    streak = empty_200_streak()
    if streak >= EMPTY_200_ALERT_THRESHOLD:
        return JSONResponse(
            status_code=503,
            content={"server_version": __version__, "status": "degraded", "empty_200_streak": streak,
                     "detail": "All answers of the model server were empty. Restart the model server.",
                     "concurrency": concurrency, "scratch": scratch},
        )

    # Serving-contract config. `capacity.ok` false means the served
    # max_model_len cannot reach the configured max_tokens on some tile bucket:
    # those pages will be truncated silently, and the truncation looks exactly
    # like a loop downstream. That is a misconfiguration, not a runtime fault,
    # so it degrades the probe too.
    served = _served_max_model_len or MAX_MODEL_LEN
    v05_default = is_v05(default_contract())
    if v05_default:
        # v0.5 bounds each call by its own prompt inside the 30,000-token
        # in-distribution budget; the serve must hold that whole budget.
        capacity = {"contract": default_contract(), "max_model_len": served,
                    "token_budget": V05_TOKEN_BUDGET, "ok": served >= V05_TOKEN_BUDGET}
    else:
        capacity = check_output_budget(served)
    body = {
        "server_version": __version__,
        "status": "ok",
        "empty_200_streak": streak,
        "image_transform": IMAGE_TRANSFORM,
        "capacity": capacity,
        "loop_guard": {
            "enabled": STREAM_GUARD_ENABLED,
            "window_chars": STREAM_GUARD_WINDOW_CHARS,
            "ratio": STREAM_GUARD_RATIO,
            "consecutive": STREAM_GUARD_CONSECUTIVE,
        },
        "fallback": _fallback_health(),
        "vlm_readiness": vlm.readiness_snapshot(),
        "transport_errors": transport,
        "concurrency": concurrency,
        "scratch": scratch,
    }
    if v05_default:
        body["contract"] = default_contract()        # v0.4 keeps the v0.4.1 body exactly
        body["loop_guard_v05"] = {**v05_guard_params(), "runaway_cut": v05_runaway_cut_status()}
        from .contract import v05_budget_status
        body["budget_v05"] = v05_budget_status()
    if not capacity["ok"]:
        body["status"] = "degraded"
        return JSONResponse(status_code=503, content=body)
    return body


_SUPPORTED_EXTENSIONS = (
    {".pdf"} | IMAGE_EXTENSIONS | OFFICE_EXTENSIONS
    | SPREADSHEET_EXTENSIONS | TEXT_EXTENSIONS | {CSV_EXTENSION}
)
_SKIP_CHUNKING_CLASSES = {"spreadsheet", "csv"}
# Every supported class now has a modality under the shrew-ocr-preview
# contract: pdf/image/office rasterize to the image arm, text/csv/spreadsheet
# go through their deterministic extractor into the text arm.
_STRUCTURED_ELIGIBLE_CLASSES = {"pdf", "image", "office",
                                "text", "csv", "spreadsheet"}
# "raw" is the structured pipeline rendered as flat text instead of JSON.
_STRUCTURED_MODES = {"structured", "raw"}
_MODES = ("structured", "raw", "vlm", "conventional")


_figure_converter_lock = threading.Lock()
_figure_converter_loaded = False


def _get_figure_converter():
    """Load the legacy heron-101 figure detector on first use (thread-safe)."""
    global _figure_converter, _figure_converter_loaded
    if _figure_converter_loaded:
        return _figure_converter
    with _figure_converter_lock:
        if _figure_converter_loaded:
            return _figure_converter
        try:
            from .docling_client import create_figure_converter
            device = os.environ.get("DOCLING_DEVICE", "auto")
            _figure_converter = create_figure_converter(device=device)
            logger.info("Heron-101 figure detector loaded (lazy)"
                        if _figure_converter else
                        "torch/transformers unavailable — figure detection disabled")
        except Exception as e:
            logger.warning(f"Failed to initialize figure detector: {e}")
            _figure_converter = None
        _figure_converter_loaded = True
    return _figure_converter


def _sweep_stale_tmp(max_age_h: float | None = None) -> int:
    """Remove stale shrew_* conversion dirs / uploads / LO profiles in tmp.

    Normal requests clean up in their finally blocks — but an OOM-killed
    worker, a container restart, or a crash mid-conversion leaks the whole
    tree (upload + per-page PNGs, easily GBs per incident) and nothing else
    ever deletes it. Runs once at startup; age threshold keeps live
    conversions of other workers safe.
    """
    if max_age_h is None:
        max_age_h = float(os.environ.get("SHREW_TMP_MAX_AGE_H", "24"))
    cutoff = time.time() - max_age_h * 3600
    tmp = tempfile.gettempdir()
    removed = 0
    try:
        names = os.listdir(tmp)
    except OSError:
        return 0
    for name in names:
        if not name.startswith(("shrew_", "shrew_up_", "shrew_lo_")):
            continue
        path = os.path.join(tmp, name)
        try:
            if os.path.getmtime(path) > cutoff:
                continue
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.unlink(path)
            removed += 1
        except OSError:
            continue
    if removed:
        logger.info(f"Swept {removed} stale temp artifact(s) older than {max_age_h:.0f}h")
    return removed


def _save_upload(upload: UploadFile) -> str:
    """Save uploaded file to a temp path and return the path."""
    suffix = os.path.splitext(upload.filename or "doc.pdf")[1].lower()
    if suffix not in _SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=unsupported_file_type(suffix),
        )
    # shrew_up_ prefix makes stale uploads sweepable at startup (issue #11).
    try:
        fd, path = tempfile.mkstemp(prefix="shrew_up_", suffix=suffix)
    except OSError as e:
        if _scratch.is_full_error(e):
            raise HTTPException(status_code=507, detail=_scratch.FULL_DETAIL) from e
        raise
    total = 0
    try:
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_FILE_SIZE:
                raise Refusal(f"The file is larger than {MAX_UPLOAD_MB:.0f} MB. Send a smaller file, or "
                              "increase MAX_UPLOAD_MB on the server.", "file_too_large", 413)
            rest = memoryview(chunk)
            while rest:                 # a disk that is nearly full takes a part, without an error
                rest = rest[os.write(fd, rest):]
    except Exception as e:
        os.close(fd)
        os.unlink(path)
        if not isinstance(e, HTTPException) and _scratch.is_full_error(e):
            raise HTTPException(status_code=507, detail=_scratch.FULL_DETAIL) from e
        raise
    else:
        os.close(fd)
    return path


def _resolve_model(model_field: Optional[str]) -> tuple[str, str, Optional[str]]:
    """Resolve model from request or use server default."""
    return _config.vlm_url, model_field or _config.vlm_model, _config.api_key


# The file work of a request (upload, work folder, lease file) has threads of its
# own: when a folder stands still, the request waits and not the server.
_file_pool = _ThreadPoolExecutor(max_workers=8, thread_name_prefix="shrew-files")


# glibc keeps the memory of a finished document for the next one, in pieces that it
# seldom can use: after 2,300 documents, the process had more than 1 GB, with less than
# 50 MB in use. musl has no such call and does not need it.
_trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
_document_ended = threading.Event()


def _give_memory_back(wait: float = 10.0) -> None:
    """Some seconds after a document ended, one time for all that ended until then.
    One thread does only this: no request waits for it."""
    while True:
        _document_ended.wait()
        time.sleep(wait)
        _document_ended.clear()
        try:
            _trim(0)            # 20 to 60 ms, and other threads go on
        except Exception as e:  # noqa: BLE001 - the answers are not concerned
            logger.warning("free memory was not given back: %s", type(e).__name__)


def _remove(tmp_path: str, output_dir: str | None, lease=None) -> None:
    sent_name.forget(tmp_path)
    if lease is not None:
        lease.release()
    if os.path.exists(tmp_path):
        os.unlink(tmp_path)
    if output_dir:
        shutil.rmtree(output_dir, ignore_errors=True)
    _document_ended.set()


def _take_in(upload: UploadFile) -> tuple:
    """(upload, work folder, lease, file class) of a new request."""
    tmp_path, output_dir = _save_upload(upload), None
    try:
        sent_name.keep(tmp_path, upload.filename)
        output_dir = tempfile.mkdtemp(prefix="shrew_")
        # Activity lease: queued now, running when the pipeline gate is acquired,
        # released by whichever clean-up runs.
        return tmp_path, output_dir, _leases.new_lease(), classify_file(tmp_path)
    except Exception as e:
        _remove(tmp_path, output_dir)
        if _scratch.is_full_error(e):
            raise HTTPException(status_code=507, detail=_scratch.FULL_DETAIL) from e
        raise


async def _admit(upload: UploadFile) -> tuple:
    taken = _file_pool.submit(_take_in, upload)
    try:
        return await asyncio.shield(asyncio.wrap_future(taken))
    except asyncio.CancelledError:      # the client left: remove what is still being made
        def drop(done):                 # hangs on the thread, not on the loop: the server can stop before this
            if not done.cancelled() and done.exception() is None:
                try:
                    _file_pool.submit(_remove, *done.result()[:3])
                except RuntimeError:    # the server stops: no thread takes work any more
                    _remove(*done.result()[:3])
        taken.add_done_callback(drop)
        raise


def _run_id(path: str) -> str:
    """A stable, content-DERIVED id for a run — never the filename. Cheap: file
    size plus the first 64 KiB, so the same document correlates across retries
    without hashing gigabytes. Not reversible to document content."""
    import hashlib as _h
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(65536)
        return _h.sha256(str(size).encode() + head).hexdigest()[:16]
    except OSError:
        return _h.sha256(os.urandom(16)).hexdigest()[:16]


def _tel_sample_s() -> float:
    """Resource-sample heartbeat for the run trace (seconds)."""
    try:
        return float(os.environ.get("SHREW_TELEMETRY_SAMPLE_S", "10"))
    except ValueError:
        return 10.0


def _validate_decode_params(temperature, retry_temperature, seed_policy,
                            retry_enforce=None, contract=None, figure_check=None,
                            heading_fix=None):
    """Per-request decode overrides: first-pass ``temperature``,
    ``retry_temperature``, ``seed_policy`` and ``retry_enforce`` — same rules as
    SHREW_TRY1_TEMP / SHREW_TRY2_TEMP / SHREW_SEED_POLICY / SHREW_TRY2_ENFORCE;
    all None = env defaults. An invalid value is a client error (400), never a
    silent fallback."""
    if (temperature is None and retry_temperature is None and seed_policy is None
            and retry_enforce is None and contract is None and figure_check is None
            and heading_fix is None):
        return None
    try:
        return DecodePolicy.from_env().with_overrides(
            temperature=temperature, retry_temperature=retry_temperature,
            seed_policy=seed_policy, retry_enforce=retry_enforce,
            contract=contract, figure_check=figure_check, heading_fix=heading_fix)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None


def _validate_mode(mode: str) -> str:
    mode = (mode or "").strip().lower() or "structured"
    if mode not in _MODES:
        raise HTTPException(status_code=400, detail=f"pipeline_mode {mode[:40]} is not valid. Use one of: {', '.join(_MODES)}.")
    return mode


def _why_not_ready(vlm) -> str:
    if getattr(vlm, "not_served", False):
        return (f"The model server does not have the model {vlm.model[:80]} at the moment. "
                "Make sure that the model name is correct, or try again in some minutes.")
    return MODEL_SERVER_DOWN


def _validate_summary_params(summary_mode, summary_max_chars):
    """Per-request doc-summary overrides: same enum / limits as the env knobs
    (SHREW_DOC_SUMMARY_MODE / SHREW_DOC_SUMMARY_MAX_CHARS); None = env default.
    An invalid value is a client error (400), never a silent fallback."""
    try:
        if summary_mode is not None:
            summary_mode = validate_summary_mode(summary_mode)
        if summary_max_chars is not None:
            summary_max_chars = validate_summary_max_chars(summary_max_chars)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    return summary_mode, summary_max_chars


@app.post("/v1/convert")
async def convert(
    request: Request,
    file: UploadFile = File(...),
    pipeline_mode: str = Form("structured"),
    model: Optional[str] = Form(None),
    pages: Optional[str] = Form(None),
    format: str = Form("json"),          # "json" | "markdown"
    skip_extraction: bool = Form(False),
    skip_stage3: bool = Form(False),     # deprecated alias of skip_extraction
    high_dpi: int = Form(200),
    summary_mode: Optional[str] = Form(None),        # per-request SHREW_DOC_SUMMARY_MODE
    summary_max_chars: Optional[str] = Form(None),   # per-request SHREW_DOC_SUMMARY_MAX_CHARS (400 if invalid)
    temperature: Optional[str] = Form(None),         # per-request SHREW_TRY1_TEMP (400 if invalid)
    retry_temperature: Optional[str] = Form(None),   # per-request SHREW_TRY2_TEMP (400 if invalid)
    seed_policy: Optional[str] = Form(None),         # per-request SHREW_SEED_POLICY (400 if invalid)
    retry_enforce: Optional[str] = Form(None),       # per-request SHREW_TRY2_ENFORCE (400 if invalid)
    contract: Optional[str] = Form(None),            # per-request SHREW_CONTRACT: v0.4 | v0.5 | v0.6 (400 if invalid)
    figure_check: Optional[str] = Form(None),        # v0.5 only: SHREW_FIGURE_CHECK (default on)
    heading_fix: Optional[str] = Form(None),         # v0.5 only: SHREW_HEADING_FIX (default on)
):
    if format not in ("json", "markdown"):
        raise HTTPException(422, "format must be 'json' or 'markdown'")
    skip_extraction = skip_extraction or skip_stage3  # skip_stage3: deprecated alias
    """Convert a document to markdown + structured JSON."""
    if _config is None:
        raise Refusal(NOT_READY, "not_ready")
    summary_mode, summary_max_chars = _validate_summary_params(summary_mode, summary_max_chars)
    decode = _validate_decode_params(temperature, retry_temperature, seed_policy, retry_enforce,
                                     contract, figure_check, heading_fix)
    pipeline_mode = _validate_mode(pipeline_mode)

    if not model:
        await _model_name()
    vlm_url, vlm_model, api_key = _resolve_model(model)

    page_range = None
    if pages:
        try:
            page_range = parse_page_range(pages)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"The page range {pages} is not valid. Enter a range such as 1-5, or one page such as 3.",
            )

    # Pre-flight VLM health check
    vlm = VLMClient(base_url=vlm_url, model=vlm_model, api_key=api_key)
    if not await _is_ready(vlm):
        raise Refusal(_why_not_ready(vlm), "model_backend_unavailable")
    if _config.shrew_vllm_url:
        shrew_vlm = VLMClient(base_url=_config.shrew_vllm_url, model="Qwen3.5-2B")
        if not await _is_ready(shrew_vlm):
            raise Refusal(DOC_MODEL_SERVER_DOWN, "model_backend_unavailable")

    tmp_path, output_dir, lease, file_class = await _admit(file)
    skip_chunking = file_class in _SKIP_CHUNKING_CLASSES

    # try encloses the semaphore acquisition: a request cancelled while
    # QUEUED (client gone, server shutdown) must still clean its upload and
    # output dir — with cleanup inside the async-with body, cancel-at-acquire
    # leaked both (audit issue #11).
    # The pipeline is made cancellable via this ProgressReporter (audit issue
    # #16). Two triggers can cancel it:
    #  1. the client leaves: seen within a second when its connection ends. A
    #     proxy that keeps its connection open hides it.
    #  2. an optional hard wall-clock deadline (SHREW_CONVERT_DEADLINE_S, 0 =
    #     off) — the reliable bound on an abandoned or runaway single request.
    #     Left off by default so legitimate large books are never truncated.
    progress = ProgressReporter()
    deadline_s = float(os.environ.get("SHREW_CONVERT_DEADLINE_S", "0") or 0)

    too_slow: list[Refusal] = []            # the end by the deadline, and the caller still waits

    async def _watch_cancel():
        waited = 0.0
        try:
            while True:
                if await request.is_disconnected():
                    logger.info("Client disconnected — cancelling /v1/convert")
                    progress.cancel()
                    return
                if deadline_s and waited >= deadline_s:
                    logger.warning(
                        f"/v1/convert exceeded SHREW_CONVERT_DEADLINE_S={deadline_s:.0f}s "
                        f"— cancelling")
                    too_slow.append(Refusal(f"The conversion timed out after {deadline_s:g} s, so there is no result. Convert fewer "
                                            "pages, or increase SHREW_CONVERT_DEADLINE_S on the server.", "timed_out"))
                    progress.cancel()
                    return
                await asyncio.sleep(1.0)
                waited += 1.0
        except asyncio.CancelledError:
            return

    async def _acquire_place() -> Optional[threading.Semaphore]:
        """Wait for a place in this worker WITHOUT blocking the event
        loop. Returns None if cancelled while queued. The wait must not hold a
        thread: with more waiting documents than threads in the common pool, the
        document whose turn it is found no thread, and the server stood still."""
        ticket = _waiting_line.join(small)
        try:
            while not (gate := _take_place(ticket)):
                if progress.is_cancelled():
                    return None
                await asyncio.sleep(_LOOK_S)
            return gate
        finally:
            _waiting_line.leave(ticket)

    # The watcher covers the QUEUED phase too: a disconnect or deadline while
    # waiting for capacity must release the slot, not hold it.
    watcher = asyncio.ensure_future(_watch_cancel())
    place, small = None, _is_small(tmp_path)
    try:
        place = await _acquire_place()
        if not place:
            raise CancelledException()
        loop = asyncio.get_running_loop()
        config = PipelineConfig(
            vlm_url=vlm_url,
            vlm_model=vlm_model,
            api_key=api_key,
            high_dpi=high_dpi,
            vlm_concurrency=_config.vlm_concurrency,
            skip_stage3=skip_extraction,
            skip_chunking=skip_chunking,
            page_range=page_range,
            accurate=not _config.shrew_vllm_url,
            shrew_vllm_url=_config.shrew_vllm_url,
            shrew_lora_map=_shrew_lora_map,
            shrew_lora_format=_shrew_lora_format,
            shrew_async_stage3=os.environ.get("SHREW_ASYNC_STAGE3", "").lower() in ("1", "true", "yes"),
            section_max_tokens=int(os.environ.get("SECTION_MAX_TOKENS", "6000")),
        )

        def _convert(trace):
            if pipeline_mode in _STRUCTURED_MODES and file_class in _STRUCTURED_ELIGIBLE_CLASSES:
                return run_structured_pipeline(
                    tmp_path, output_dir, config,
                    raw=(pipeline_mode == "raw"),
                    progress=progress,
                    trace=trace,
                    summary_mode=summary_mode,
                    summary_max_chars=summary_max_chars,
                    decode=decode,
                )
            return run_pipeline(
                tmp_path, output_dir, config,
                figure_converter=_get_figure_converter(),
                vlm_pool=_vlm_pool,
                progress=progress,
            )

        def _run():
            # Crash-surviving diagnostics for this run (GitLab #24). Content-free:
            # keyed by a cheap content hash (never the filename), records only
            # server state + failure evidence. A NullTrace stands in if disabled.
            # Written in this thread only: each line waits for the disk.
            lease.mark_running()
            rasterizer.RASTERIZE_LOCK.this_thread_has_a_small_file(small)
            trace = _tel.new_trace(_run_id(tmp_path), sample_interval_s=_tel_sample_s())
            status = "failed"
            try:
                result = _convert(trace)
                trace.phase("serialize_start")
                response = _build_response(result, skip_extraction, model=vlm_model)
                trace.phase("serialize_done")
                status = "done"
                return response, result.kept_pages
            except CancelledException:
                status = "cancelled"
                raise
            except (ModelBackendDownError, ModelEmptyAnswersError):
                raise
            except Exception as e:
                trace.died(trace.current_phase, e)  # phase + category, never content
                raise
            finally:
                trace.close(status)

        # A thread of its own: the gate limits how many there are, and nobody
        # else can take the place of a document that has its turn.
        own = _ThreadPoolExecutor(max_workers=1, thread_name_prefix="shrew-convert")
        try:
            response, kept = await loop.run_in_executor(own, _run)
        finally:
            own.shutdown(wait=False)
        # After the answer is sent, not before: the next try can still need the pages.
        delivered = BackgroundTask(page_store.forget, [] if await request.is_disconnected() else kept)
        if format == "markdown":
            # structured markdown only — same assembly the JSON carries in
            # its "markdown" key, as a text/markdown body
            return PlainTextResponse(response["markdown"],
                                     media_type="text/markdown; charset=utf-8", background=delivered)
        return JSONResponse(content=response, background=delivered)

    except CancelledException:
        # Client went away and the pipeline unwound at a page boundary. The
        # response is moot (nobody is listening); log quietly, don't 500.
        logger.info("Pipeline cancelled before completion (disconnect or deadline)")
        if too_slow:
            return _refusal(too_slow[0])
        return JSONResponse(status_code=499, content=body("The conversion was stopped."))
    except ModelBackendDownError as e:
        # The model backend died mid-run. Fail LOUD with a 503 instead of a
        # misleading 200 on a mostly-empty document (GitLab #25).
        logger.error(f"Model backend down: {e}")
        return _refusal(e)
    except ModelEmptyAnswersError as e:
        # Not a 5xx: the model server is up, so a caller must not hold its queue, and
        # a gateway in between may give every 5xx the same meaning.
        logger.error(f"Empty answers: {e}")
        return _refusal(e)
    except Exception as e:
        if _scratch.is_full_error(e):
            logger.error("Scratch full mid-conversion; request failed with 507 (no disk fallback)")
            return JSONResponse(status_code=507, content=_scratch.full_body())
        logger.error(f"Pipeline error: {e}", exc_info=True)
        return _refusal(e if isinstance(e, Refusal) else Refusal(sentence(e)))
    finally:
        watcher.cancel()
        if place:
            place.release()
        # A folder that stands still does not hold back a finished answer for long.
        await asyncio.wait([asyncio.get_running_loop().run_in_executor(
            _file_pool, _remove, tmp_path, output_dir, lease)], timeout=1.0)


@app.post("/v1/convert/stream")
async def convert_stream(
    file: UploadFile = File(...),
    pipeline_mode: str = Form("structured"),
    model: Optional[str] = Form(None),
    pages: Optional[str] = Form(None),
    skip_extraction: bool = Form(False),
    skip_stage3: bool = Form(False),     # deprecated alias of skip_extraction
    high_dpi: int = Form(200),
    summary_mode: Optional[str] = Form(None),        # per-request SHREW_DOC_SUMMARY_MODE
    summary_max_chars: Optional[str] = Form(None),   # per-request SHREW_DOC_SUMMARY_MAX_CHARS (400 if invalid)
    temperature: Optional[str] = Form(None),         # per-request SHREW_TRY1_TEMP (400 if invalid)
    retry_temperature: Optional[str] = Form(None),   # per-request SHREW_TRY2_TEMP (400 if invalid)
    seed_policy: Optional[str] = Form(None),         # per-request SHREW_SEED_POLICY (400 if invalid)
    retry_enforce: Optional[str] = Form(None),       # per-request SHREW_TRY2_ENFORCE (400 if invalid)
    contract: Optional[str] = Form(None),            # per-request SHREW_CONTRACT: v0.4 | v0.5 | v0.6 (400 if invalid)
    figure_check: Optional[str] = Form(None),        # v0.5 only: SHREW_FIGURE_CHECK (default on)
    heading_fix: Optional[str] = Form(None),         # v0.5 only: SHREW_HEADING_FIX (default on)
):
    skip_extraction = skip_extraction or skip_stage3  # skip_stage3: deprecated alias
    """Convert a document with SSE streaming progress."""
    if _config is None:
        raise Refusal(NOT_READY, "not_ready")
    summary_mode, summary_max_chars = _validate_summary_params(summary_mode, summary_max_chars)
    decode = _validate_decode_params(temperature, retry_temperature, seed_policy, retry_enforce,
                                     contract, figure_check, heading_fix)
    pipeline_mode = _validate_mode(pipeline_mode)

    if not model:
        await _model_name()
    vlm_url, vlm_model, api_key = _resolve_model(model)

    page_range = None
    if pages:
        try:
            page_range = parse_page_range(pages)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"The page range {pages} is not valid. Enter a range such as 1-5, or one page such as 3.",
            )

    # Pre-flight VLM health check
    vlm = VLMClient(base_url=vlm_url, model=vlm_model, api_key=api_key)
    if not await _is_ready(vlm):
        raise Refusal(_why_not_ready(vlm), "model_backend_unavailable")
    if _config.shrew_vllm_url:
        shrew_vlm = VLMClient(base_url=_config.shrew_vllm_url, model="Qwen3.5-2B")
        if not await _is_ready(shrew_vlm):
            raise Refusal(DOC_MODEL_SERVER_DOWN, "model_backend_unavailable")

    tmp_path, output_dir, lease, file_class = await _admit(file)
    skip_chunking = file_class in _SKIP_CHUNKING_CLASSES

    progress = ProgressReporter()
    kept: list[str] = []
    def run_in_thread():
        small = _is_small(tmp_path)
        rasterizer.RASTERIZE_LOCK.this_thread_has_a_small_file(small)
        ticket = _waiting_line.join(small)
        try:
            while not (place := _take_place(ticket)) and not progress.is_cancelled():
                time.sleep(_LOOK_S)
        finally:
            _waiting_line.leave(ticket)
        if not place:                       # the client left before its turn
            _remove(tmp_path, output_dir, lease)
            progress.sentinel()
            return
        # From here on this thread holds a place for documents. Nothing may stand
        # between the place and the `try` whose `finally` gives it back.
        trace, trace_status = _tel.NullTrace(), "done"
        try:
            lease.mark_running()
            trace = _tel.new_trace(_run_id(tmp_path), sample_interval_s=_tel_sample_s())
            config = PipelineConfig(
                vlm_url=vlm_url,
                vlm_model=vlm_model,
                api_key=api_key,
                high_dpi=high_dpi,
                vlm_concurrency=_config.vlm_concurrency,
                skip_stage3=skip_extraction,
                skip_chunking=skip_chunking,
                page_range=page_range,
                accurate=not _config.shrew_vllm_url,
                shrew_vllm_url=_config.shrew_vllm_url,
                shrew_lora_map=_shrew_lora_map,
                shrew_lora_format=_shrew_lora_format,
                shrew_async_stage3=os.environ.get("SHREW_ASYNC_STAGE3", "").lower() in ("1", "true", "yes"),
                section_max_tokens=int(os.environ.get("SECTION_MAX_TOKENS", "6000")),
            )

            if pipeline_mode in _STRUCTURED_MODES and file_class in _STRUCTURED_ELIGIBLE_CLASSES:
                result = run_structured_pipeline(
                    tmp_path, output_dir, config, progress=progress,
                    raw=(pipeline_mode == "raw"),
                    trace=trace,
                    summary_mode=summary_mode,
                    summary_max_chars=summary_max_chars,
                    decode=decode,
                )
            else:
                result = run_pipeline(
                    tmp_path, output_dir, config,
                    figure_converter=_get_figure_converter(),
                    progress=progress,
                    vlm_pool=_vlm_pool,
                )

            trace.phase("serialize_start")
            response = _build_response(result, skip_extraction, model=vlm_model)
            trace.phase("serialize_done")
            kept.extend(result.kept_pages)
            progress.emit_complete(response)

        except CancelledException:
            logger.info("Pipeline cancelled (client disconnected)")
            trace_status = "cancelled"
        except ModelBackendDownError as e:
            logger.error(f"Model backend down: {e}")
            trace_status = "failed"
            progress.emit_error(str(e), e.reason, f"{e.reason}: {e}")
        except ModelEmptyAnswersError as e:
            logger.error(f"Empty answers: {e}")
            trace_status = "failed"
            progress.emit_error(str(e), e.reason, f"{e.reason}: {e}")
        except Exception as e:
            trace_status = "failed"
            if _scratch.is_full_error(e):
                logger.error("Scratch full mid-conversion; stream failed (no disk fallback)")
                progress.emit_error(_scratch.FULL_DETAIL, "scratch_full", f"scratch_full: {_scratch.FULL_DETAIL}")
            else:
                logger.error(f"Pipeline error: {e}", exc_info=True)
                progress.emit_error(sentence(e), e.reason if isinstance(e, Refusal) else None)
            trace.died(trace.current_phase, e)  # phase + category, never content
        finally:
            place.release()
            try:
                _remove(tmp_path, output_dir, lease)
            finally:
                progress.sentinel()
                trace.close(trace_status)

    async def next_event():
        """The next event, or None at the end. An open stream holds no thread."""
        while True:
            try:
                return progress.queue.get_nowait()
            except queue.Empty:
                if progress.is_cancelled():
                    return None
                await asyncio.sleep(0.1)

    async def event_generator():
        thread = threading.Thread(target=run_in_thread, daemon=True)
        started = False
        try:
            thread.start()
            started = True
            while True:
                event = await next_event()
                if event is None:
                    break
                evt_name = event.pop("event", "progress")
                yield {"event": evt_name, "data": json.dumps(event)}
            _file_pool.submit(page_store.forget, kept)      # the last event is sent
        except BaseException:       # the client left, or no thread could be started
            progress.cancel()
            # NO thread.join here: this except body runs ON the event loop,
            # and the pipeline thread rarely exits within seconds — every
            # disconnect used to freeze ALL requests (SSE, /health, new
            # connections) for the full join timeout. The worker thread owns
            # its cleanup (run_in_thread's finally) and exits at the next
            # page boundary after progress.cancel().
            if not started:
                # Cancelled before the worker existed: nothing else will
                # clean the upload/output dir — do it here (audit issue #11).
                _file_pool.submit(_remove, tmp_path, output_dir, lease)
            raise

    return EventSourceResponse(event_generator())


def _build_response(result: PipelineResult, skip_stage3: bool, model: str = "") -> dict:
    """Build the spec-format JSON response."""
    response = {
        # What made this answer: a caller can store it with the document. The
        # contract is null in raw mode for files that need no model.
        "server_version": __version__,
        "model": model,
        "contract": result.processing_log.get("decode", {}).get("contract"),
        "markdown": result.clean_markdown,
        "images": result.structured_json.get("images", []),
        "processing_log": {
            "total_pages": result.processing_log.get("total_pages", 0),
            "total_figures": result.processing_log.get("total_figures", 0),
            "total_time_seconds": result.processing_log.get("total_time_seconds", 0),
        },
    }

    # decode: the per-document decode recipe + rescued_by / attempts / model_calls
    # tallies; table_stitch and doc_summary are small scalar reports. fidelity
    # names codes and numbers that are not in the file's text, at most 100.
    # figure_check / heading_fix: v0.5 only (absent under v0.4, so v0.4 is unchanged).
    for key in ("modality", "gates", "failed_pages", "decode", "table_stitch", "doc_summary",
                "figure_check", "heading_fix", "latex_wrap", "pages", "text_pagination",
                "failed_page_numbers", "fallback_page_numbers", "content_cut", "page_notes", "workbook",
                "missing_text", "missing_text_lines", "picture_text", "picture_text_lines", "incomplete_pages",
                "outside_page_text", "outside_page_text_lines", "pictures_not_made", "hidden_slides", "hidden_slides_count",
                "not_compared_pages", "numbers_not_compared_pages", "letters_without_font", "lost_in_document", "titles", "fidelity",
                "unsure_pages"):
        if key in result.processing_log:
            response["processing_log"][key] = result.processing_log[key]

    # raw mode returns no structured_json at all: the stage-3 keys are omitted
    # rather than returned empty, so a caller can't mistake "no model ran" for
    # "the model found nothing".
    if not skip_stage3 and result.structured_json:
        response["metadata"] = result.structured_json.get("metadata", {})
        response["summary"] = result.structured_json.get("summary", "")
        response["semantic_chunks"] = result.structured_json.get("semantic_chunks", [])
        response["tables"] = result.structured_json.get("tables", [])

    return response
