"""Server-level tests: /v1/convert routes through the v2 structured pipeline
by default, exposes the new `tables` key, and shares one rasterize lock with
the legacy pipeline.

The model is never hit — VLMClient is monkeypatched everywhere it gets
constructed (server.py's preflight health check AND structured_pipeline's
per-page extraction calls) with a fake that returns canned 5-key JSON.
"""

from pathlib import Path
import asyncio
import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from PIL import Image

import app.pipeline as pipeline_module
import app.rasterizer as rasterizer_module
import app.server as server_module
from app.models import PipelineResult
from app.server import ServerConfig, _build_response, app

GOOD_PAGE_JSON = json.dumps({
    "metadata": {"title": "Doc Title", "authors": ["A"], "organization": None,
                 "year": None, "doc_type": "report"},
    "summary": "Page 1 summary.",
    "semantic_chunks": [{"chunk_id": "1", "title": "Intro",
                          "content": "Some intro content.", "keywords": [],
                          "section_type": "introduction"}],
    "figures": [],
    "tables": [],
})


class FakeVLMClient:
    """Stands in for app.vlm_client.VLMClient everywhere it's constructed —
    server.py's preflight health check AND structured_pipeline's per-page
    extraction. Never touches the network."""

    def __init__(self, base_url=None, model=None, api_key=None, **kwargs):
        self.base_url = base_url
        self.model = model or "shrew-9b"
        self.api_key = api_key

    def health_check(self, timeout=10):
        return True

    def is_ready(self):
        return True

    def readiness_snapshot(self):
        return {"ready": True, "age_s": 0.0, "ever_ok": True}

    def probe(self, timeout=10, do_inference=None):
        return ("ok", None)

    def chat_completion(self, messages, max_tokens=8192, temperature=0.2,
                         timeout=None, extra_params=None):
        return {"choices": [{"finish_reason": "stop",
                              "message": {"content": GOOD_PAGE_JSON}}]}


@pytest.fixture
def api_client(monkeypatch):
    # TestClient needs an HTTP client backend (httpx). If it can't be
    # constructed in this environment, skip the HTTP-level tests — the
    # response contract is also covered by the _build_response unit tests
    # below, which need no client.
    try:
        from fastapi.testclient import TestClient
    except Exception as e:  # ImportError, or RuntimeError re: missing httpx
        pytest.skip(f"fastapi TestClient unavailable: {e}")

    # Bypass real network calls: server.py's preflight VLM health check and
    # structured_pipeline's per-page model calls both construct VLMClient.
    monkeypatch.setattr("app.server.VLMClient", FakeVLMClient)
    monkeypatch.setattr("app.structured_pipeline.VLMClient", FakeVLMClient)

    # Minimal server globals so the endpoints don't 503 — mirrors what
    # lifespan() sets, without hitting real docling/VLM auto-detect at
    # startup (TestClient() without a `with` block never runs lifespan).
    monkeypatch.setattr(server_module, "_config", ServerConfig(
        vlm_url="http://fake-vlm", vlm_model="shrew-9b",
    ))
    monkeypatch.setattr(server_module, "_figure_converter", None)
    monkeypatch.setattr(server_module, "_shrew_lora_map", None)
    monkeypatch.setattr(server_module, "_shrew_lora_format", "none")
    monkeypatch.setattr(server_module, "_vlm_pool", ThreadPoolExecutor(max_workers=2))
    monkeypatch.setattr(server_module, "_pipeline_gate", threading.Semaphore(3))

    return TestClient(app)


def _upload_png():
    buf = io.BytesIO()
    Image.new("RGB", (400, 500), "white").save(buf, format="PNG")
    buf.seek(0)
    return {"file": ("doc.png", buf, "image/png")}


STAGE3_KEYS = ("metadata", "summary", "semantic_chunks", "tables")
ALWAYS_KEYS = ("markdown", "images", "processing_log")


def test_convert_default_pipeline_mode_routes_through_structured(api_client):
    """Omitting pipeline_mode should route through run_structured_pipeline
    (default is now "structured"), producing the full v2 response shape."""
    resp = api_client.post("/v1/convert", files=_upload_png())
    assert resp.status_code == 200
    body = resp.json()
    for key in (*ALWAYS_KEYS, *STAGE3_KEYS):
        assert key in body, f"missing {key!r} in response: {sorted(body)}"


def test_convert_explicit_structured_mode(api_client):
    resp = api_client.post(
        "/v1/convert", data={"pipeline_mode": "structured"}, files=_upload_png(),
    )
    assert resp.status_code == 200
    body = resp.json()
    for key in (*ALWAYS_KEYS, *STAGE3_KEYS):
        assert key in body


def test_convert_skip_stage3_omits_stage3_keys_and_tables(api_client):
    resp = api_client.post(
        "/v1/convert", data={"skip_stage3": "true"}, files=_upload_png(),
    )
    assert resp.status_code == 200
    body = resp.json()
    for key in ALWAYS_KEYS:
        assert key in body
    for key in STAGE3_KEYS:
        assert key not in body


@pytest.mark.parametrize("endpoint", ["/v1/convert", "/v1/convert/stream"])
def test_empty_answers_have_a_reason_of_their_own_and_are_no_outage(api_client, monkeypatch, endpoint):
    """A caller holds its whole queue when Shrew is away; one strange document must not do that."""
    from app.structured_pipeline import ModelEmptyAnswersError

    def run(*args, **kwargs):
        raise ModelEmptyAnswersError("an empty answer for 2 of 2 pages")
    monkeypatch.setattr(server_module, "run_structured_pipeline", run)
    resp = api_client.post(endpoint, files=_upload_png())
    assert "backend_unavailable" not in resp.text
    if endpoint.endswith("stream"):
        assert "model_empty_answers: an empty answer for 2 of 2 pages" in resp.text
    else:
        assert resp.status_code == 422      # a gateway may turn every 5xx into "cannot be reached"
        assert resp.json() == {"error": "an empty answer for 2 of 2 pages", "detail": "an empty answer for 2 of 2 pages", "reason": "model_empty_answers"}


def test_rasterize_lock_is_shared_between_legacy_and_structured_pipelines():
    """Proves the thread-safety fix: pipeline.py's legacy lock and the
    module-level RASTERIZE_LOCK that structured_pipeline.py wraps
    prepare_pages() with are literally the same lock object."""
    assert pipeline_module._rasterize_lock is rasterizer_module.RASTERIZE_LOCK


# ── response-contract tests (no HTTP client needed) ─────────────────────────


def _fake_result():
    return PipelineResult(
        clean_markdown="# Doc",
        structured_json={
            "metadata": {"title": "T", "type": "report"},
            "summary": "s",
            "semantic_chunks": [{"chunk_id": "p1_c1"}],
            "tables": [{"table_id": "x", "html": "<table></table>"}],
            "images": [],
        },
        processing_log={"total_pages": 1, "total_figures": 0,
                        "total_time_seconds": 0.1},
    )


def test_build_response_includes_tables_when_not_skipping():
    body = _build_response(_fake_result(), skip_stage3=False)
    for key in (*ALWAYS_KEYS, *STAGE3_KEYS):
        assert key in body, f"missing {key!r}"
    assert body["tables"] == [{"table_id": "x", "html": "<table></table>"}]


def test_build_response_skip_stage3_omits_stage3_keys_and_tables():
    body = _build_response(_fake_result(), skip_stage3=True)
    for key in ALWAYS_KEYS:
        assert key in body
    for key in STAGE3_KEYS:
        assert key not in body


# ── raw mode / text-family routing ──────────────────────────────────────────


def _raw_result():
    """What run_structured_pipeline returns with raw=True: flat text, no
    structured_json at all."""
    return PipelineResult(
        clean_markdown="# The Title\n\nAuthors: Ada\n\n## Summary\n\ns",
        structured_json={},
        processing_log={"total_pages": 2, "total_figures": 0,
                        "total_time_seconds": 0.1, "modality": "image",
                        "gates": {"pages": 2, "first_pass_ok": 2}},
    )


def test_build_response_raw_omits_stage3_keys_even_when_not_skipping():
    """raw ran the model but produced no structured_json — the stage-3 keys
    must be absent, not present-and-empty, so a caller can't read 'no model
    output' as 'the model found nothing'."""
    body = _build_response(_raw_result(), skip_stage3=False)
    for key in ALWAYS_KEYS:
        assert key in body
    for key in STAGE3_KEYS:
        assert key not in body, f"{key} should be omitted in raw mode"
    assert body["markdown"].startswith("# The Title")


def test_build_response_surfaces_gate_metrics():
    """§3/§5 health signals have to reach the operator."""
    body = _build_response(_raw_result(), skip_stage3=False)
    assert body["processing_log"]["modality"] == "image"
    assert body["processing_log"]["gates"]["first_pass_ok"] == 2


def test_structured_eligible_classes_cover_every_supported_input():
    """Every class the server accepts must have a modality; otherwise the
    upload silently falls back to the legacy pipeline."""
    from app.server import _STRUCTURED_ELIGIBLE_CLASSES
    assert _STRUCTURED_ELIGIBLE_CLASSES == {
        "pdf", "image", "office", "text", "csv", "spreadsheet",
    }


def test_raw_is_a_recognized_pipeline_mode():
    from app.server import _STRUCTURED_MODES
    assert _STRUCTURED_MODES == {"structured", "raw"}


def _upload_csv():
    import io as _io
    return {"file": ("data.csv", _io.BytesIO(b"name,qty\nbolt,4\n"), "text/csv")}


def test_convert_csv_routes_through_structured_not_legacy(api_client):
    resp = api_client.post("/v1/convert", files=_upload_csv())
    assert resp.status_code == 200
    body = resp.json()
    for key in (*ALWAYS_KEYS, *STAGE3_KEYS):
        assert key in body, f"missing {key!r} in response: {sorted(body)}"
    assert body["processing_log"]["modality"] == "text"


def test_convert_csv_raw_mode_returns_markdown_only(api_client):
    resp = api_client.post(
        "/v1/convert", data={"pipeline_mode": "raw"}, files=_upload_csv(),
    )
    assert resp.status_code == 200
    body = resp.json()
    for key in ALWAYS_KEYS:
        assert key in body
    for key in STAGE3_KEYS:
        assert key not in body
    assert "bolt" in body["markdown"]
    assert body["processing_log"]["modality"] == "deterministic"


# ── built-in viewer UI ──────────────────────────────────────────────────────


def test_ui_page_is_served(api_client):
    resp = api_client.get("/ui")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    body = resp.text
    # The page is self-contained: no external scripts/styles to fetch.
    assert "src=\"http" not in body and "href=\"http" not in body
    # It drives the real endpoints.
    assert "v1/convert/stream" in body


def test_root_redirects_to_ui(api_client):
    resp = api_client.get("/", follow_redirects=False)
    assert resp.status_code in (302, 307)
    assert resp.headers["location"] == "/ui"


def test_convert_format_markdown_returns_text_markdown(api_client):
    """format=markdown returns the structured markdown as a text/markdown body
    — same content the JSON response carries in its "markdown" key."""
    json_body = api_client.post("/v1/convert", files=_upload_png()).json()
    resp = api_client.post(
        "/v1/convert", data={"format": "markdown"}, files=_upload_png(),
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/markdown")
    assert resp.text == json_body["markdown"]


def test_convert_format_rejects_unknown_value(api_client):
    resp = api_client.post(
        "/v1/convert", data={"format": "yaml"}, files=_upload_png(),
    )
    assert resp.status_code == 422


def test_convert_skip_extraction_matches_deprecated_alias(api_client):
    """skip_extraction is the current name; skip_stage3 must keep working as a
    deprecated alias with identical behavior until removed."""
    new = api_client.post(
        "/v1/convert", data={"skip_extraction": "true"}, files=_upload_png(),
    ).json()
    old = api_client.post(
        "/v1/convert", data={"skip_stage3": "true"}, files=_upload_png(),
    ).json()
    assert sorted(new) == sorted(old)
    for key in STAGE3_KEYS:
        assert key not in new


def test_answer_names_server_version_model_and_contract(api_client):
    import app as package
    body = api_client.post("/v1/convert", files=_upload_csv()).json()
    assert body["server_version"] == package.__version__
    assert isinstance(body["model"], str) and body["model"]
    assert "contract" in body
    for key in ("server_version", "model", "contract"):
        assert key not in body["metadata"]          # a caller stores all of metadata


def test_the_version_stands_in_one_place():
    import tomllib
    import app as package
    root = Path(package.__file__).parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text())
    assert "version" not in project["project"]
    assert project["tool"]["setuptools"]["dynamic"]["version"] == {"attr": "app.__version__"}
    assert app.version == package.__version__
