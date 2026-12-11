"""vllm_xargs filler ban: the structured_page stage sends
``{"filler_max_run": N}`` (SHREW_FILLER_MAX_RUN, default 3, 0 = off) so a
vLLM server with the shrew filler-ban logits-processor plugin blocks a
(N+1)-th dot in a dot-leader run. The nested dict must reach the request
body as a top-level JSON object on both the first pass and the
(un-enforced) retry.
"""
import json
import sys
from pathlib import Path

import pytest

from app.generation import get_generation_params

HERE = Path(__file__).parent
_ENV = ("SHREW_FILLER_MAX_RUN", "SHREW_TRY1_PP", "SHREW_TRY1_TEMP",
        "SHREW_TRY2_TEMP", "SHREW_SEED_POLICY", "SHREW_TRY2_ENFORCE",
        "SHREW_ABORT_REROLL", "SHREW_RETRY_PP")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in _ENV:
        monkeypatch.delenv(k, raising=False)


def _extra():
    return get_generation_params("shrew-ocr-preview", "structured_page")["extra_params"]


def test_default_env_sends_filler_max_run_3_and_presence_penalty():
    assert _extra() == {"presence_penalty": 0.3,
                        "vllm_xargs": {"filler_max_run": 3}}


def test_filler_max_run_env_override(monkeypatch):
    monkeypatch.setenv("SHREW_FILLER_MAX_RUN", "5")
    assert _extra() == {"presence_penalty": 0.3,
                        "vllm_xargs": {"filler_max_run": 5}}


def test_filler_max_run_zero_omits_vllm_xargs(monkeypatch):
    monkeypatch.setenv("SHREW_FILLER_MAX_RUN", "0")
    extra = _extra()
    assert "vllm_xargs" not in extra
    assert extra == {"presence_penalty": 0.3}


def test_try1_pp_zero_leaves_only_vllm_xargs(monkeypatch):
    monkeypatch.setenv("SHREW_TRY1_PP", "0")
    assert _extra() == {"vllm_xargs": {"filler_max_run": 3}}


def test_unenforced_retry_extra_keeps_vllm_xargs():
    from app.structured_page import DecodePolicy
    retry = DecodePolicy().retry_extra(_extra())   # try2_enforce=False by default
    assert retry["vllm_xargs"] == {"filler_max_run": 3}
    assert "structured_outputs" not in retry and "json_schema" not in retry


def test_captured_first_pass_and_retry_bodies_carry_vllm_xargs(tmp_path):
    sys.path.insert(0, str(HERE))
    import decode_payload_capture as cap
    bodies = cap.capture(str(tmp_path))
    first_raw, retry_raw = bodies["parse_then_retry"]
    for raw in (first_raw, retry_raw):
        body = json.loads(raw)
        assert body["vllm_xargs"] == {"filler_max_run": 3}
        assert isinstance(body["vllm_xargs"], dict)
        # a JSON object at the top level of the body, not a stringified dict
        assert '"vllm_xargs": {"filler_max_run": 3}' in raw
    # every captured structured-page body (all scenarios/rungs) carries it
    for raws in bodies.values():
        for raw in raws:
            assert json.loads(raw)["vllm_xargs"] == {"filler_max_run": 3}
