"""Contract v0.6: the model published as v0.6 (evaluated under SHREW_CONTRACT=r09).

v0.6 behaves exactly like the v0.5 contract (the r09 prompts, decode settings
and gates). The name is new; the behaviour is not. v0.6 is the server default.
r09, v0.5 and v0.4 stay accepted.
"""
import json
import os

import pytest

from app import contract as ct
from app import structured_page as sp
from app.structured_page import DecodePolicy

BEHAVIOUR_FIELDS = ("try1_temp", "try2_temp", "try2_enforce", "seed_policy",
                    "figure_check", "heading_fix")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("SHREW_CONTRACT", "SHREW_CONTRACT_ALIASES"):
        monkeypatch.delenv(k, raising=False)


def test_v06_is_a_known_contract():
    assert "v0.6" in ct.CONTRACTS
    assert ct.validate_contract("v0.6") == "v0.6"
    assert ct.validate_contract(" V0.6 ") == "v0.6"
    assert ct.validate_contract("v0.6.2") == "v0.6"          # release line


@pytest.mark.parametrize("name,expect", [("r09", "v0.6"), ("R09", "v0.6"), ("v0.5", "v0.5"),
                                         ("v0.5.4", "v0.5"), ("v0.4", "v0.4"), ("v0.4.1", "v0.4")])
def test_older_names_stay_accepted(name, expect):
    assert ct.validate_contract(name) == expect


def test_unknown_names_still_refused():
    for bad in ("v0.7", "v06", "0.6", "r10", ""):
        with pytest.raises(ValueError):
            ct.validate_contract(bad)


def test_v06_is_the_default():
    assert ct.DEFAULT_CONTRACT == "v0.6"
    assert ct.default_contract() == "v0.6"
    assert DecodePolicy.from_env().contract == "v0.6"


def test_env_r09_selects_the_v06_behaviour(monkeypatch):
    monkeypatch.setenv("SHREW_CONTRACT", "r09")
    assert ct.default_contract() == "v0.6"
    assert DecodePolicy.from_env().figure_check is True


def test_older_contracts_still_selectable(monkeypatch):
    for name in ("v0.5", "v0.4"):
        monkeypatch.setenv("SHREW_CONTRACT", name)
        assert ct.default_contract() == name
        assert DecodePolicy.from_env().contract == name


def test_is_v05_family():
    assert ct.is_v05("v0.5") and ct.is_v05("v0.6")
    assert not ct.is_v05("v0.4")


def test_v06_policy_equals_r09_policy_field_by_field(monkeypatch):
    """r09 resolves to v0.6; the v0.5 policy differs from it only by its name."""
    p06 = DecodePolicy.from_env("v0.6")
    pr09 = DecodePolicy.from_env("r09")
    p05 = DecodePolicy.from_env("v0.5")
    assert pr09 == p06
    for f in BEHAVIOUR_FIELDS:
        assert getattr(p06, f) == getattr(p05, f), f
    d06, d05 = p06.describe(), p05.describe()
    assert d06.pop("contract") == "v0.6" and d05.pop("contract") == "v0.5"
    assert d06 == d05


def test_v06_prompts_and_schema_equal_r09_v05():
    m05 = sp.build_text_messages("Some text.", "v0.5")
    m06 = sp.build_text_messages("Some text.", "v0.6")
    assert json.dumps(m05, sort_keys=True) == json.dumps(m06, sort_keys=True)
    assert sp.enforcement_params("v0.6") == sp.enforcement_params("v0.5")
    assert sp.enforcement_params("v0.6") != sp.enforcement_params("v0.4")


def test_policy_override_to_v06_gets_v05_family_defaults():
    v4 = DecodePolicy.from_env("v0.4")
    v6 = v4.with_overrides(contract="v0.6")
    assert v6.contract == "v0.6" and v6.figure_check and v6.heading_fix


def test_describe_names_the_v06_contract():
    d = DecodePolicy.from_env("v0.6").describe()
    assert d["contract"] == "v0.6" and d["max_tokens"] == "budget"


def test_health_reports_v06_capacity(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from fastapi.testclient import TestClient
    import app.server as srv
    from app.server import ServerConfig
    from app.vlm_client import VLMClient
    monkeypatch.setenv("SHREW_CONCURRENCY_DIR", str(tmp_path / "leases"))
    monkeypatch.setenv("SHREW_TELEMETRY_DIR", str(tmp_path / "tel"))
    monkeypatch.setenv("SHREW_CONTRACT", "v0.6")
    monkeypatch.setattr(srv, "_config", ServerConfig(
        vlm_url="http://127.0.0.1:9/v1", vlm_model="m", workers=1, pipeline_concurrency=1, vlm_concurrency=4))
    monkeypatch.setattr(srv, "_vlm_pool", ThreadPoolExecutor(max_workers=1))
    monkeypatch.setattr(srv, "_pipeline_gate", threading.Semaphore(1))
    monkeypatch.setattr(VLMClient, "is_ready", lambda self, *a, **k: True)
    body = TestClient(srv.app).get("/health").json()
    assert body["contract"] == "v0.6"
    assert body["capacity"]["contract"] == "v0.6"
    assert "budget_v05" in body and "loop_guard_v05" in body
