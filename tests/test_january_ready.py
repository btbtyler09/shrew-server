"""Readiness with an automatically discovered or shared model name."""
import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

import app.server as srv
from app import vlm_client as vc
from app.vlm_client import VLMClient


@pytest.fixture(autouse=True)
def _clean_readiness(monkeypatch):
    vc._readiness.clear()
    vc.reset_transport()
    srv._ready_asked.clear()
    monkeypatch.setattr(srv, "_model_name_asked", None, raising=False)
    monkeypatch.setattr(srv, "_config", srv.ServerConfig(
        vlm_url="http://model.invalid", vlm_model=""))
    monkeypatch.setattr(srv, "_served_max_model_len", None)
    yield
    vc._readiness.clear()
    vc.reset_transport()
    srv._ready_asked.clear()


@pytest.fixture
def _health_without_disk(monkeypatch):
    async def no_concurrency():
        return {}

    async def no_folder(name, read, nothing):
        return nothing, True

    monkeypatch.setattr(srv, "_concurrency_health", no_concurrency)
    monkeypatch.setattr(srv, "_from_folder", no_folder)
    monkeypatch.setattr(srv, "_fallback_health", lambda: {})
    monkeypatch.setattr(srv, "empty_200_streak", lambda: 0)
    monkeypatch.setattr(srv, "check_output_budget", lambda served: {"ok": True})


class _Response:
    status_code = 200

    def __init__(self, models):
        self.models = models

    def raise_for_status(self):
        pass

    def json(self):
        return {"data": self.models}


def _health():
    response = asyncio.run(srv.health())
    if hasattr(response, "body"):
        return response.status_code, json.loads(response.body)
    return 200, response


def test_health_does_not_accept_an_empty_model_name(monkeypatch, _health_without_disk):
    monkeypatch.setattr(srv.requests, "get", lambda *a, **k: _Response([]))
    status, body = _health()
    assert status != 200
    assert body["status"] != "ok"
    assert "vlm" in body["unavailable"]


def test_health_does_not_use_a_warm_empty_name_when_server_is_down(monkeypatch, _health_without_disk):
    key = vc._readiness_key(srv._config.vlm_url, "")
    VLMClient._mark_readiness(key, True)

    def down(*args, **kwargs):
        raise vc.requests.exceptions.ConnectionError("no answer")

    monkeypatch.setattr(srv.requests, "get", down)
    status, body = _health()
    assert status != 200
    assert body["status"] != "ok"
    assert "vlm" in body["unavailable"]


def test_health_discovers_the_model_name(monkeypatch, _health_without_disk):
    models = [{"id": "found-model", "max_model_len": 32000}]
    monkeypatch.setattr(srv.requests, "get", lambda *a, **k: _Response(models))
    status, body = _health()
    assert status == 200
    assert srv._config.vlm_model == "found-model"
    assert body["vlm_readiness"]["ready"] is True


def test_concurrent_model_name_questions_share_one_pool_slot(monkeypatch):
    pool = ThreadPoolExecutor(max_workers=4)
    monkeypatch.setattr(srv, "_ready_pool", pool)
    entered = threading.Event()
    release = threading.Event()
    calls = []
    lock = threading.Lock()

    def ask():
        with lock:
            calls.append(1)
        entered.set()
        release.wait(5)
        srv._config.vlm_model = "shared-model"
        return True

    monkeypatch.setattr(srv, "_ask_for_model", ask)

    class ReadyClient:
        base_url = "http://ready.invalid"
        model = "ready-model"

        def is_ready(self):
            return True

        def readiness_snapshot(self):
            return {"ever_ok": False}

    async def run():
        tasks = [asyncio.create_task(srv._model_name()) for _ in range(8)]
        for _ in range(200):
            if entered.is_set():
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        during = len(calls)
        ready = await srv._is_ready(ReadyClient(), 0.2)
        release.set()
        await asyncio.gather(*tasks)
        return during, len(calls), ready

    try:
        with pool:
            during, after, ready = asyncio.run(run())
    finally:
        release.set()
    assert during == 1
    assert after == 1
    assert ready is True


def test_shared_readiness_names_the_missing_model_for_every_caller(monkeypatch):
    class MissingClient:
        base_url = "http://missing.invalid"
        model = "missing-model"

        def __init__(self):
            self.not_served = False

        def is_ready(self):
            self.not_served = True
            time.sleep(0.05)
            return False

        def readiness_snapshot(self):
            return {"ever_ok": False}

    async def run():
        clients = [MissingClient(), MissingClient()]
        await asyncio.gather(*(srv._is_ready(client) for client in clients))
        return [srv._why_not_ready(client) for client in clients]

    messages = asyncio.run(run())
    assert all("does not have the model missing-model" in message for message in messages)


def test_a_soft_failure_keeps_the_server_down_sentence(monkeypatch):
    class DownClient:
        base_url = "http://down.invalid"
        model = "down-model"
        not_served = False

    assert srv._why_not_ready(DownClient()) == srv.MODEL_SERVER_DOWN
