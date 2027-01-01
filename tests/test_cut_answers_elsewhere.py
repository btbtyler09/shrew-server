"""Aborted answers must not become complete answers outside the client fixture."""
import io
import json
import threading
import time
from http.server import ThreadingHTTPServer
from unittest.mock import patch

import pytest
from PIL import Image

from app import doc_summary as ds
from app import fallback as fb
from app import pipeline as pl
from app import second_look, structured
from app.vlm_client import VLMClient
from tests import test_cut_answers as cut_answers
from tests.test_cut_answers import ENDS, model_server  # noqa: F401
from tests.test_lost_pages import (  # noqa: F401
    ROUTES,
    _forget_is_synchronous,
    _post,
    _result,
    _use_model,
)
from tests.test_empty_answers import _pdf, production_contract  # noqa: F401
from tests.test_page_store import server, store  # noqa: F401


ABORT_END = next(name for name, (_, whole) in ENDS.items() if whole == "abort")


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(second_look, "LOOK_S", 0.05)
    monkeypatch.setattr(second_look, "PAUSE_S", 0.1)
    monkeypatch.setattr(second_look, "WAIT_S", 3.0)


def _serve(handler):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    handler.url = f"http://127.0.0.1:{httpd.server_port}"
    return httpd


@pytest.fixture
def cut_server(model_server):
    """Give every question the fixture's cut behavior and a chosen reply."""
    class CutAll(model_server):
        reply = None

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            question = json.loads(body)
            # The original fixture cuts only image questions. This marker is
            # handler-side only; the client still sends its original question.
            if "image_url" not in str(question["messages"]):
                question["messages"].append(
                    {"role": "user", "content": [{"type": "image_url"}]}
                )
                body = json.dumps(question).encode()
            self.rfile = io.BytesIO(body)
            self.headers.replace_header("Content-Length", str(len(body)))
            if self.reply is None:
                super().do_POST()
            else:
                # Only the reply text is parameterized; the fixture keeps the
                # original cutting and finish-reason behavior.
                with patch.object(cut_answers, "_reply", return_value=self.reply):
                    super().do_POST()

    httpd = _serve(CutAll)
    yield CutAll
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def gateway_server(model_server):
    """Make one image question return a gateway status, then delegate the rest."""
    class Gateway(model_server):
        status = 503
        fail_call = 1
        retry_after = None
        seen = 0
        times = []

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            question = json.loads(body)
            is_page = "image_url" in str(question["messages"])
            if is_page:
                with model_server.lock:
                    type(self).seen += 1
                    call = type(self).seen
                    type(self).times.append((call, time.monotonic()))
                    if call == type(self).fail_call:
                        # The base handler counts delegated page questions. Keep
                        # its count aligned when this question is answered here.
                        model_server.asked += 1
                        payload = json.dumps({"error": {"message": "made-up gateway"}}).encode()
                        self.send_response(type(self).status)
                        self.send_header("Content-Type", "application/json")
                        if type(self).retry_after is not None:
                            self.send_header("Retry-After", type(self).retry_after)
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                        return
            self.rfile = io.BytesIO(body)
            self.headers.replace_header("Content-Length", str(len(body)))
            super().do_POST()

    Gateway.seen = 0
    Gateway.times = []
    httpd = _serve(Gateway)
    yield Gateway
    httpd.shutdown()
    httpd.server_close()


def _abort(model_server, cut_server, reply, calls=(1,)):
    model_server.cut = calls
    model_server.end = ABORT_END
    cut_server.reply = reply


def _client(server):
    return VLMClient(server.url, "shrew-test")


def _one_page(tmp_path):
    return _pdf(tmp_path / "made-up.pdf", [[]], footer=False).read_bytes()


def test_fallback_does_not_take_valid_json_from_an_aborted_second_model(
        model_server, cut_server, tmp_path):
    half = json.dumps({"summary": "made-up fallback summary"})
    _abort(model_server, cut_server, half + half)
    image = tmp_path / "made-up-page.png"
    Image.new("RGB", (32, 32), "white").save(image)

    result = fb.extract_page_fallback(
        str(image), None, _client(cut_server),
        output_path=str(tmp_path / "made-up-fallback.png"),
    )

    assert result is None


def test_plain_document_summary_does_not_become_an_aborted_half(
        model_server, cut_server):
    _abort(model_server, cut_server, "A made-up summary with enough words.")

    summary, report = ds.summarize_document("made-up source text.", _client(cut_server))

    assert summary is None
    assert report["status"] == "failed"


def test_blocking_contract_summary_does_not_become_an_aborted_half(
        model_server, cut_server):
    half = json.dumps({"summary": "made-up contract summary"})
    _abort(model_server, cut_server, half + half)

    class Blocking:
        model = "shrew-test"

        def __init__(self, client):
            self.client = client

        def chat_completion(self, *args, **kwargs):
            return self.client.chat_completion(*args, **kwargs)

    summary, report = ds.summarize_via_contract(
        "made-up page summary.", Blocking(_client(cut_server))
    )

    assert summary is None
    assert report["status"] == "failed"


def test_old_pipeline_heading_step_does_not_apply_an_aborted_answer(
        model_server, cut_server):
    original = "# Alpha\n\nalpha body\n\n## Beta\n\nbeta body\n\n### Gamma"
    half = "# Alpha\n# Beta\n# Gamma"
    _abort(model_server, cut_server, half + half)

    fixed = structured.fix_heading_hierarchy(original, vlm_client=_client(cut_server))

    assert fixed == original


def test_old_pipeline_text_step_does_not_store_an_aborted_page_text(
        model_server, cut_server, tmp_path, monkeypatch):
    _abort(model_server, cut_server, "made-up page text" * 2, calls=(1, 2, 3))
    image = tmp_path / "made-up-page.png"
    Image.new("RGB", (32, 32), "white").save(image)
    monkeypatch.setattr(pl.time, "sleep", lambda seconds: None)
    config = pl.PipelineConfig(vlm_url=cut_server.url, vlm_model="shrew-test")

    _, text, _, failed = pl._process_one_page(
        1, image, image, (32, 32), 1, config, None, str(tmp_path / "out")
    )

    assert failed and text == ""
    assert (tmp_path / "out" / "pages" / "page_0001_dirty.md").read_text() == ""


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("status", [502, 503, 504])
def test_gateway_error_page_is_read_again(
        tmp_path, store, server, monkeypatch, gateway_server, route, status):
    gateway_server.status = status
    gateway_server.fail_call = 1
    _use_model(monkeypatch, _client(gateway_server))

    result = _result(_post(server[0], route, _one_page(tmp_path)), route)

    assert result["processing_log"]["failed_pages"] == 0
    assert gateway_server.seen == 2


@pytest.mark.parametrize("route", ROUTES)
def test_retry_after_one_delays_the_second_page_question(
        tmp_path, store, server, monkeypatch, gateway_server, route):
    gateway_server.status = 503
    gateway_server.fail_call = 1
    gateway_server.retry_after = "1"
    _use_model(monkeypatch, _client(gateway_server))

    result = _result(_post(server[0], route, _one_page(tmp_path)), route)

    assert result["processing_log"]["failed_pages"] == 0
    assert len(gateway_server.times) == 2
    first, second = [stamp for _, stamp in gateway_server.times]
    assert second - first >= 1.0
