"""A long document goes on after a break: finished pages are kept in RAM for the next try."""

import json
import os
import threading
import time

import pytest
from PIL import Image

from app import page_store
from app.models import PipelineConfig
from app.progress import ProgressReporter
from app.server import _build_response
from app.structured_pipeline import NoTextError, run_structured_pipeline
from tests.test_empty_answers import BODY, _pdf, _reply, production_contract  # noqa: F401


@pytest.fixture
def store(tmp_path, monkeypatch):
    folder = tmp_path / "ram"
    folder.mkdir()
    monkeypatch.setattr(page_store, "_root", lambda: str(folder))
    monkeypatch.setattr(page_store.shutil, "disk_usage", lambda path: (4 * 2 ** 30, 0, 4 * 2 ** 30))   # not the disk of the test machine
    monkeypatch.delenv("SHREW_KEEP_PAGES_HOURS", raising=False)
    monkeypatch.delenv("SHREW_KEEP_PAGES_MB", raising=False)
    return folder / "pages"


def answer(text, reason="stop"):
    return {"choices": [{"finish_reason": reason, "message": {"content": text}}]}


class Model:
    """Reads a page by its picture. ``stop`` ends the document after so many pages."""
    model, base_url = "shrew-test", None

    def __init__(self, stop=None, progress=None):
        self.stop, self.progress, self.pages, self.lock = stop, progress, 0, threading.Lock()

    def chat_completion(self, messages, extra_params=None, **kwargs):
        if "image_url" not in str(messages):
            raise ConnectionError("only pages are answered here")
        with self.lock:
            if self.stop is not None and self.pages >= self.stop:
                self.progress.cancel()
                raise ConnectionError("the client left")
            self.pages += 1
        return answer(_reply(BODY))


PAGES = [[f"Sheet {n} of the plant."] + BODY for n in range(1, 7)]


def convert(path, tmp_path, model, progress=None, **options):
    cfg = PipelineConfig(vlm_url="http://unused", vlm_model="shrew-test", vlm_concurrency=1, **options)
    return run_structured_pipeline(str(path), str(tmp_path / f"out{time.monotonic_ns()}"), cfg, client=model, progress=progress)


def broken(path, tmp_path, pages):
    progress = ProgressReporter()
    with pytest.raises(Exception):
        convert(path, tmp_path, Model(pages, progress), progress)


def without_times(value):
    if isinstance(value, dict):
        return {k: without_times(v) for k, v in value.items() if "seconds" not in k and not k.endswith("_ms")}
    return [without_times(v) for v in value] if isinstance(value, list) else value


def body(result):
    return json.dumps(without_times(_build_response(result, False)), sort_keys=True)


def test_the_next_try_asks_only_for_the_pages_that_are_left(tmp_path, store):
    path = _pdf(tmp_path / "a.pdf", PAGES)
    broken(path, tmp_path, 4)
    assert len(list(store.glob("*.json"))) == 4
    model = Model()
    second = body(convert(path, tmp_path, model))
    assert model.pages == 2
    for f in store.glob("*"):
        f.unlink()
    model = Model()
    assert body(convert(path, tmp_path, model)) == second and model.pages == 6


def test_the_pages_go_away_when_the_answer_is_delivered(tmp_path, store):
    path = _pdf(tmp_path / "a.pdf", PAGES[:2])
    result = convert(path, tmp_path, Model())
    assert len(result.kept_pages) == 2 == len(list(store.glob("*.json")))
    page_store.forget(result.kept_pages)
    page_store.forget(result.kept_pages)                    # another request has done it: no error
    assert not list(store.glob("*"))


def test_another_model_or_setting_or_version_does_not_get_the_page(tmp_path, store, monkeypatch):
    path = _pdf(tmp_path / "a.pdf", PAGES[:1])
    convert(path, tmp_path, Model())
    other = Model()
    other.model = "shrew-other"
    convert(path, tmp_path, other)
    assert other.pages == 1
    monkeypatch.setenv("SHREW_TRY1_TEMP", "0.1")
    model = Model()
    convert(path, tmp_path, model)
    assert model.pages == 1
    monkeypatch.delenv("SHREW_TRY1_TEMP")
    monkeypatch.setattr(page_store, "__version__", "9.9")
    model = Model()
    convert(path, tmp_path, model)
    assert model.pages == 1


def test_a_page_that_failed_is_not_kept(tmp_path, store):
    class Bad(Model):
        def chat_completion(self, *args, **kwargs):
            return answer("no answer")
    with pytest.raises(NoTextError):
        convert(_pdf(tmp_path / "a.pdf", [BODY]), tmp_path, Bad())
    assert not list(store.glob("*.json"))


def test_two_requests_for_the_same_file_both_get_a_whole_answer(tmp_path, store):
    path, results = _pdf(tmp_path / "a.pdf", PAGES), []

    def one():
        result = convert(path, tmp_path, Model())
        page_store.forget(result.kept_pages)
        results.append(body(result))
    threads = [threading.Thread(target=one) for _ in range(3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(results) == 3 and len(set(results)) == 1


def test_old_pages_and_the_oldest_above_the_limit_go(store, monkeypatch):
    page = {"ok": True, "data": {"text": "x" * 300_000}}
    for n in range(3):
        page_store.keep(f"k{n}", page)
        os.utime(store / f"k{n}.json", (time.time() - 100 + n,) * 2)
    monkeypatch.setenv("SHREW_KEEP_PAGES_MB", "1")
    page_store.keep("k3", page)
    assert sorted(f.stem for f in store.glob("*.json")) == ["k1", "k2", "k3"]
    os.utime(store / "k1.json", (time.time() - 7 * 3600,) * 2)
    assert page_store.find("k1") is None and page_store.find("k2") == page
    page_store.sweep()
    assert sorted(f.stem for f in store.glob("*.json")) == ["k2", "k3"]


def test_a_full_folder_or_a_broken_page_costs_nothing(tmp_path, store, monkeypatch):
    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")
    path = _pdf(tmp_path / "a.pdf", PAGES[:2])
    with monkeypatch.context() as m:
        m.setattr(page_store.os, "replace", full)
        convert(path, tmp_path, Model())
    assert not list(store.glob("*"))
    convert(path, tmp_path, Model())
    for f in store.glob("*.json"):
        f.write_text("{")
    model = Model()
    convert(path, tmp_path, model)
    assert model.pages == 2


def test_little_free_room_keeps_nothing_and_frees_the_rest(store, monkeypatch):
    page_store.keep("a", {"ok": True})
    monkeypatch.setattr(page_store.shutil, "disk_usage", lambda p: (1000, 950, 50))
    page_store.keep("b", {"ok": True})
    assert not list(store.glob("*"))


def test_it_can_be_off_and_is_private(tmp_path, store, monkeypatch):
    page_store.keep("a", {"ok": True})
    assert store.stat().st_mode & 0o77 == 0 and (store / "a.json").stat().st_mode & 0o77 == 0
    monkeypatch.setenv("SHREW_KEEP_PAGES_HOURS", "0")
    assert page_store.find("a") is None
    page_store.keep("b", {"ok": True})
    assert not (store / "b.json").exists()


def test_nothing_is_kept_outside_of_ram(monkeypatch):
    monkeypatch.setattr(page_store._scratch, "status", lambda: {"dir": "/tmp", "in_memory": False})
    assert page_store._root() is None


@pytest.fixture
def server(store, monkeypatch):
    from fastapi.testclient import TestClient
    from app import server as srv
    model = Model()
    monkeypatch.setattr(srv, "_is_ready", _ready)
    monkeypatch.setattr("app.structured_pipeline.VLMClient", lambda *a, **k: model)
    monkeypatch.setattr(srv, "_config", srv.ServerConfig(vlm_url="http://unused", vlm_model="shrew-test", vlm_concurrency=1))
    monkeypatch.setattr(srv, "_pipeline_gate", threading.Semaphore(3))
    return TestClient(srv.app), model


async def _ready(*args, **kwargs):
    return True


def _wait_until_empty(folder):
    for _ in range(50):
        if not list(folder.glob("*.json")):
            return True
        time.sleep(0.1)


@pytest.mark.parametrize("path", ["/v1/convert", "/v1/convert/stream"])
def test_the_server_uses_kept_pages_and_forgets_them_after_the_delivery(tmp_path, store, server, monkeypatch, path):
    client, model = server
    monkeypatch.setattr(page_store, "forget", lambda names, real=page_store.forget: seen.append(len(names)) or real(names))
    seen = []
    file = {"file": ("a.pdf", _pdf(tmp_path / "a.pdf", PAGES).read_bytes())}
    reply = client.post(path, files=file)
    assert reply.status_code == 200, reply.text
    assert "Step 24" in reply.text and model.pages == 6
    assert _wait_until_empty(store) and seen == [6]
    if path.endswith("stream"):
        counts = [(e["pages_done"], e["total_pages"]) for line in reply.text.splitlines() if line.startswith("data:")
                  for e in [json.loads(line[5:])] if "pages_done" in e]
        assert counts == [(n, 6) for n in range(7)]


def test_a_text_file_goes_on_too(tmp_path, store):
    path = tmp_path / "a.txt"
    path.write_text("\n\n".join(f"Part {n}. " + "The pump runs with clean water. " * 60 for n in range(12)))

    class Text(Model):
        def chat_completion(self, messages, extra_params=None, **kwargs):
            with self.lock:
                self.pages += 1
            return answer(_reply(["Part"]))
    first, second = Text(), Text()
    convert(path, tmp_path, first)
    convert(path, tmp_path, second)
    assert first.pages > 2 and second.pages < first.pages


@pytest.mark.parametrize("kind", ["pdf", "txt", "csv", "xlsx"])
def test_each_kind_of_file_leaves_nothing_after_the_delivery(tmp_path, store, kind):
    from openpyxl import Workbook
    path = tmp_path / f"a.{kind}"
    if kind == "pdf":
        _pdf(path, PAGES[:2])
    elif kind == "xlsx":
        book = Workbook()
        for row in (["Item", "Flow"], ["P-101", 40], ["P-102", 55]):
            book.active.append(row)
        book.save(path)
    else:
        path.write_text("Item,Flow\nP-101,40\nP-102,55\n")

    class Any(Model):
        def chat_completion(self, messages, extra_params=None, **kwargs):
            self.pages += 1
            return answer(_reply(BODY))
    model = Any()
    page_store.forget(convert(path, tmp_path, model).kept_pages)
    assert model.pages and not list(store.glob("*"))


def test_only_one_place_stores_pages():
    """A new kind of call must go through _kept_or_asked, which gives each name to the clean-up."""
    from pathlib import Path
    from app import structured_pipeline as sp
    uses = [(p.name, line.strip()) for p in Path(page_store.__file__).parent.glob("*.py")
            for line in p.read_text().splitlines() if "page_store.keep(" in line]
    assert uses == [("structured_pipeline.py", "if page_store.keep(name, answer):")]
    asked = []
    answer = {"ok": True, "data": {}, "status": "ok", "error": None, "attempts": 1, "raw_len": 2}
    keep, page_store.keep = page_store.keep, lambda name, page: asked.append(name) or name is not None
    try:
        names = []
        sp._kept_or_asked(1, "a", lambda: answer, None, None, names)
        sp._kept_or_asked(1, "b", lambda: answer, None, None, None)     # nobody would delete it
    finally:
        page_store.keep = keep
    assert asked == ["a", None] and names == [("a", False)]


def test_half_written_files_go_away(store):
    store.mkdir()
    old, new = store / "x.1-1.part", store / "y.1-1.part"
    for path, age in ((old, 700), (new, 30)):
        path.write_text("{")
        os.utime(path, (time.time() - age, time.time() - age))
    page_store.sweep()
    assert not old.exists() and new.exists()
