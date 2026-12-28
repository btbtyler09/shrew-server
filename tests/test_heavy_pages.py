"""One page that needs too much memory or time does not stop its document."""
import hashlib
import os
import re
import signal
import subprocess
import sys
import time
import zlib

import pytest
from PIL import Image

from app import rasterizer


def pdf(path, *pages):
    """pages: (width, height, content, number of 16 MB pictures) in points. "/D Do" in a content: 2 ** 23 letters
    from 23 blocks that each draw the next one two times."""
    objects = [b"<</Type/Catalog/Pages 2 0 R>>", b""]
    picture = zlib.compress(bytes(2400 * 2300 * 3), 9)
    kids = []

    def add(body):
        objects.append(body)
        return len(objects)

    def stream(head, data):
        return b"<<%s/Length %d>>stream\n%s\nendstream" % (head, len(data), data)
    font = add(b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>")
    see_through = add(b"<</Type/ExtGState/ca .5/BM/Multiply>>")
    doubled = add(stream(b"/Type/XObject/Subtype/Form/BBox[0 0 612 792]/Resources<</Font<</F %d 0 R>>>>" % font, b"BT /F 9 Tf (a) Tj ET"))
    for _ in range(23):
        doubled = add(stream(b"/Type/XObject/Subtype/Form/BBox[0 0 612 792]/Resources<</XObject<</D %d 0 R>>>>" % doubled, b"/D Do /D Do"))
    for width, height, content, pictures in pages:
        names = b"".join(b"/P%d %d 0 R" % (i, add(stream(
            b"/Type/XObject/Subtype/Image/Width 2400/Height 2300/BitsPerComponent 8/ColorSpace/DeviceRGB/Filter/FlateDecode", picture)))
            for i in range(pictures)) + b"/D %d 0 R" % doubled
        draw = b"".join(b"q 20 0 0 20 %d 20 cm /P%d Do Q " % (20 * i, i) for i in range(pictures))
        body = add(stream(b"", draw + content))
        kids.append(add(b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 %d %d]/Contents %d 0 R/Resources<</Font<</F %d 0 R>>"
                        b"/ExtGState<</G %d 0 R>>/XObject<<%s>>>>>>" % (width, height, body, font, see_through, names)))
    objects[1] = b"<</Type/Pages/Count %d/Kids[%s]>>" % (len(kids), b" ".join(b"%d 0 R" % k for k in kids))
    out, places = b"%PDF-1.7\n", []
    for number, body in enumerate(objects, 1):
        places.append(len(out))
        out += b"%d 0 obj%s\nendobj\n" % (number, body)
    start = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1) + b"".join(b"%010d 00000 n \n" % p for p in places)
    out += b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, start)
    path.write_bytes(out)
    return str(path)


def words(text):
    return b"BT /F 14 Tf 40 700 Td (%s) Tj ET" % text


NORMAL = (612, 792, words(b"The pump is tested."), 0)
PICTURES = (612, 792, words(b"The valve is closed."), 24)                       # some 380 MB, also as a small picture
LARGE = (2592, 2592, b"/G gs 0 0 2592 2592 re f " * 3 + words(b"Large sheet."), 0)    # 36 million pixels at 200 dpi
SLOW = (612, 792, b"/G gs 1 0 0 rg " + b"0 0 612 792 re f " * 400, 0)


DOUBLED = (612, 792, b"/D Do", 0)


def prints(images):
    return {n: [hashlib.sha256(p.read_bytes()).hexdigest() for p in both] for n, both in images.items()}


def test_a_page_that_cannot_be_drawn_is_named_and_the_others_are_there(tmp_path, monkeypatch):
    good = rasterizer.prepare_pages(pdf(tmp_path / "good.pdf", NORMAL, NORMAL, NORMAL), str(tmp_path / "a"))
    monkeypatch.setenv("SHREW_PAGE_MAX_MB", "250")
    images, total, sizes = rasterizer.prepare_pages(pdf(tmp_path / "b.pdf", NORMAL, PICTURES, NORMAL), str(tmp_path / "b"))
    assert total == 3 and sorted(images) == [1, 3] and sizes[2] == (612, 792)
    assert prints(images) == {n: v for n, v in prints(good[0]).items() if n != 2}
    [note] = images.notes
    assert (note["page"], note["dpi"]) == (2, None)
    assert note["note"] == ("Page 2 could not be drawn: it needs more than 250 MB of memory or 30 s, also at 72 dpi. "
                            "The other pages are not affected.")


def test_a_large_page_is_drawn_smaller_and_named(tmp_path, monkeypatch):
    monkeypatch.setenv("SHREW_PAGE_MAX_MB", "250")
    images, total, _ = rasterizer.prepare_pages(pdf(tmp_path / "b.pdf", NORMAL, LARGE, NORMAL), str(tmp_path / "b"))
    assert sorted(images) == [1, 2, 3]
    [note] = images.notes
    assert note["page"] == 2 and 72 <= note["dpi"] < 200
    with Image.open(images[2][1]) as picture:
        assert abs(picture.width - 36 * note["dpi"]) <= 2
    assert ("Small text on it can be unreadable." in note.get("note", "")) == (note["dpi"] < 100)


def test_a_slow_page_does_not_take_the_time_of_the_others(tmp_path, monkeypatch):
    monkeypatch.setenv("SHREW_PAGE_MAX_S", "1")
    images, total, _ = rasterizer.prepare_pages(pdf(tmp_path / "b.pdf", SLOW, NORMAL), str(tmp_path / "b"))
    assert total == 2 and 2 in images and [note["page"] for note in images.notes] == [1]


def test_a_page_is_not_heavy_because_of_the_pages_before_it(tmp_path, monkeypatch):
    """The process has the limit already in use, but each page alone is normal."""
    monkeypatch.setenv("SHREW_RASTER_TEST_KEEP_MB", "60")            # each drawn page leaves 60 MB behind
    monkeypatch.setenv("SHREW_PAGE_MAX_MB", "250")
    images, _, _ = rasterizer.prepare_pages(pdf(tmp_path / "b.pdf", *[NORMAL] * 6), str(tmp_path / "b"))
    assert sorted(images) == [1, 2, 3, 4, 5, 6] and images.notes == []


def test_a_long_book_with_large_scans_has_no_note(tmp_path, monkeypatch):
    """Together the scans need 2.6 GB, each page only 64 MB."""
    monkeypatch.setenv("SHREW_PAGE_MAX_MB", "300")
    monkeypatch.setenv("SHREW_RASTER_TEST_LOG", str(tmp_path / "drawn"))
    images, _, _ = rasterizer.prepare_pages(pdf(tmp_path / "b.pdf", *[(612, 792, words(b"Scan."), 4)] * 40), str(tmp_path / "b"))
    assert sorted(images) == list(range(1, 41)) and images.notes == []
    assert (tmp_path / "drawn").read_text().split() == [str(n) for n in range(1, 41)]       # each page one time


@pytest.mark.parametrize("mb,s,sentence", [
    ("0", "30", "it needs more than 30 s, also"), ("2048", "0", "it needs more than 2,048 MB of memory, also"),
    ("0", "0", "it needs more memory than the server has, also")])
def test_the_sentence_names_only_the_limits_that_are_set(monkeypatch, mb, s, sentence):
    monkeypatch.setenv("SHREW_PAGE_MAX_MB", mb)
    monkeypatch.setenv("SHREW_PAGE_MAX_S", s)
    monkeypatch.setenv("SHREW_RASTER_MAX_MB", "0")
    assert sentence in rasterizer._not_drawn(3, rasterizer._PageWatch(), 72)["note"]


@pytest.mark.parametrize("place,times", [("4", [1, 1, 1, 2, 1, 1, 1]), ("3.5", [1] * 7), ("1.5", [1] * 7), ("7.5", [1] * 7), ("1", [2] + [1] * 6)])
def test_a_process_that_is_killed_from_outside_loses_no_page(tmp_path, monkeypatch, place, times):
    """The system stops a process when the container has no memory left. The pages before it are drawn once."""
    path = pdf(tmp_path / "b.pdf", *[NORMAL] * 7)
    monkeypatch.setenv("SHREW_RASTER_TEST_KILL", f"{place} {tmp_path / 'killed'}")       # one time
    monkeypatch.setenv("SHREW_RASTER_TEST_LOG", str(tmp_path / "drawn"))
    images, total, _ = rasterizer.prepare_pages(path, str(tmp_path / "b"))
    assert (tmp_path / "killed").exists() and sorted(images) == list(range(1, 8)) and images.notes == []
    drawn = (tmp_path / "drawn").read_text().split()
    assert [drawn.count(str(n)) for n in range(1, 8)] == times


def test_the_drawing_ends_when_the_server_process_is_killed(tmp_path):
    """Else it goes on with the page, and nobody waits for the picture or stops it."""
    path = pdf(tmp_path / "b.pdf", (612, 792, b"/G gs 1 0 0 rg " + b"0 0 612 792 re f " * 20000, 0))
    code = "import sys; from app import rasterizer; rasterizer.prepare_pages(sys.argv[1], sys.argv[2])"
    server = subprocess.Popen([sys.executable, "-c", code, path, str(tmp_path / "out")], env={**os.environ, "SHREW_RASTER_TEST_LOG": str(tmp_path / "log")})
    try:
        _until(lambda: (tmp_path / "log").exists(), 30)
        [drawing] = [pid for pid in _children(server.pid) if b"spawn_main" in _command(pid)]
    finally:
        server.kill()
        server.wait()
    try:
        _until(lambda: b"spawn_main" not in _command(drawing), 8)
    finally:
        if b"spawn_main" in _command(drawing):
            os.kill(drawing, signal.SIGKILL)


def _until(done, seconds):
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end, "it did not end in time"
        time.sleep(0.05)


def _children(pid):
    return [int(p) for p in open(f"/proc/{pid}/task/{pid}/children").read().split()]


def _command(pid):
    try:
        return open(f"/proc/{pid}/cmdline", "rb").read()
    except OSError:
        return b""


def test_the_page_range_and_no_limit(tmp_path, monkeypatch):
    path = pdf(tmp_path / "b.pdf", NORMAL, PICTURES, NORMAL)
    monkeypatch.setenv("SHREW_PAGE_MAX_MB", "250")
    images, total, sizes = rasterizer.prepare_pages(path, str(tmp_path / "a"), page_range=(3, 3))
    assert sorted(images) == [3] and total == 3 and sorted(sizes) == [1, 2, 3] and images.notes == []
    monkeypatch.setenv("SHREW_PAGE_MAX_MB", "0")
    images, _, _ = rasterizer.prepare_pages(path, str(tmp_path / "b"))
    assert sorted(images) == [1, 2, 3] and images.notes == []


def test_a_very_large_sheet_is_named_when_the_size_of_the_picture_lowers_the_dpi(tmp_path):
    images, _, _ = rasterizer.prepare_pages(pdf(tmp_path / "b.pdf", (7200, 720, b"", 0), (3600, 720, b"", 0)), str(tmp_path / "b"))
    assert [(note["page"], note["dpi"]) for note in images.notes] == [(1, 60)]       # 6,000 pixels on 100 inches
    images, _, _ = rasterizer.prepare_pages(str(tmp_path / "b.pdf"), str(tmp_path / "c"), low_dpi=50, high_dpi=60)
    assert images.notes == []                                                           # the caller asked for it


@pytest.mark.parametrize("dpi,sentence", [
    (150, "Page 7 was drawn at 150 dpi, because it needs too much memory or time at 200 dpi."),
    (86, "Page 7 was drawn at 86 dpi, because it needs too much memory or time at 200 dpi. Small text on it can be unreadable."),
    (0, "Page 7 was drawn at less than 1 dpi, because it needs too much memory or time at 200 dpi. Small text on it can be unreadable.")])
def test_the_sentence_for_a_smaller_page(dpi, sentence):
    assert rasterizer.drawn_smaller(7, dpi, 200) == {"page": 7, "dpi": dpi, "note": sentence}


def test_told_messages_cannot_starve_the_deadline(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(rasterizer.time, "monotonic", lambda: clock[0])

    class Pipe:
        def __init__(self):
            self.messages = [("told", ("drawing", 1)), ("told", ("drawing", 2))]
            self.late = ("ok", "late")
            self.calls = 0

        def poll(self, timeout):
            if not self.messages and clock[0] >= 1.1:
                self.messages.append(self.late)
            return bool(self.messages)

        def recv(self):
            self.calls += 1
            clock[0] += 0.6
            return self.messages.pop(0)

    pipe = Pipe()
    assert rasterizer._wait_for_result(pipe, 1, 1.0, rasterizer._PageWatch()) is None
    assert pipe.calls == 2


def test_consecutive_heavy_pages_each_get_a_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("SHREW_PAGE_MAX_MB", "250")
    path = pdf(tmp_path / "heavy.pdf", NORMAL, PICTURES, PICTURES, NORMAL)
    images, total, _ = rasterizer.prepare_pages(path, str(tmp_path / "out"))
    assert total == 4
    assert list(images) == [1, 4]
    assert [note["page"] for note in images.notes] == [2, 3]


# ---- the whole way, with a stand-in for the model

def reply(text):
    import json
    return json.dumps({
        "metadata": {"title": "Plant", "authors": [], "organization": None, "year": None, "doc_type": "report"},
        "summary": "A plant.", "figures": [], "tables": [],
        "semantic_chunks": [{"chunk_id": "1", "title": None, "content": text, "keywords": [], "section_type": "body"}]})


class Client:
    model = "shrew-test"

    def __init__(self):
        self.pages = 0

    def chat_completion(self, messages, extra_params=None, **kwargs):
        if "image_url" not in str(messages):
            raise ConnectionError("only pages are answered here")
        self.pages += 1
        return {"choices": [{"finish_reason": "stop", "message": {"content": reply("The pump is tested.")}}]}


def run(tmp_path, monkeypatch, *pages, **config):
    from app.models import PipelineConfig
    from app.server import _build_response
    from app.structured_pipeline import run_structured_pipeline
    monkeypatch.setenv("SHREW_CONTRACT", "v0.6")
    monkeypatch.setenv("SHREW_PAGE_MAX_MB", "250")
    (tmp_path / "out").mkdir()
    client = Client()
    result = run_structured_pipeline(pdf(tmp_path / "plant.pdf", *pages), str(tmp_path / "out"),
                                     PipelineConfig(**config), client=client)
    return client, _build_response(result, True)


def test_the_text_of_a_page_that_cannot_be_drawn_comes_from_the_file(tmp_path, monkeypatch):
    client, answer = run(tmp_path, monkeypatch, NORMAL, PICTURES, NORMAL)
    log = answer["processing_log"]
    assert client.pages == 2 and "The valve is closed." in answer["markdown"] and answer["markdown"].count("The pump is tested.") == 2
    assert log["fallback_page_numbers"] == [2] and log["failed_page_numbers"] == []
    assert [(note["page"], note["dpi"]) for note in log["page_notes"]] == [(2, None)]


def test_a_document_of_one_page_that_cannot_be_drawn_has_the_text_of_the_file(tmp_path, monkeypatch):
    """The model was asked for no page: that is no outage of its server."""
    client, answer = run(tmp_path, monkeypatch, PICTURES)
    assert client.pages == 0 and "The valve is closed." in answer["markdown"]


def test_a_page_without_picture_and_without_text_is_named_in_the_text_too(tmp_path, monkeypatch):
    _, answer = run(tmp_path, monkeypatch, NORMAL, (612, 792, b"", 24), NORMAL)
    assert answer["processing_log"]["failed_page_numbers"] == [2]
    assert "Page 2 could not be drawn: it needs more than 250 MB" in answer["markdown"]


def test_a_document_without_one_page_that_can_be_drawn_or_read_is_an_error(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="The document was not converted. Page 1 could not be drawn"):
        run(tmp_path, monkeypatch, (612, 792, b"", 24))


def test_a_normal_document_has_no_note(tmp_path, monkeypatch):
    _, answer = run(tmp_path, monkeypatch, NORMAL)
    assert answer["processing_log"]["page_notes"] == []


def test_the_text_comparison_opens_only_the_requested_pages(tmp_path, monkeypatch):
    began = time.monotonic()
    monkeypatch.setenv("SHREW_RASTER_MAX_MB", "1000")
    _, answer = run(tmp_path, monkeypatch, DOUBLED, NORMAL, DOUBLED, page_range=(2, 2))
    assert "The pump is tested." in answer["markdown"] and answer["processing_log"]["page_notes"] == []
    assert answer["processing_log"]["fidelity"]["flagged"] == [] and "not_compared" not in answer["processing_log"]["fidelity"]
    assert time.monotonic() - began < 15


def test_a_comparison_that_was_left_out_is_named(tmp_path, monkeypatch):
    def stopped(*a):
        raise RuntimeError("The text of page 1 needs more than 250 MB of memory or 30 s.")
    monkeypatch.setattr(rasterizer, "extract_pdf_text", stopped)
    _, answer = run(tmp_path, monkeypatch, NORMAL)
    assert "The pump is tested." in answer["markdown"]
    assert answer["processing_log"]["fidelity"]["not_compared"].startswith("The text of this document was not compared")
    assert "flagged" not in answer["processing_log"]["fidelity"]


def test_the_text_comparison_has_the_limits_of_the_drawing(tmp_path, monkeypatch, caplog):
    path = pdf(tmp_path / "b.pdf", NORMAL, DOUBLED)
    monkeypatch.setenv("SHREW_RASTER_MAX_MB", "1000")
    monkeypatch.setenv("SHREW_PAGE_MAX_MB", "250")
    with pytest.raises(RuntimeError, match="page 2 needs more than 250 MB of memory or 30 s"):
        rasterizer.extract_pdf_text(path)
    used = [int(m) for m in re.findall(r"used (\d+) MB", caplog.text)]
    assert len(used) == 1 and used[0] < 900
    monkeypatch.setenv("SHREW_PAGE_MAX_MB", "900")
    monkeypatch.setenv("SHREW_PAGE_MAX_S", "0.2")
    with pytest.raises(RuntimeError, match="page 2 needs more than 900 MB of memory or 0 s"):
        rasterizer.extract_pdf_text(path)
    assert rasterizer.extract_pdf_pages(path, only=[1]) == ["The pump is tested.", ""]


def test_the_old_pipeline_gives_no_document_with_a_page_less(tmp_path, monkeypatch):
    from app import pipeline
    monkeypatch.setattr(pipeline, "prepare_pages", lambda *a, **k: (rasterizer.PageImages(
        {1: ("a", "b")}, [{"page": 2, "dpi": None, "note": "Page 2 could not be drawn."}]), 2, {}))
    from app.models import PipelineConfig
    with pytest.raises(RuntimeError, match="Page 2 could not be drawn"):
        pipeline.run_pipeline(str(tmp_path / "a.pdf"), str(tmp_path), PipelineConfig())
