"""Pages without an answer from the model, blank pages and scans. All text is made up."""

import json
import threading

import pytest
from PIL import Image

from app.models import PipelineConfig
from app.server import _build_response
from app.structured_pipeline import run_structured_pipeline
from tests.faults import in_this_process

BODY = [f"Step {n}: turn the wheel {n * 11} to the mark {n * 7} and close the valve." for n in range(1, 25)]
DATE = "The completion date changes from 20 December 2031 to 28 February 2032."


@pytest.fixture(autouse=True)
def production_contract(monkeypatch):
    monkeypatch.setenv("SHREW_CONTRACT", "v0.6")
    in_this_process(monkeypatch)


def _pdf(path, pages, mode=0, footer=True, turn=0, picture=None):
    """A small PDF with real text: one list of lines for each page. `picture`: a
    picture over the whole page, drawn "before" the text or "after" it, or "below":
    after the text, over the lower 60 % of the page (from the 11th line on)."""
    objects = ["<</Type/Catalog/Pages 2 0 R>>", None, "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    kids = []
    for lines in pages:
        ops = "".join(f"BT /F1 11 Tf {mode} Tr 60 {720 - 24 * i} Td ({t}) Tj ET\n" for i, t in enumerate(lines))
        if footer:
            ops += "BT /F1 8 Tf 60 20 Td (Example plant page 1) Tj ET\n"
        if picture:
            whole = f"q 612 0 0 {490 if picture == 'below' else 792} 0 0 cm BI /W 1 /H 1 /CS /G /BPC 8 /F /AHx ID E0> EI Q\n"
            ops = whole + ops if picture == "before" else ops + whole
        objects.append(f"<</Length {len(ops)}>>stream\n{ops}endstream")
        objects.append(f"<</Type/Page/Parent 2 0 R/Rotate {turn}/MediaBox[0 0 612 792]/Contents {len(objects)} 0 R"
                       "/Resources<</Font<</F1 3 0 R>>>>>>")
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<</Type/Pages/Count {len(kids)}/Kids[{' '.join(kids)}]>>"
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj{body}endobj\n".encode()
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer<</Size {len(objects) + 1}/Root 1 0 R>>\nstartxref\n{start}\n%%EOF".encode()
    path.write_bytes(out)
    return path


def words(items):
    """Lines for form(): each text at its own place (x, y)."""
    return [") Tj " + " ".join(f"1 0 0 1 {x} {y} Tm ({t}) Tj" for x, y, t in items) + " ("]


def _reply(lines):
    return json.dumps({
        "metadata": {"title": "Steps", "authors": [], "organization": None, "year": None, "doc_type": "report"},
        "summary": "Steps for the valve.", "figures": [], "tables": [],
        "semantic_chunks": [{"chunk_id": "1", "title": "Steps", "content": "\n".join(lines), "keywords": [],
                             "section_type": "body"}] if lines else []})


class Client:
    """Gives the replies in turn for page calls; the last one again and again."""
    model = "shrew-test"

    def __init__(self, *replies):
        self.replies, self.seeds, self.lock = list(replies), [], threading.Lock()

    def chat_completion(self, messages, extra_params=None, **kwargs):
        if "image_url" not in str(messages):
            raise ConnectionError("only pages are answered here")
        with self.lock:
            self.seeds.append((extra_params or {}).get("seed"))
            text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}


def _convert(path, tmp_path, client):
    cfg = PipelineConfig(vlm_url="http://unused", vlm_model="shrew-test", vlm_concurrency=1)
    return _build_response(run_structured_pipeline(str(path), str(tmp_path / "out"), cfg, client=client), False)


# ---- the model answers, but with nothing (contract with the callers: this is a fault
# of one document, never "the model server is away")

SECOND = [f"Pump {n} delivers {n * 13} litres at {n * 17} bar." for n in range(1, 20)]


def test_empty_answers_for_every_page_end_the_request(tmp_path):
    from app.structured_pipeline import ModelBackendDownError, ModelEmptyAnswersError
    with pytest.raises(ModelEmptyAnswersError) as e:
        _convert(_pdf(tmp_path / "a.pdf", [BODY, SECOND]), tmp_path, Client(""))
    assert not isinstance(e.value, ModelBackendDownError)
    assert "2 of 2 pages" in str(e.value) and "empty" in str(e.value)
    assert BODY[0] not in str(e.value)                                # no text of the document


def test_empty_answers_for_every_block_of_a_text_file_end_the_request(tmp_path):
    from app.structured_pipeline import ModelEmptyAnswersError
    path = tmp_path / "a.txt"
    path.write_text("\n\n".join(f"Paragraph {n}. " + " ".join(BODY) for n in range(1, 40)))

    class Empty(Client):
        def chat_completion(self, messages, **kwargs):
            return {"choices": [{"finish_reason": "stop", "message": {"content": ""}}]}
    with pytest.raises(ModelEmptyAnswersError):
        _convert(path, tmp_path, Empty(""))


def test_a_file_of_blank_pages_does_not_fail(tmp_path):
    log = _convert(_pdf(tmp_path / "a.pdf", [[], [], []], footer=False), tmp_path, Client(""))["processing_log"]
    assert log["total_pages"] == 3


def test_blank_pages_do_not_count(tmp_path):
    """One page with text and two blank ones: like a document of one page."""
    from app.structured_pipeline import ModelEmptyAnswersError
    with pytest.raises(ModelEmptyAnswersError, match="1 of 1 pages"):
        _convert(_pdf(tmp_path / "a.pdf", [[*BODY, DATE], [], []], footer=False), tmp_path, Client(""))


def test_pages_with_only_a_few_words_are_named(tmp_path):
    """So little ink looks like a blank page, and the reader gets the picture of each page."""
    answer = _convert(_pdf(tmp_path / "a.pdf", [["Annex A"], ["Annex B"]], footer=False), tmp_path, Client(""))
    assert answer["processing_log"]["failed_page_numbers"] == [1, 2] and len(answer["images"]) == 2


def test_one_good_page_is_enough_to_go_on(tmp_path):
    client = Client(_reply(BODY), "")
    answer = _convert(_pdf(tmp_path / "a.pdf", [BODY, SECOND]), tmp_path, client)
    assert answer["processing_log"]["failed_page_numbers"] == [2]
    assert BODY[-1] in answer["markdown"] and SECOND[-1] not in answer["markdown"]


def _text_file(tmp_path, lines):
    path = tmp_path / "notes.md"
    path.write_text("\n".join(lines))
    return path


class TextClient(Client):
    def chat_completion(self, messages, **kwargs):
        with self.lock:
            text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}


def test_a_lost_line_of_a_text_file_stands_in_its_place(tmp_path):
    lines = [*BODY[:3], "## Spare parts", DATE, *BODY[3:]]
    answer = _convert(_text_file(tmp_path, lines), tmp_path, TextClient(_reply(BODY)))
    assert "\n".join(lines) in answer["markdown"]


LONG = ("Figure 3: Flow of the four pumps of the example plant over ten weeks,"
        " measured each Monday at the outlet valve before the start of the shift")


def _figure_page(*chunks, caption="Figure 1: Flow of four pumps"):
    return json.dumps(json.loads(_reply([])) | {
        "figures": [{"figure_id": "1", "caption": caption, "description": "A plot.", "bbox": [100, 500, 900, 800]}],
        "semantic_chunks": [{"chunk_id": str(i), "title": title, "content": content, "keywords": [], "section_type": "body"}
                            for i, (title, content) in enumerate(chunks, 1)]})


NEXT = ["3. Next week", "The crew aligns the pumps.", "The next report comes on 21 March 2031."]


def test_text_after_a_page_that_ends_with_a_figure_caption_is_kept(tmp_path):
    caption = "Figure 1: Flow of four pumps"
    first = _figure_page(("Summary", BODY[0]), (caption, caption))
    path = _pdf(tmp_path / "a.pdf", [[BODY[0], caption], NEXT], footer=False)
    answer = _convert(path, tmp_path, Client(first, _reply(["\n\n".join(NEXT)])))
    page_2 = answer["markdown"].split("<page 2>")[1]
    assert all(line in page_2 for line in NEXT)
    assert answer["markdown"].count(caption) == 1


@pytest.mark.parametrize("title, content, kept", [
    ("Figure 1: Flow of four pumps", "Pump P-3 had the lowest flow in week 6.", ["Pump P-3 had the lowest flow in week 6."]),
    ("Flow", f"Results\n\n{LONG}", ["Results"]),
    ("Figure 1", "Figure 1: Flow of four pumps", []),
])
def test_a_text_part_with_the_caption_of_a_figure_keeps_its_other_text(tmp_path, title, content, kept):
    path = _pdf(tmp_path / "a.pdf", [[BODY[0]]], footer=False)
    caption = LONG if LONG in content else "Figure 1: Flow of four pumps"
    markdown = _convert(path, tmp_path, Client(_figure_page(("Summary", BODY[0]), (title, content), caption=caption)))["markdown"]
    assert all(markdown.count(text) == 1 for text in kept)
    assert markdown.count(caption) == 1 and "](img:1)" in markdown


# ---- a file that has content never gives an empty answer without an error

def _scan(path, blank=False):
    from PIL import Image, ImageDraw
    page = Image.new("RGB", (1240, 1754), "white")
    if not blank:
        for i, line in enumerate(BODY):
            ImageDraw.Draw(page).text((120, 140 + 44 * i), line, fill="black", font_size=26)
    page.save(path)
    return path


@pytest.mark.parametrize("reply", ["", "no JSON"])
def test_a_scan_of_one_page_without_an_answer_is_an_error(tmp_path, reply):
    from app.structured_pipeline import ModelEmptyAnswersError
    with pytest.raises(ModelEmptyAnswersError) as e:
        _convert(_scan(tmp_path / "a.pdf"), tmp_path, Client(reply))
    assert e.value.reason == ("model_empty_answers" if reply == "" else "no_text")


def test_a_blank_scan_is_no_error(tmp_path):
    answer = _convert(_scan(tmp_path / "a.png", blank=True), tmp_path, Client(""))
    assert answer["processing_log"]["total_pages"] == 1


def test_a_picture_without_text_is_no_error(tmp_path):
    page = json.loads(_reply([])) | {"figures": [{"figure_id": "1", "caption": None, "description": "A pump.", "bbox": [0, 0, 1000, 1000]}]}
    assert _convert(_scan(tmp_path / "a.png"), tmp_path, Client(json.dumps(page)))["images"][0]["description"] == "A pump."


def test_a_text_file_with_content_and_no_text_is_an_error(tmp_path):
    from app.structured_pipeline import NoTextError
    page = tmp_path / "a.html"
    page.write_text("<html><body><script>show('Pump P-3 is open')</script></body></html>")
    with pytest.raises(NoTextError, match="no text"):
        _convert(page, tmp_path, Client(_reply(BODY)))
    empty = tmp_path / "b.txt"
    empty.write_text(" \n\n")
    assert _convert(empty, tmp_path, Client(_reply(BODY)))["processing_log"]["total_pages"] == 0


def test_a_scan_of_one_page_without_a_model_server_is_an_outage(tmp_path):
    from app.structured_pipeline import ModelBackendDownError

    class Down(Client):
        def chat_completion(self, *args, **kwargs):
            raise ConnectionError("refused")
    with pytest.raises(ModelBackendDownError):
        _convert(_scan(tmp_path / "a.pdf"), tmp_path, Down(""))


def test_a_page_where_the_model_finds_nothing_to_read_is_no_error(tmp_path):
    """A blank form: a good answer without text. The reader gets the picture of the page."""
    answer = _convert(_scan(tmp_path / "a.pdf"), tmp_path, Client(_reply([])))
    assert "[Page 1: the model found no text on this page]" in answer["markdown"]
    assert len(answer["images"]) == 1 and answer["images"][0]["page"] == 1
    assert answer["processing_log"]["failed_page_numbers"] == []
    assert answer["processing_log"]["pages"][0]["model_status"] == "no_text"


def test_a_title_of_spaces_does_not_hide_the_text(tmp_path):
    from app.structured_pipeline import _stop_without_content
    page = Image.new("L", (1700, 2200), 255)
    page.paste(0, (300, 300, 1400, 1100))
    page.save(tmp_path / "ink.png")
    good = {"page": 1, "ok": True, "status": "ok", "data": {"semantic_chunks": [{"title": " ", "content": "Pump P-101"}]}}
    _stop_without_content([good, {"page": 2, "ok": False, "status": "degenerate"}], {1: str(tmp_path / "ink.png")})


def test_a_scan_with_text_and_empty_answers_for_every_page_is_an_error(tmp_path):
    """The form of the answer decides: nothing at all is an error, a complete
    answer without content says that there is nothing to read. The server cannot
    see from the picture alone whether that is true, so the note stands in the text."""
    from PIL import Image
    from app.structured_pipeline import ModelEmptyAnswersError
    _scan(tmp_path / "a.png")
    page = Image.open(tmp_path / "a.png")
    page.save(tmp_path / "a.pdf", save_all=True, append_images=[page])
    with pytest.raises(ModelEmptyAnswersError):
        _convert(tmp_path / "a.pdf", tmp_path, Client(""))
    answer = _convert(tmp_path / "a.pdf", tmp_path, Client(_reply([])))
    assert answer["markdown"].count("the model found no text on this page") == 2 == len(answer["images"])
