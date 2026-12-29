"""A PDF with text of its own: what the model leaves out is found, asked for again,
added or reported. All text is made up."""

import json
import threading

import pytest

from app.models import PipelineConfig
from app.server import _build_response
from app.structured_pipeline import run_structured_pipeline

BODY = [f"Step {n}: turn the wheel {n * 11} to the mark {n * 7} and close the valve." for n in range(1, 25)]
DATE = "The completion date changes from 20 December 2031 to 28 February 2032."


@pytest.fixture(autouse=True)
def production_contract(monkeypatch):
    monkeypatch.setenv("SHREW_CONTRACT", "v0.6")
    monkeypatch.setenv("SHREW_RASTER_INPROC", "1")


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


def test_a_lost_line_is_added_at_the_end_of_its_page_and_named(tmp_path):
    client = Client(_reply(BODY))
    answer = _convert(_pdf(tmp_path / "a.pdf", [[*BODY[:3], DATE, *BODY[3:]]]), tmp_path, client)
    log = answer["processing_log"]
    assert log["missing_text"] == [{"page": 1, "text": DATE, "added": True}]
    assert log["missing_text_lines"] == 1 and log["incomplete_pages"] == [] and log["not_compared_pages"] == []
    assert len(client.seeds) == 1                                   # not asked again for one line
    last = answer["semantic_chunks"][-1]
    assert last["content"] == DATE and last["page"] == 1
    assert DATE in answer["markdown"] and answer["markdown"].count(DATE) == 1
    assert "Example plant page 1" not in answer["markdown"]         # a footer


def test_a_complete_page_changes_nothing(tmp_path):
    log = _convert(_pdf(tmp_path / "a.pdf", [BODY]), tmp_path, Client(_reply(BODY)))["processing_log"]
    assert (log["missing_text"], log["incomplete_pages"], log["not_compared_pages"]) == ([], [], [])


def test_an_incomplete_page_is_asked_for_again_and_the_better_answer_is_used(tmp_path):
    client = Client(_reply(BODY[:4]), _reply(BODY))
    log = _convert(_pdf(tmp_path / "a.pdf", [BODY]), tmp_path, client)["processing_log"]
    assert len(client.seeds) == 2 and client.seeds[0] != client.seeds[1]
    assert log["missing_text"] == [] and log["incomplete_pages"] == []
    assert log["pages"][0]["asked_again"] is True and log["pages"][0]["model_calls"] == 2


@pytest.mark.parametrize("lines, short", [
    (BODY[:4], [1]),                # the words of the other lines are in the answer too: they are named, not added
    ([], [])])                      # all lines are added: the document has the text of the page
def test_a_page_with_a_poor_answer_is_visible_and_named_only_while_it_is_short(tmp_path, lines, short):
    client = Client(_reply(lines))
    answer = _convert(_pdf(tmp_path / "a.pdf", [[*BODY, DATE]]), tmp_path, client)
    log = answer["processing_log"]
    assert len(client.seeds) == 2
    # The model's answer was too short, so the page is no normal page. But the document has its text.
    assert log["fallback_page_numbers"] == [1] and log["pages"][0]["incomplete"] is True
    assert log["incomplete_pages"] == short
    assert log["not_compared_pages"] == [] and log["failed_pages"] == 0
    assert DATE in answer["markdown"]
    named = {m["text"] for m in log["missing_text"]}
    assert all(line in answer["markdown"] or line in named for line in BODY)


def test_a_page_that_stays_short_in_the_document_is_named(tmp_path, monkeypatch):
    turned = [" ".join(reversed(line.split())) for line in BODY]        # doubtful lines: nothing is added
    log = _convert(_pdf(tmp_path / "a.pdf", [BODY]), tmp_path, Client(_reply(turned)))["processing_log"]
    assert not any(m["added"] for m in log["missing_text"])
    assert log["incomplete_pages"] == [1] and log["fallback_page_numbers"] == [1]
    monkeypatch.setenv("SHREW_MISSING_TEXT", "report")                   # the lines are named, not added
    log = _convert(_pdf(tmp_path / "b.pdf", [BODY]), tmp_path, Client(_reply(BODY[:4])))["processing_log"]
    assert log["incomplete_pages"] == [1] and log["fallback_page_numbers"] == [1]


def test_only_the_short_page_of_two_is_named(tmp_path):
    turned = [" ".join(reversed(line.split())) for line in BODY]
    client = Client(_reply([]), _reply(turned), _reply([]), _reply(turned))
    log = _convert(_pdf(tmp_path / "a.pdf", [BODY, BODY]), tmp_path, client)["processing_log"]
    assert {m["page"] for m in log["missing_text"] if m["added"]} == {1}
    assert log["fallback_page_numbers"] == [1, 2] and log["incomplete_pages"] == [2]


def test_a_failed_page_gets_the_text_of_the_pdf(tmp_path):
    answer = _convert(_pdf(tmp_path / "a.pdf", [[*BODY, DATE]]), tmp_path, Client("<td>0</td>" * 3000))
    log = answer["processing_log"]
    assert log["failed_pages"] == 0 and log["fallback_page_numbers"] == [1]
    assert (log["pages"][0]["source"], log["pages"][0]["model_status"]) == ("file_text", "degenerate")
    assert all(line in answer["markdown"] for line in [*BODY, DATE])
    assert answer["images"], "the picture of the failed page stays in the answer"


@pytest.mark.parametrize("lines, mode", [
    (["Wkh vxssolhu gholyhuv wzhoyh sxpsv wr wkh kduerxu. Sdbphqw iroorzv zlwklq wkluwb gdbv."] * 3, 0),
    (BODY, 3)])                                                       # broken letters; hidden text
def test_a_page_without_usable_text_is_not_compared(tmp_path, lines, mode):
    client = Client(_reply(["Clean the tank before the pressure test begins."]))
    log = _convert(_pdf(tmp_path / "a.pdf", [lines], mode), tmp_path, client)["processing_log"]
    assert log["not_compared_pages"] == [1]
    assert log["missing_text"] == [] and log["incomplete_pages"] == [] and len(client.seeds) == 1


def test_the_check_can_be_turned_off(tmp_path, monkeypatch):
    path = _pdf(tmp_path / "a.pdf", [[*BODY, DATE]])
    monkeypatch.setenv("SHREW_MISSING_TEXT", "report")
    answer = _convert(path, tmp_path, Client(_reply(BODY)))
    assert answer["processing_log"]["missing_text"] == [{"page": 1, "text": DATE, "added": False}]
    assert DATE not in answer["markdown"]
    monkeypatch.setenv("SHREW_MISSING_TEXT", "0")
    assert "missing_text" not in _convert(path, tmp_path, Client(_reply(BODY)))["processing_log"]


def test_an_error_in_the_second_call_does_not_cost_the_document(tmp_path, monkeypatch):
    import app.structured_pipeline as sp
    first = sp._process_one_page
    calls = []

    def page(*args, **kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("the model server went away")
        return first(*args, **kwargs)
    monkeypatch.setattr(sp, "_process_one_page", page)
    log = _convert(_pdf(tmp_path / "a.pdf", [BODY]), tmp_path, Client(_reply(BODY[:4])))["processing_log"]
    assert len(calls) == 2
    assert log["incomplete_pages"] == [1] and log["missing_text_lines"] >= 1


def test_an_error_in_the_comparison_does_not_cost_the_document(tmp_path, monkeypatch):
    import app.structured_pipeline as sp

    def broken(*args):
        raise ValueError("bad line")
    monkeypatch.setattr(sp.coverage, "check_page", broken)
    answer = _convert(_pdf(tmp_path / "a.pdf", [BODY]), tmp_path, Client(_reply(BODY)))
    assert answer["processing_log"]["not_compared_pages"] == [1]
    assert BODY[-1] in answer["markdown"]


def test_the_added_line_stands_before_the_next_page(tmp_path):
    second = [f"Pump {n} delivers {n * 13} litres at {n * 17} bar." for n in range(1, 20)]

    class ByPage(Client):
        def chat_completion(self, messages, **kwargs):
            answer = super().chat_completion(messages, **kwargs)
            return answer
    client = ByPage(_reply(BODY), _reply(second))
    answer = _convert(_pdf(tmp_path / "a.pdf", [[*BODY, DATE], second]), tmp_path, client)
    text = answer["markdown"]
    assert text.index(BODY[-1]) < text.index(DATE) < text.index(second[0])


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
    answer = _convert(_pdf(tmp_path / "a.pdf", [[*BODY, DATE], [], []], footer=False), tmp_path, Client(""))
    assert DATE in answer["markdown"] and answer["processing_log"]["fallback_page_numbers"] == [1]


def test_a_page_with_only_a_few_words_counts(tmp_path):
    from app.structured_pipeline import ModelEmptyAnswersError
    with pytest.raises(ModelEmptyAnswersError):
        _convert(_pdf(tmp_path / "a.pdf", [["Annex A"], ["Annex B"]], footer=False), tmp_path, Client(""))


def test_one_page_with_empty_answers_keeps_its_text_and_is_named(tmp_path):
    answer = _convert(_pdf(tmp_path / "a.pdf", [[*BODY, DATE]]), tmp_path, Client(""))
    assert DATE in answer["markdown"] and answer["processing_log"]["fallback_page_numbers"] == [1]


def test_one_good_page_is_enough_to_go_on(tmp_path):
    client = Client(_reply(BODY), "")
    answer = _convert(_pdf(tmp_path / "a.pdf", [BODY, SECOND]), tmp_path, client)
    assert answer["processing_log"]["fallback_page_numbers"] == [2]
    assert SECOND[-1] in answer["markdown"]


def test_the_check_for_empty_answers_does_not_need_the_missing_text_check(tmp_path, monkeypatch):
    from app.structured_pipeline import ModelEmptyAnswersError
    monkeypatch.setenv("SHREW_MISSING_TEXT", "0")
    with pytest.raises(ModelEmptyAnswersError):
        _convert(_pdf(tmp_path / "a.pdf", [BODY, SECOND]), tmp_path, Client(""))


def _text_file(tmp_path, lines):
    path = tmp_path / "notes.md"
    path.write_text("\n".join(lines))
    return path


class TextClient(Client):
    def chat_completion(self, messages, **kwargs):
        with self.lock:
            text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}


@pytest.mark.parametrize("mode", ["add", "report", "0"])
def test_a_lost_line_of_a_text_file_stands_in_its_place(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("SHREW_MISSING_TEXT", mode)
    lines = [*BODY[:3], "## Spare parts", DATE, *BODY[3:]]
    answer = _convert(_text_file(tmp_path, lines), tmp_path, TextClient(_reply(BODY)))
    assert "\n".join(lines) in answer["markdown"]
    assert not answer["processing_log"].get("missing_text")


def test_a_text_block_that_stays_incomplete_gets_the_text_of_the_file(tmp_path):
    client = TextClient(_reply(BODY[:4]))
    answer = _convert(_text_file(tmp_path, BODY), tmp_path, client)
    log = answer["processing_log"]
    assert log["incomplete_pages"] == [] and log["fallback_page_numbers"] == [1]
    assert log["pages"][0]["asked_again"] is True and log["pages"][0]["model_status"] == "incomplete"
    # The file's own text is exact and in order, so it takes the place of the short answer.
    assert "\n".join(BODY) in answer["markdown"] and log["missing_text"] == []


def test_a_text_block_is_asked_for_again_and_the_better_answer_is_used(tmp_path):
    client = TextClient(_reply(BODY[:4]), _reply(BODY))
    log = _convert(_text_file(tmp_path, BODY), tmp_path, client)["processing_log"]
    assert log["incomplete_pages"] == [] and log["missing_text"] == []


def test_labels_of_a_plot_are_listed_and_not_added(tmp_path):
    page = json.loads(_reply(BODY[:12]))
    # The lines 13 to 16 stand at y = 720 - 24 * i of 792 points, so from 0.45 of the height down.
    page["figures"] = [{"figure_id": "1", "caption": "Flow", "description": "A plot.", "bbox": [60, 440, 900, 560]}]
    labels = ["Week 4711", "8155", "20 40 60"]
    path = _pdf(tmp_path / "a.pdf", [[*BODY[:12], *labels, "", "", "", DATE]])
    answer = _convert(path, tmp_path, Client(json.dumps(page)))
    log = answer["processing_log"]
    assert log["missing_text"] == [{"page": 1, "text": DATE, "added": True}]
    assert log["picture_text"] == [{"page": 1, "text": label} for label in labels]
    assert log["picture_text_lines"] == 3 and log["incomplete_pages"] == []
    assert "Week 4711" not in answer["markdown"]


def test_all_labels_of_four_large_drawings_are_listed(monkeypatch):
    from app import structured_pipeline as sp
    labels = [{"page": page, "text": f"P-{page}{n:03}"} for page in range(1, 5) for n in range(300)]
    data = json.loads(_reply(["The pumps are shown in the drawing."]))
    monkeypatch.setattr(sp, "_source_lines", lambda *a: {p: {"scan": False, "picture": False, "lines": []} for p in range(1, 5)})
    monkeypatch.setattr(sp, "_compare", lambda page, data: sp.coverage.PageCheck(True, labels=[x["text"] for x in labels[:300]]))
    pages = [{"page": p, "ok": True, "source": "model", "status": "ok", "data": data} for p in range(1, 5)]
    report, _ = sp._check_missing_text(pages, "a.pdf", "", "pdf")
    assert len(report["picture_text"]) == report["picture_text_lines"] == 1200
    long = [{"page": 1, "text": "x" * 1000}] * 5000
    assert len(sp._first_labels(long)) == 2000 and len(sp._first_labels(labels * 50)) == 20_000


@pytest.mark.parametrize("turn", [0, 90, 180, 270])
def test_the_place_of_a_line_is_where_its_ink_is_on_the_shown_page(tmp_path, turn):
    import numpy as np
    import pypdfium2
    from app.rasterizer import extract_pdf_lines
    path = _pdf(tmp_path / "a.pdf", [["Valve"]], footer=False, turn=turn)
    doc = pypdfium2.PdfDocument(str(path))
    ink = np.argwhere(doc[0].render(scale=2).to_numpy()[..., 0] < 128)
    height, width = doc[0].render(scale=2).to_numpy().shape[:2]
    doc.close()
    y, x = ink.mean(axis=0) / [height, width] * 1000
    x0, y0, x1, y1 = extract_pdf_lines(str(path), [1])[1]["lines"][0]["at"]
    assert abs((x0 + x1) / 2 - x) < 12 and abs((y0 + y1) / 2 - y) < 12


def test_a_word_divided_at_the_end_of_a_line_is_one_word(tmp_path):
    """The PDF text has an invisible hyphen in such a word."""
    from app.rasterizer import clean_line
    assert clean_line("sug\x02gesting that iden\ufffetity map\u00adpings") == "suggesting that identity mappings"
    assert clean_line("  Pump \x00 P-3  ") == "Pump P-3"


def test_a_drawing_that_is_only_a_picture_can_be_found_by_its_number(tmp_path):
    """Two sheets with title lines that differ only in the numbers, so they look like footers."""
    page = json.loads(_reply([])) | {"figures": [
        {"figure_id": "1", "caption": None, "description": "Line drawings of a plant.", "bbox": [0, 0, 1000, 1000]}]}
    path = _pdf(tmp_path / "a.pdf", [["X-105 990011 Example Plant Rev 4", "PMP-101"], ["X-106 990011 Example Plant Rev 5"]], footer=False)
    client = Client(json.dumps(page), json.dumps(page))
    answer = _convert(path, tmp_path, client)
    for text in ("X-105 990011 Example Plant Rev 4", "PMP-101", "X-106 990011 Example Plant Rev 5"):
        assert answer["markdown"].count(text) == 1
    log = answer["processing_log"]
    assert log["incomplete_pages"] == [] and log["picture_text"] == [] and log["missing_text_lines"] == 3


def test_a_drawing_that_the_model_fails_on_can_be_found_by_its_number(tmp_path):
    path = _pdf(tmp_path / "a.pdf", [["X-105 990011 Example Plant Rev 4", "PMP-101"], ["X-106 990011 Example Plant Rev 5"]], footer=False)
    answer = _convert(path, tmp_path, Client("no JSON"))
    for text in ("X-105 990011 Example Plant Rev 4", "PMP-101", "X-106 990011 Example Plant Rev 5"):
        assert answer["markdown"].count(text) == 1
    assert answer["processing_log"]["fallback_page_numbers"] == [1, 2]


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


def test_a_wrong_number_is_named_and_a_tag_in_a_picture_is_not_rewritten(tmp_path):
    text = "A plot of the pumps P-1, P-2, P-3 and P-4 with a flow in m3/h."
    page = json.loads(_reply(["Project 9900112 has a noisy pump P-2 in room 3."])) | {
        "figures": [{"figure_id": "1", "caption": None, "description": text, "bbox": [100, 500, 900, 800]}]}
    path = _pdf(tmp_path / "a.pdf", [["Project 990011 has a noisy pump P-2 in room 3."]], footer=False)
    answer = _convert(path, tmp_path, Client(json.dumps(page)))
    assert answer["images"][0]["description"] == text
    named = {f["token"]: (f["closest"], f["corrected"]) for f in answer["processing_log"]["fidelity"]["flagged"]}
    assert named["9900112"] == ("990011", False) and not any(done for _, done in named.values())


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


# ---- a formula whose characters are stored out of order

# "(2)(1.62)(200)" as a formula editor stores it: one piece of text with steps back to the left.
SCRAMBLED = ") Tj [(200) 3600 (6) 1700 (2.) 2000 (1) 1500 (2)] TJ ("


def test_a_number_from_a_scrambled_formula_is_named_and_not_added(tmp_path):
    path = _pdf(tmp_path / "a.pdf", [[*BODY, SCRAMBLED]])
    answer = _convert(path, tmp_path, Client(_reply(BODY)))
    named = answer["processing_log"]["missing_text"]
    assert named == [{"page": 1, "text": "200 62. 12", "added": False}]      # the pieces stand far apart on the page
    assert named[0]["text"] not in answer["markdown"]


@pytest.mark.parametrize("line", ["20062.12", "1255.64.1", "P-104", "460 V", "Flow 12.5 GPM", "8800412"])
def test_a_lost_number_in_good_order_is_still_added(tmp_path, line):
    path = _pdf(tmp_path / "a.pdf", [[*BODY, line]])
    answer = _convert(path, tmp_path, Client(_reply(BODY)))
    assert answer["processing_log"]["missing_text"] == [{"page": 1, "text": line, "added": True}]
    assert line in answer["markdown"]


@pytest.mark.parametrize("turn", [0, 90, 180, 270])
@pytest.mark.parametrize("matrix", ["1 0 0 1", "0 1 -1 0", "-1 0 0 -1", "0 -1 1 0"])
def test_text_that_is_turned_is_not_scrambled(tmp_path, turn, matrix):
    from app.rasterizer import extract_pdf_lines
    path = _pdf(tmp_path / "a.pdf", [[f") Tj {matrix} 300 400 Tm (E-4410 REV 7"]], footer=False, turn=turn)
    lines = extract_pdf_lines(str(path), [1])[1]["lines"]
    assert [(line["text"], line["scrambled"]) for line in lines] == [("E-4410 REV 7", False)]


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


def test_text_on_a_background_picture_is_compared(tmp_path):
    """A slide with a picture behind its text was taken for a scan: lines that the
    model left out were lost, and only the number of the page was named."""
    answer = _convert(_pdf(tmp_path / "a.pdf", [[*BODY, DATE]], picture="before"), tmp_path, Client(_reply(BODY)))
    assert DATE in answer["markdown"]
    assert answer["processing_log"]["missing_text"] == [{"page": 1, "text": DATE, "added": True}]
    assert answer["processing_log"]["not_compared_pages"] == []


def test_text_behind_a_picture_is_not_trusted(tmp_path):
    """A scan with the text of an old text recognition below the picture."""
    answer = _convert(_pdf(tmp_path / "a.pdf", [[*BODY, DATE]], picture="after"), tmp_path, Client(_reply(BODY)))
    assert DATE not in answer["markdown"]
    assert answer["processing_log"]["not_compared_pages"] == [1]


def test_text_beside_a_large_picture_is_compared(tmp_path):
    """The picture covers the last two lines only. They are not trusted, and the page
    stays in the list of pages that are not (completely) compared."""
    behind = ["Text behind the picture that no reader sees.", "Another line behind the picture of the page."]
    lines = [*SECOND[:9], DATE, *behind]
    log = (answer := _convert(_pdf(tmp_path / "a.pdf", [lines], picture="below", footer=False), tmp_path,
                              Client(_reply(SECOND[:9]))))["processing_log"]
    assert log["missing_text"] == [{"page": 1, "text": DATE, "added": True}]
    assert "behind the picture" not in answer["markdown"]
    assert log["not_compared_pages"] == [1]


def test_a_page_with_a_picture_and_much_text_is_asked_again(tmp_path):
    """The answer has quite different words than the page. With two lines of text that is
    a stamp on a scan; with a page of sentences it is a bad answer."""
    text = [f"The operator of station {n} closes the valve and writes the time into the log." for n in range(1, 13)]
    wrong = ["Quarterly revenue grew across every region during autumn.", "Investors welcomed higher dividends."]
    client = Client(_reply(wrong), _reply(text))
    log = _convert(_pdf(tmp_path / "a.pdf", [text], picture="before"), tmp_path, client)["processing_log"]
    assert len(client.seeds) == 2 and log["missing_text"] == [] and log["incomplete_pages"] == []


STAMP = ["Digitally signed by the engineer of record on 14 March 2031,", "and released for the construction of the valve house."]


def test_a_stamp_on_a_scan_is_not_the_text_of_the_page(tmp_path):
    """A scan with a visible stamp that was added later. When the model fails, the
    page stays a failed page: the stamp must not stand for the page."""
    path = _pdf(tmp_path / "a.pdf", [STAMP, BODY], picture="before", footer=False)
    first = []

    class FailsOnPage1(Client):
        def chat_completion(self, messages, extra_params=None, **kwargs):
            picture = str(messages)
            first.append(picture) if not first and "image_url" in picture else None
            self.replies = [""] if picture == first[0] else [_reply(BODY)]
            return super().chat_completion(messages, extra_params, **kwargs)
    log = _convert(path, tmp_path, FailsOnPage1(""))["processing_log"]
    assert log["failed_page_numbers"] == [1]


def test_a_scan_with_a_stamp_is_not_incomplete(tmp_path):
    client = Client(_reply(BODY))
    answer = _convert(_pdf(tmp_path / "a.pdf", [STAMP], picture="before", footer=False), tmp_path, client)
    assert answer["processing_log"]["incomplete_pages"] == [] and len(client.seeds) == 1
    assert all(line in answer["markdown"] for line in STAMP)        # it is text of the page, so it is added


def test_a_slide_with_a_background_that_lost_half_is_asked_again(tmp_path):
    client = Client(_reply(BODY[:8]), _reply(BODY))
    answer = _convert(_pdf(tmp_path / "a.pdf", [BODY], picture="before"), tmp_path, client)
    assert len(client.seeds) == 2 and BODY[20] in answer["markdown"]


# ── the last look: a step after the comparison loses text ────────────────────

SECOND = "The second page has another text of one line."


@pytest.fixture
def losing_step(monkeypatch):
    from app import structured_pipeline as sp
    whole = sp.assemble_document

    def losing(*args, **kwargs):
        doc = whole(*args, **kwargs)
        chunk = doc["chunks"][0]
        chunk["content"] = "\n".join(line for line in chunk["content"].splitlines() if not line.startswith("Step 7:"))
        return doc
    monkeypatch.setattr(sp, "assemble_document", losing)


def _two_pages(tmp_path):
    pdf = _pdf(tmp_path / "a.pdf", [BODY, [SECOND]])
    return _convert(pdf, tmp_path, Client(_reply(BODY), _reply([SECOND])))


def test_text_that_a_later_step_loses_is_added_at_its_page_and_named(tmp_path, losing_step):
    answer = _two_pages(tmp_path)
    assert answer["processing_log"]["lost_in_document"] == [{"page": 1, "text": BODY[6], "added": True}]
    assert answer["processing_log"]["missing_text"] == []
    text = answer["markdown"]
    assert text.count(BODY[6]) == 1 and text.index(BODY[6]) < text.index(SECOND)


@pytest.mark.parametrize("mode", ["report", "0"])
def test_the_last_look_can_only_report_or_be_off(tmp_path, losing_step, monkeypatch, mode):
    monkeypatch.setenv("SHREW_MISSING_TEXT", mode)
    answer = _two_pages(tmp_path)
    named = [{"page": 1, "text": BODY[6], "added": False}] if mode == "report" else None
    assert answer["processing_log"].get("lost_in_document") == named
    assert BODY[6] not in answer["markdown"]


def test_an_error_in_the_last_look_does_not_cost_the_document(tmp_path, losing_step, monkeypatch):
    from app import last_look
    monkeypatch.setattr(last_look, "lost", lambda *a, **k: 1 / 0)
    answer = _two_pages(tmp_path)
    assert BODY[7] in answer["markdown"] and "lost_in_document" not in answer["processing_log"]


def test_a_document_without_a_loss_has_no_new_field(tmp_path):
    assert "lost_in_document" not in _two_pages(tmp_path)["processing_log"]


def test_a_table_head_that_the_model_leaves_out_on_both_pages_is_named_and_added(tmp_path):
    head, rows = "Component Quantity Resistance", [f"Valve{n} {n * 3} {n * 11}.5" for n in range(1, 17)]
    pdf = _pdf(tmp_path / "a.pdf", [[*BODY[:8], head, *rows[:8]], [head, *rows[8:], *BODY[8:16]]])

    def reply(text, part, box):
        answer = json.loads(_reply(text))
        cells = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row.split()) + "</tr>" for row in part)
        answer["tables"] = [{"html": f"<table>{cells}</table>", "caption": None, "description": "Valves", "bbox": box}]
        return json.dumps(answer)
    client = Client(reply(BODY[:8], rows[:8], [50, 300, 950, 980]), reply(BODY[8:16], rows[8:], [50, 30, 950, 400]))
    answer = _convert(pdf, tmp_path, client)
    assert answer["processing_log"]["missing_text"] == [{"page": n, "text": head, "added": True} for n in (1, 2)]
    assert answer["markdown"].count(head) == 2 and "lost_in_document" not in answer["processing_log"]


def test_a_title_at_the_end_of_a_page_that_the_model_leaves_out_is_named(tmp_path):
    """It stands before a paragraph that is joined over the page break."""
    title, first, second = "Cooling water pumps", "The operator writes the flow of the pump and", "the pressure into the log of the shift."
    pdf = _pdf(tmp_path / "a.pdf", [[*BODY[:12], first, title], [second, *BODY[12:]]])
    client = Client(_reply([*BODY[:12], first]), _reply([second, *BODY[12:]]))
    answer = _convert(pdf, tmp_path, client)
    assert answer["semantic_chunks"][0]["pages"] == [1, 2]              # joined
    assert answer["processing_log"]["missing_text"] == [{"page": 1, "text": title, "added": True}]
    assert answer["markdown"].count(title) == 1


def test_a_title_of_a_scan_that_the_join_drops_is_named_and_not_added(tmp_path):
    def reply(title, content):
        answer = json.loads(_reply([content]))
        answer["semantic_chunks"][0]["title"] = title
        return json.dumps(answer)
    pdf = _pdf(tmp_path / "a.pdf", [[], []], footer=False)
    client = Client(reply("Pumps", "The pump has a flow of"), reply("Fan data", "40 gpm in the test."))
    answer = _convert(pdf, tmp_path, client)
    assert answer["semantic_chunks"][0]["pages"] == [1, 2]
    assert answer["processing_log"]["lost_in_document"] == [{"page": 2, "text": "Fan data", "added": False}]
    assert "Fan data" not in answer["markdown"]


def test_a_changed_number_has_both_readings_in_the_answer(tmp_path):
    own = "The flow of the pump is 1.5 gpm in the test."
    pdf = _pdf(tmp_path / "a.pdf", [[*BODY, own]])
    answer = _convert(pdf, tmp_path, Client(_reply([*BODY, own.replace("1.5", "15")])))
    assert answer["processing_log"]["missing_text"] == [
        {"page": 1, "text": own, "added": False, "numbers": [{"file": "1.5", "answer": "15"}]}]
    assert "15 gpm" in answer["markdown"] and "1.5 gpm" not in answer["markdown"]


@pytest.mark.parametrize("mode, picture", [(3, "before"), (3, "after"), (0, "after")])
def test_the_wrong_numbers_of_an_old_scan_program_are_not_held_against_the_answer(tmp_path, mode, picture):
    """It wrote its text behind the picture, or invisible above it. Nobody checked it."""
    right = [f"Line {n}: the flow of the pump is {n}.5 gpm at -0.{n}5 psi in the test." for n in range(1, 16)]
    old = [line.replace(".5 gpm", "5 gpm").replace("-0.", "0.") for line in right]
    pdf = _pdf(tmp_path / "a.pdf", [old, old], mode=mode, picture=picture)
    log = _convert(pdf, tmp_path, Client(_reply(right)))["processing_log"]
    assert not any("numbers" in entry for entry in log.get("missing_text") or [])


def test_a_page_whose_numbers_cannot_be_compared_is_named(tmp_path):
    """The font has no character for the point. A check that did not run must not look like one that passed."""
    right = [f"Line {n}: the flow of the pump is {n}.5 gpm in the test." for n in range(1, 16)]
    pdf = _pdf(tmp_path / "a.pdf", [[line.replace(".5", "5") for line in right], BODY])
    log = _convert(pdf, tmp_path, Client(_reply(right), _reply(BODY)))["processing_log"]
    assert log["missing_text"] == [] and log["not_compared_pages"] == []
    assert log["numbers_not_compared_pages"] == [1]


def test_the_list_of_pages_without_compared_numbers_is_there_only_when_it_happens(tmp_path):
    log = _convert(_pdf(tmp_path / "a.pdf", [BODY]), tmp_path, Client(_reply(BODY)))["processing_log"]
    assert "numbers_not_compared_pages" not in log


def test_a_table_that_the_model_gives_as_a_picture_keeps_its_rows(tmp_path):
    rows = ["Fitting K each", "Gate valve 0.20", "Check valve 2.00", "Exit to tank 1.00"]
    reply = json.loads(_reply(BODY))
    top = 720 - 24 * len(BODY)
    box = [80, int((792 - top) / 0.792) - 20, 900, int((792 - top + 24 * 3) / 0.792) + 8]
    reply["figures"] = [{"figure_id": "1", "caption": "K-values", "description": "A data table.", "bbox": box}]
    pdf = _pdf(tmp_path / "a.pdf", [[*BODY, *rows]])
    answer = _convert(pdf, tmp_path, Client(json.dumps(reply)))
    assert [(entry["text"], entry["added"]) for entry in answer["processing_log"]["missing_text"]] == [(row, True) for row in rows]
    assert all(row in answer["markdown"] for row in rows) and not answer["processing_log"]["picture_text"]
