"""What a reader cannot see on the page is not in the answer. All text is made up."""

import json

import pytest

from app.models import PipelineConfig
from app.server import _build_response
from app.structured_pipeline import run_structured_pipeline
from tests.faults import in_this_process

SEEN = ["Valve list of the north station", "The valve ValveStatusOpen_Main is opened by hand.", "Close both valves at the end of the shift."]
HIDDEN = {"cut off": "Bridge costs ninety thousand", "under a white box": "Tunnel costs eighty thousand",
          "invisible": "Harbour costs seventy thousand", "off the page": "Airport costs sixty thousand",
          "a name near to one that is seen": "ValveStatusOpened_Main"}


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setenv("SHREW_CONTRACT", "v0.6")
    in_this_process(monkeypatch)


def _pdf(path, pages=1):
    """The second line that is seen has no text in the file, as in a scan with a wrong text layer."""
    cut, box, unseen, off, name = HIDDEN.values()
    ops = "".join(f"BT /F1 12 Tf 60 {720 - 24 * i} Td ({t}) Tj ET\n" for i, t in enumerate(SEEN) if i != 1)
    ops += (f"q 60 500 20 12 re W n BT /F1 12 Tf 60 502 Td ({cut}) Tj ET Q\n"
            f"BT /F1 12 Tf 60 450 Td ({box}) Tj ET 1 g 50 440 400 30 re f 0 g\n"
            f"BT 3 Tr /F1 12 Tf 60 400 Td ({unseen}) Tj ET BT 3 Tr /F1 12 Tf 60 370 Td (The valve {name} is opened by hand.) Tj ET\n"
            f"BT 0 Tr /F1 12 Tf 900 350 Td ({off}) Tj ET\n")
    kids = " ".join(f"{5 + i} 0 R" for i in range(pages))
    objects = ["<</Type/Catalog/Pages 2 0 R>>", f"<</Type/Pages/Count {pages}/Kids[{kids}]>>",
               "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>", f"<</Length {len(ops)}>>stream\n{ops}endstream",
               *["<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 3 0 R>>>>>>"] * pages]
    out, places = "%PDF-1.4\n", []
    for n, body in enumerate(objects, 1):
        places.append(len(out))
        out += f"{n} 0 obj{body}endobj\n"
    table = "".join(f"{p:010d} 00000 n \n" for p in places)
    path.write_text(f"{out}xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}"
                    f"trailer<</Size {len(objects) + 1}/Root 1 0 R>>\nstartxref\n{len(out)}\n%%EOF")
    return str(path)


class Client:
    """The model: reads what is seen on a page, or fails on the pages after the first."""
    model = "shrew-test"

    def __init__(self, read, failing=False):
        self.read, self.failing, self.asked = read, failing, 0

    def chat_completion(self, messages, extra_params=None, **kwargs):
        if "image_url" not in str(messages):
            raise ConnectionError("only pages are answered here")
        self.asked += 1
        text = "no JSON" if self.failing and self.asked > 1 else json.dumps({
            "metadata": {"title": None, "authors": [], "organization": None, "year": None, "doc_type": "report"},
            "summary": "A valve list.", "figures": [], "tables": [],
            "semantic_chunks": [{"chunk_id": "1", "title": None, "content": "\n".join(self.read), "keywords": [], "section_type": "body"}]})
        return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}


def _answer(tmp_path, client, pages=1, **config):
    out = str(tmp_path / "out")
    result = run_structured_pipeline(_pdf(tmp_path / "list.pdf", pages), out, PipelineConfig(vlm_concurrency=1, **config), client=client)
    return json.loads(json.dumps(_build_response(result, False)))


@pytest.mark.parametrize("read", [SEEN, SEEN[:1]], ids=["the model reads all", "the model leaves out lines"])
def test_hidden_text_is_nowhere_in_the_answer(tmp_path, read):
    answer = json.dumps(_answer(tmp_path, Client(read)))
    assert read[0] in answer
    assert {kind: text for kind, text in HIDDEN.items() if text in answer} == {}


def test_a_name_that_the_model_read_is_not_changed(tmp_path):
    assert SEEN[1] in _answer(tmp_path, Client(SEEN))["markdown"]


def test_a_page_that_failed_is_named_and_has_no_text(tmp_path):
    answer = _answer(tmp_path, Client(SEEN[:1], failing=True), pages=2)
    assert answer["processing_log"]["failed_page_numbers"] == [2]
    assert SEEN[2] not in json.dumps(answer)
