"""Text in angle brackets is text: a tag in a manual, a type in program code, "<none>"
in a log, an address. Only HTML files and HTML parts of a mail have markup."""
import csv
import json

import pytest

from app import coverage, exact_text, text_extract
from app.structured_pipeline import _check_missing_text, _page_result
from tests.test_cell_pages import _convert
from tests.test_missing_text import TextClient

@pytest.fixture(autouse=True)
def production_contract(monkeypatch):
    monkeypatch.setenv("SHREW_CONTRACT", "v0.6")
    monkeypatch.setenv("SHREW_RASTER_INPROC", "1")


EXAMPLES = {
    "program": 'List<String> names = read("<div class=\'a\'>");\nMap<Integer, List<T>> all;\n<div>\n  <p>one</p>\n</div>',
    "manual": 'Send this:\n\n<tool_call>\n<function=write>\n<parameter=name>\npump-mark.txt\n</parameter>\n</function>\n</tool_call>\n\nThen wait.',
    "sum": "Open the valve if a < b and c > d.\nx<y, y>z",
    "log": "08:00 state=<none> user=<unknown>\n08:01 state=<ready> user=<admin>",
    "xml": '<?xml version="1.0"?>\n<pump id="P-5">\n  <!-- old -->\n  <flow unit="l/s">18.5</flow>\n</pump>',
    "address": "From Ann <ann@example.invalid>\nSee <https://example.invalid/a> &amp; &lt;b&gt;",
    "json": '{"target": "a", "interval": 3600}\n[ARGS]{"url": "b"}',
}


def reply(chunks, tables=()):
    return json.dumps({"metadata": dict.fromkeys(("title", "authors", "organization", "year", "doc_type")), "summary": "S", "figures": [], "tables": list(tables), "semantic_chunks": [
        {"chunk_id": str(n), "title": t, "content": c, "keywords": ["k"], "section_type": "other"}
        for n, (t, c) in enumerate(chunks, 1)]})


class Model(TextClient):
    """Leaves out everything in brackets, as a model does with the signs of its own tokenizer."""
    def chat_completion(self, messages, **kwargs):
        content = messages[-1]["content"]
        text = content if isinstance(content, str) else "".join(c.get("text", "") for c in content)
        self.replies = [reply([(None, coverage.re.sub(r"<[^<>]*>", "", text))])]
        return super().chat_completion(messages, **kwargs)


def shown(markdown):
    return markdown.split("<page 1>\n", 1)[1].rsplit("\n</page", 1)[0]


@pytest.mark.parametrize("ending", [".txt", ".md"])
@pytest.mark.parametrize("name", EXAMPLES)
def test_a_text_file_stays_letter_for_letter(tmp_path, name, ending):
    path = tmp_path / f"a{ending}"
    path.write_text(EXAMPLES[name])
    assert text_extract.extract_text(str(path), "text", str(tmp_path)) == EXAMPLES[name]
    answer = _convert(path, tmp_path, Model(""))
    assert shown(answer["markdown"]) == EXAMPLES[name]
    if name not in ("xml", "sum"):  # with more than half of the text gone, the block is the page
        assert answer["processing_log"]["pages"][0]["status"] != "file_text"


@pytest.mark.parametrize("name", EXAMPLES)
def test_the_plain_part_of_a_mail(tmp_path, name):
    path = tmp_path / "a.eml"
    path.write_text(f"Subject: x\nContent-Type: text/plain\n\n{EXAMPLES[name]}\n")
    assert EXAMPLES[name] in text_extract.extract_text(str(path), "text", str(tmp_path))
    answer = _convert(path, tmp_path, Model(""))["markdown"]
    assert all(line.strip() in answer for line in EXAMPLES[name].split("\n") if coverage.words(line))


@pytest.mark.parametrize("name", EXAMPLES)
def test_the_plain_body_of_an_outlook_mail(name):
    fields = dict.fromkeys(("html", "html_string", "subject", "sender", "to", "cc", "sent_date"), None)
    fields.update(body=EXAMPLES[name], rtf="", rtf_is_html=False, body_unread=False, recipients=[], attachments=[], mails=[])
    assert text_extract._outlook_text(fields) == EXAMPLES[name]
    fields.update(body=None, rtf=EXAMPLES[name])
    assert text_extract._outlook_text(fields) == EXAMPLES[name]


@pytest.mark.parametrize("name", EXAMPLES)
def test_a_cell_of_a_table(tmp_path, name):
    with open(tmp_path / "a.csv", "w", newline="") as f:
        csv.writer(f).writerows([["Tag", "Text"], ["P-5", EXAMPLES[name]]])
    assert text_extract.read_csv(str(tmp_path / "a.csv")).rows[1][1] == EXAMPLES[name]
    answer = _convert(tmp_path / "a.csv", tmp_path, Model(""))
    import html
    assert html.escape(EXAMPLES[name], quote=False) in answer["markdown"]


def test_a_body_that_is_a_whole_html_document_is_converted():
    fields = dict.fromkeys(("html", "html_string", "subject", "sender", "to", "cc", "sent_date"), None)
    fields.update(body="\n<!DOCTYPE html><html><body><p>one <b>two</b></p></body></html>", rtf="", rtf_is_html=False,
                  body_unread=False, recipients=[], attachments=[], mails=[])
    assert text_extract._outlook_text(fields) == "one **two**"


def test_an_unknown_tag_of_an_html_file_loses_its_tag_and_not_its_text(tmp_path):
    path = tmp_path / "a.html"
    path.write_text("<html><body><p>Before</p><tool_call>pump-mark</tool_call><p>&lt;tool_call&gt; is a sign</p></body></html>")
    text = text_extract.extract_text(str(path), "text", str(tmp_path))
    assert "pump-mark" in text and "tool" in text.split("pump-mark")[1]
    assert "tool" in _convert(path, tmp_path, Model(""))["markdown"].split("pump-mark")[1]


def test_the_html_part_of_a_mail_is_html_without_a_guess(tmp_path):
    path = tmp_path / "a.eml"
    path.write_text("Subject: x\nContent-Type: text/html\n\nFlow &gt; 5 &amp; <i>rising</i>\n")
    assert "Flow > 5 & *rising*" in text_extract.extract_text(str(path), "text", str(tmp_path))


def test_a_line_in_brackets_that_the_page_of_a_pdf_or_word_file_lost():
    lines = [{"text": t, "kind": "body"} for t in ("Send this text to the server now:", "<tool_call>", "</tool_call>")]
    page = {"semantic_chunks": [{"title": None, "content": "Send this text to the server now:"}]}
    assert [x["text"] for x in coverage.check_page(lines, page).lines] == ["<tool_call>", "</tool_call>"]
    page["semantic_chunks"][0]["content"] += "\n<tool_call>\n</tool_call>"
    assert coverage.check_page(lines, page).lines == []


def test_the_markup_of_a_table_is_no_text_of_the_page():
    lines = [{"text": t, "kind": "body"} for t in ("The flow of the pump is 18.5 l/s.", "Table 4")]
    page = {"semantic_chunks": [{"title": None, "content": "The flow of the pump is 18.5 l/s."}],
            "tables": [{"caption": None, "html": "<table><tr><td>P-5 &lt;none&gt;</td></tr></table>"}]}
    assert [(x["text"], x["sure"]) for x in coverage.check_page(lines, page).lines] == [("Table 4", True)]
    assert coverage.check_page([lines[0], {"text": "P-5 <none>", "kind": "body"}], page).lines == []


BLOCK = """# Test of the pump

The pump is tested each month.

Storage
-------

Keep spare parts dry.

```
{"target": "a", "interval": 3600}
```

| Tag | Flow |
| --- | --- |
| P-5 | 18.5 |

## Changes

The pump is tested each month. Send proposals."""


def exact(chunks, block=BLOCK, **more):
    data = {**json.loads(reply(chunks)), **more}
    return exact_text.from_file(data, block)


def test_the_text_of_the_file_with_the_titles_of_the_model():
    page = exact([("Test of the pump", "Test of the pump\nThe pump is tested each month."),
                  ("Storage", 'Storage\n\nKeep spare parts dry.\n{\n "target": "a",\n "interval": 3600\n}'),
                  ("Changes", "Changes\nThe pump is tested each month. Send proposals.")], summary="S")
    chunks = page["semantic_chunks"]
    assert [c["title"] for c in chunks] == ["Test of the pump", "Storage", "Changes"]
    assert chunks[0]["content"] == "The pump is tested each month."
    assert chunks[1]["content"] == BLOCK[BLOCK.index("Keep"):BLOCK.index("\n\n## Changes")]
    assert chunks[2]["content"] == "The pump is tested each month. Send proposals."
    assert chunks[0]["keywords"] == ["k"] and page["summary"] == "S"


def test_text_before_the_first_part_does_not_get_its_title():
    chunks = exact([("Changes", "Changes\nThe pump is tested each month. Send proposals.")])["semantic_chunks"]
    assert [c["title"] for c in chunks] == [None, "Changes"]
    assert chunks[0]["content"] == BLOCK[:BLOCK.index("\n\n## Changes")]


def test_a_title_that_stands_at_another_place_is_not_used_twice():
    chunks = exact([("Storage", "Test of the pump\nThe pump is tested each month.\nStorage\nKeep spare parts dry.")])["semantic_chunks"]
    assert [(c["title"], c["content"]) for c in chunks] == [(None, BLOCK)]


@pytest.mark.parametrize("chunks", [
    [("A", "nothing of this stands there")], [(None, "Storage"), (None, "Test of the pump")], [(None, "")],
    [(None, '"interval": 3600'), ("Changes", "Changes")], [(None, "the pump the pump the pump")] * 5,
])
def test_no_line_is_lost_whatever_the_model_writes(chunks):
    found = [line for c in exact(chunks)["semantic_chunks"] for line in ((c["title"] or "") + "\n" + c["content"]).split("\n")]
    for line in BLOCK.split("\n"):
        assert line in found or line.lstrip("# ") in found or line == "-------"


def test_two_pages_are_not_joined_to_one_line(tmp_path):
    lines = [f"valve_{n} = open(pump_{n}, <none>)" for n in range(400)]
    path = tmp_path / "a.txt"
    path.write_text("\n".join(lines))
    answer = _convert(path, tmp_path, Model(""))
    assert len(answer["processing_log"]["pages"]) > 1
    assert [x for x in answer["markdown"].split("\n") if x.startswith("valve")] == lines
    assert [x for c in answer["semantic_chunks"] for x in c["content"].split("\n")] == lines


def test_no_heading_is_put_into_a_block_of_code():
    block = "```\none two three four\nfive six seven eight\n```\nnine ten eleven twelve"
    page = exact([("X", "one two three four"), ("Y", "five six seven eight"), ("Z", "nine ten eleven twelve")], block)
    assert [c["content"] for c in page["semantic_chunks"]] == [block[:block.index("\nnine")], "nine ten eleven twelve"]


def test_a_table_stays_in_the_text_and_is_a_table_too(tmp_path):
    path = tmp_path / "a.md"
    path.write_text(BLOCK)
    table = {"bbox": None, "caption": None, "description": None,
             "html": "<table><tr><th>Tag</th><th>Flow</th></tr><tr><td>P-5</td><td>18.5</td></tr></table>"}
    answer = _convert(path, tmp_path, TextClient(reply([("Test of the pump", BLOCK.split("| Tag")[0]), ("Changes", BLOCK.split("## Changes")[1])], [table])))
    assert "| P-5 | 18.5 |" in answer["markdown"] and "<td>P-5</td>" not in answer["markdown"]
    assert "<td>P-5</td>" in answer["tables"][0]["html"]
