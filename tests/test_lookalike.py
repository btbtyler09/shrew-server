"""Word and PowerPoint: the server has the text of the file, the model reads a picture of it. All numbers are made up."""

import json

import pytest

from app import rasterizer
from app.lookalike import restore
from tests.test_missing_text import BODY, Client, TextClient, _convert, _pdf, _reply, production_contract  # noqa: F401


def lines(*texts, **more):
    return [{"text": t, "kind": "body", **more} for t in texts]


def page(content="", rows=(), **more):
    html = "<table>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"
    return {"semantic_chunks": [{"title": "Parts", "content": content}] if content else [],
            "tables": [{"caption": None, "html": html, "description": None}] if rows else [], "figures": [], **more}


def fixed(source, data, elsewhere=()):
    changes = restore(source, data, set(elsewhere))
    return [(c["old"], c["new"]) for c in changes]


def test_a_number_in_a_table_row_gets_the_spelling_of_the_file():
    data = page(rows=[["47", "CBQl-5088-15", "881.55", "100"], ["48", "ISSB-8755-QB", "881.11", "100"]])
    assert fixed(lines("47 OBQl-5088-15 881.55 100", "48 ISSB-8755-QB 881.11 100"), data) == [("CBQl-5088-15", "OBQl-5088-15")]
    assert "<td>OBQl-5088-15</td><td>881.55</td>" in data["tables"][0]["html"]


def test_two_wrong_numbers_in_one_row():
    data = page(rows=[["Verdana", "QQ5O-0585-IQ", "778.08", "SQ8181I1"]])
    assert fixed(lines("Verdana QQ5O-0585-lQ 778.08 SQ8181l1"), data) == [("QQ5O-0585-IQ", "QQ5O-0585-lQ"), ("SQ8181I1", "SQ8181l1")]


def test_a_number_in_a_sentence_over_two_lines_of_the_file():
    data = page("Order 88 seals of **type S0-05B8**, and close valve VB-8080-111 at 5.85 bar &amp; wait.")
    assert fixed(lines("Order 88 seals of type S0-O5B8, and close", "valve VB-8080-lI1 at 5.85 bar & wait."), data) == [
        ("S0-05B8", "S0-O5B8"), ("VB-8080-111", "VB-8080-lI1")]
    assert data["semantic_chunks"][0]["content"] == "Order 88 seals of **type S0-O5B8**, and close valve VB-8080-lI1 at 5.85 bar &amp; wait."


def test_the_description_and_the_summary_follow_the_table():
    data = page(rows=[["47", "CBQl-5088-15", "881.55"]], summary="Part CBQl-5088-15 is long.")
    data["tables"][0]["description"] = "One part, CBQl-5088-15."
    data["semantic_chunks"] = [{"title": "Parts", "content": "", "keywords": ["pump", "CBQl-5088-15"]}]
    restore(lines("47 OBQl-5088-15 881.55"), data, set())
    assert data["semantic_chunks"][0]["keywords"] == ["pump", "OBQl-5088-15"]
    assert data["summary"] == "Part OBQl-5088-15 is long." and data["tables"][0]["description"] == "One part, OBQl-5088-15."


@pytest.mark.parametrize("source, content, elsewhere", [
    # Another character than a look-alike, another length: perhaps another number.
    (["Close pump P-101A at 5 bar"], "Close pump P-101B at 5 bar", []),
    (["Set 22.4 bar at pump 7"], "Set 22.5 bar at pump 7", []),
    (["Close pump OB-100 at 5 bar"], "Close pump OB-1O at 5 bar", []),
    # Two similar numbers on the page, or the model's number stands elsewhere in the file.
    (["Close pump OB-10 at 5 bar", "Open pump OB-1O at 7 bar"], "Close pump 0B-10 at 5 bar", []),
    (["Close pump OB-10 at 5 bar"], "Close pump OB-1O at 5 bar", ["OB-1O"]),
    # The rest of the line is not the same, or there is too little of it.
    (["Close pump OB-10 at 5 bar"], "Close pump OB-1O at 7 bar", []),
    (["Close pump OB-10 at 5 bar"], "The drawing shows pump OB-1O.", []),
    (["Pump OB-10"], "Pump OB-1O", []),
    # The line is there already: the second one is from a picture.
    (["Close pump OB-10 at 5 bar"], "Close pump OB-10 at 5 bar\n\nClose pump OB-1O at 5 bar", []),
    # One line of the file, two places in the answer.
    (["Close pump OB-10 at 5 bar"], "Close pump OB-1O at 5 bar\n\nClose pump 0B-10 at 5 bar", []),
    # A word is not a number.
    (["The Il part has 5 bar"], "The II part has 5 bar", []),
    (["Set pump OB-10 to 5 bar"], "set pump OB-10 to 5 bar", []),
])
def test_no_change(source, content, elsewhere):
    data = page(content)
    assert fixed(lines(*source), data, elsewhere) == [] and data["semantic_chunks"][0]["content"] == content


def test_a_row_with_a_second_number_that_differs_in_another_character():
    """The second number kept the first one from its spelling: the row was not the same."""
    data = page(rows=[["Arial", "C447-9909-BI", "3I05-0818-Q0", "664.20"], ["Courier", "7713-2204-AA", "9 bar", "12.5"]])
    assert fixed(lines("Arial O447-9909-Bl 3S05-0818-QO 664.20", "Courier 7713-2204-AA 9 bar 12.5"), data) == [
        ("C447-9909-BI", "O447-9909-Bl"), ("3I05-0818-Q0", "3S05-0818-QO")]
    assert "<td>O447-9909-Bl</td><td>3S05-0818-QO</td><td>664.20</td>" in data["tables"][0]["html"]


@pytest.mark.parametrize("source, rows, elsewhere", [
    # A value is never changed, and a short number can be another one.
    (["7 seal 105.8 mm"], [["7", "seal", "105.5", "mm"]], []),
    (["7 pump P-101A 5 bar"], [["7", "pump", "P-101B", "5 bar"]], []),
    # Three characters differ.
    (["7 seal KX41-9907-A 5 bar"], [["7", "seal", "KY52-9907-A", "5 bar"]], []),
    # A similar number stands in the file, or the number of the model does.
    (["7 seal KX41-9907-A 5 bar"], [["7", "seal", "KY41-9907-A", "5 bar"]], ["KZ41-9907-A"]),
    (["7 seal KX41-9907-A 5 bar"], [["7", "seal", "KY41-9907-A", "5 bar"]], ["KY41-9907-A"]),
    # The line can be one of two rows, or the row one of two lines.
    (["7 seal KX41-9907-A 5 bar"], [["7", "seal", "KY41-9907-A", "5 bar"], ["7", "seal", "KW41-9907-A", "5 bar"]], []),
    (["7 seal KX41-9907-A 5 bar", "7 seal KV41-9907-A 5 bar"], [["7", "seal", "KY41-9907-A", "5 bar"]], []),
    # The line stands in the answer already: this row is from a picture.
    (["7 seal KX41-9907-A 5 bar"], [["7", "seal", "KX41-9907-A", "5 bar"], ["7", "seal", "KY41-9907-A", "5 bar"]], []),
    # Amounts, dates and values are never changed: the row can be from the picture of an older table, and the
    # model left out the row of the text.
    (["North station 1,154,067.95 2026-12-24"], [["North", "station", "1,154,061.95", "2026-12-24"]], []),
    (["North station 1154067.95 2026-12-24"], [["North", "station", "1154061.95", "2026-12-24"]], []),
    (["North station 1,154,067.95 2026-12-24"], [["North", "station", "1,154,067.95", "2026-12-21"]], []),
    (["North station 24-Dec-2026 7 bar"], [["North", "station", "21-Dec-2026", "7 bar"]], []),
    (["North station 1154067EUR 7 bar"], [["North", "station", "1154061EUR", "7 bar"]], []),
    (["North station USD1,154,067.95 7 bar"], [["North", "station", "USD1,154,061.95", "7 bar"]], []),
    (["North station 20261224 7 bar"], [["North", "station", "20261221", "7 bar"]], []),
    # Two parts of one table, one read as the other: both numbers stand in the file.
    (["7 seal KX41-9907-A 5 bar", "8 seal KX41-9908-A 6 bar"],
     [["7", "seal", "KX41-9908-A", "5 bar"], ["8", "seal", "KX41-9908-A", "6 bar"]], []),
    (["7 seal KX41-9907-A 5 bar", "8 seal KX41-9918-A 6 bar"],
     [["7", "seal", "KX41-9918-A", "5 bar"], ["8", "seal", "KX41-9907-A", "6 bar"]], []),
    # A sign is left beside the number: the new number would stand next to it.
    (["7 seal KX41-9907-A 5 bar"], [["7", "seal", "KX41-9907-", "5 bar"]], []),
    (["7 seal KX41-9907-A 5 bar"], [["7", "seal", "/KY41-9907-A", "5 bar"]], []),
    # Too little of the row is the same.
    (["seal KX41-9907-A 5.5"], [["ring", "KY41-9907-A", "5.5"]], []),
    (["seal KX41-9907-A"], [["seal", "KY41-9907-A"]], []),
])
def test_no_change_in_a_row(source, rows, elsewhere):
    data = page(rows=rows)
    before = data["tables"][0]["html"]
    assert fixed(lines(*source), data, elsewhere) == [] and data["tables"][0]["html"] == before


def test_a_sentence_is_never_changed_for_another_character():
    data = page("Order 7 seals KY41-9907-A for 5 bar")
    assert fixed(lines("Order 7 seals KX41-9907-A for 5 bar"), data) == []


def test_a_line_that_the_reader_does_not_see_or_that_is_scrambled_changes_nothing():
    for more in ({"kind": "hidden"}, {"kind": "white"}, {"scrambled": True}):
        assert fixed([{**lines("Close pump OB-10 at 5 bar")[0], **more}], page("Close pump OB-1O at 5 bar")) == []


def test_the_text_of_a_picture_is_never_changed():
    data = page("The pump runs.", figures=[{"caption": "Close pump OB-1O at 5 bar", "description": "Close pump OB-1O at 5 bar"}])
    assert fixed(lines("The pump runs.", "Close pump OB-10 at 5 bar"), data) == []
    assert data["figures"][0]["caption"] == data["figures"][0]["description"] == "Close pump OB-1O at 5 bar"


# --- the whole conversion ---------------------------------------------------------------------------------------

ROW = "Close pump OB-10 at 5 bar and wait."


def convert(tmp_path, monkeypatch, name):
    monkeypatch.setattr(rasterizer, "run_libreoffice", lambda to, src, out, **k: _pdf(tmp_path / "out" / "a.pdf", [[*BODY, ROW]]))
    path = tmp_path / name
    _pdf(path, [[*BODY, ROW]]) if name.endswith("pdf") else path.write_bytes(b"x")
    return _convert(path, tmp_path, Client(_reply([*BODY, ROW.replace("10", "1O")])))


@pytest.mark.parametrize("name, switch, changed", [("a.docx", "1", True), ("a.pptx", "1", True), ("a.docx", "0", False), ("a.pdf", "1", False)])
def test_only_office_files_are_corrected_and_the_answer_names_each_change(tmp_path, monkeypatch, name, switch, changed):
    monkeypatch.setenv("SHREW_FIDELITY_CORRECT", switch)
    answer = convert(tmp_path, monkeypatch, name)
    assert (ROW in answer["markdown"]) is changed
    restored = answer["processing_log"].get("fidelity", {}).get("restored", [])
    assert restored == ([{"page": 1, "old": "OB-1O", "new": "OB-10"}] if changed else [])


def test_a_part_read_as_another_part_of_the_table_is_named_and_not_changed(tmp_path, monkeypatch):
    file_rows = ["7 seal KX41-9907-A 5 bar", "8 seal KX41-9908-A 6 bar"]
    monkeypatch.setattr(rasterizer, "run_libreoffice",
                        lambda to, src, out, **k: _pdf(tmp_path / "out" / "a.pdf", [[*BODY, *file_rows]]))
    path = tmp_path / "a.docx"
    path.write_bytes(b"x")
    answer = json.loads(_reply(BODY))
    answer["tables"] = page(rows=[["7", "seal", "KX41-9908-A", "5 bar"], ["8", "seal", "KX41-9908-A", "6 bar"]])["tables"]
    answer["tables"][0].update(table_id="1", description="Seals")
    result = _convert(path, tmp_path, Client(json.dumps(answer)))
    log = result["processing_log"]
    assert not log["fidelity"].get("restored")
    assert "KX41-9908-A</td><td>5 bar" in result["markdown"]
    assert [m["text"] for m in log["missing_text"]] == [file_rows[0]]


def joined(source, data, elsewhere=()):
    from app.lookalike import join_broken_words
    return [(c["old"], c["new"]) for c in join_broken_words(source, data, set(elsewhere))]


def test_a_name_that_the_model_broke_is_one_word_again():
    data = page("Present: Odaly s Fennimore.", rows=[["Report the deviation", "Odaly s Fen nimore", "15 October"]],
                summary="Odaly s Fennimore reports.")
    data["semantic_chunks"][0]["keywords"] = ["Odaly s Fennimore", "deviation"]
    assert joined(lines("Present: Odalys Fennimore.", "Report the deviation Odalys Fennimore 15 October"), data) == [
        ("Odaly s", "Odalys"), ("Fen nimore", "Fennimore")]
    assert data["semantic_chunks"][0]["content"] == "Present: Odalys Fennimore."
    assert "<td>Odalys Fennimore</td>" in data["tables"][0]["html"]
    assert data["summary"] == "Odalys Fennimore reports."
    assert data["semantic_chunks"][0]["keywords"] == ["Odalys Fennimore", "deviation"]


@pytest.mark.parametrize("read, true", [
    ("Log in to the panel, then turn into the hall.", ["Log in to the panel, then turn into the hall."]),   # both stand on the page
    ("Set up the pump.", ["The setup is old.", "Set the pump up."]),                # both pieces are words of the page
    ("Valve PB 1188 is open.", ["Valve PB1188 is open."]),                          # numbers are never joined
    ("Part A b is new.", ["Part Ab1 is new."]),
    ("The Odaly s. Then more.", ["Nothing of this name is here."]),
    ("Use the odaly S type.", ["Use the Odalys type."]),                            # another spelling: not surely the same
])
def test_words_that_are_not_surely_broken_stay(read, true):
    data = page(read)
    assert joined(lines(*true), data) == [] and data["semantic_chunks"][0]["content"] == read


def test_a_page_text_without_spaces_joins_nothing():
    """The text of some PDFs has no spaces. The pieces stand elsewhere in the file or in the answer."""
    data = page("The purchase order is late. Each purchase needs an order.")
    assert joined(lines("Thepurchase order is late. The purchaseorder"), data) == []
    data = page("The purchase order is late.")
    assert joined(lines("The purchaseorder is late."), data, ["purchase", "order"]) == []


def test_two_cells_are_never_joined():
    data = page(rows=[["Odaly", "s"], ["Odaly<br>s", "x"]])
    assert joined(lines("Odalys x"), data) == []


def test_lines_that_a_reader_does_not_see_do_not_count():
    data = page("Odaly s is here.")
    assert joined([{"text": "Odalys", "kind": "hidden"}], data) == []


@pytest.mark.parametrize("name, switch, changed", [("a.docx", "1", True), ("a.pdf", "1", True), ("a.txt", "1", True), ("a.pdf", "0", False)])
def test_the_pipeline_joins_broken_words_and_names_them(tmp_path, monkeypatch, name, switch, changed):
    monkeypatch.setenv("SHREW_FIDELITY_CORRECT", switch)
    text = "Present are Dov Abernethy and Odalys Fennimore."
    monkeypatch.setattr(rasterizer, "run_libreoffice", lambda to, src, out, **k: _pdf(tmp_path / "out" / "a.pdf", [[*BODY, text]]))
    path = tmp_path / name
    if name.endswith("pdf"):
        _pdf(path, [[*BODY, text]])
    else:
        path.write_text("\n".join([*BODY, text]))
    client = TextClient if name.endswith("txt") else Client
    answer = _convert(path, tmp_path, client(_reply([*BODY, text.replace("Odalys", "Odaly s")])))
    assert ("Odalys Fennimore" in answer["markdown"]) is changed
    joined_words = answer["processing_log"].get("fidelity", {}).get("joined", [])
    assert joined_words == ([{"page": 1, "old": "Odaly s", "new": "Odalys"}] if changed else [])
