"""What starts a part of its own at the top of a page, and is not glued to the page before."""
import pytest

from app import assembly


@pytest.mark.parametrize("start,own", [
    ("4.2 In service", True), ("4.2 In service inspection", True), ("4.2 No load test", True), ("4.2 To be checked", True),
    ("4.2 ÜBERSICHT", True), ("4.2 Übersicht", True), ("4.2 ÖL PUMPE", True), ("3. Äußere Teile", True), ("4.2 ОБЗОР", True), ("4.2 Éclairage", True),
    ("5. ÖL PUMPE", True), ("4.2 INSTALLATION", True), ("4.2 Übertragung der Daten", True),
    # Values stay in their sentence.
    ("4.2 In", False), ("4.2 In wide", False), ("4.2 In per side", False), ("4.2 In and more", False), ("4.2 in service", False), ("4.2 Hz signal", False),
    ("4.2 Pa pressure drop", False), ("4.2 Nm torque", False), ("4.2 Kg load", False), ("4.2 Ω at the end", False), ("4.2 µm layer", False),
    ("4.2 ΩM", False), ("4.2 MΩ", False), ("4.2 kΩ resistor", False), ("4.2 ÅNGSTRÖM", False), ("12 bolts are needed", False)])
def test_a_number_and_a_heading(start, own):
    assert assembly._starts_like_continuation(start) != own


def _join(second, title="2 Pump", others=()):
    chunk = {"chunk_id": "x", "keywords": [], "section_type": "body"}
    pages = [(1, [{**chunk, "title": title, "title_source": "document", "content": "The pump runs with"}]), (2, [{**chunk, **second}])]
    return assembly.stitch_pages(pages + [(n, [{**chunk, "content": "All is good.", **o}]) for n, o in enumerate(others, 3)])


@pytest.mark.parametrize("title,source,content,joined", [
    ("3 Valve", "above", "12 bolts hold the valve.", False),
    ("Valve", "above", "the valve is closed.", False),
    ("Valve", "document", "12 rounds in a second.", True),                  # it stands further down on the page
    ("3.1 Valve", "not_checked", "12 bolts hold the valve.", False),     # nobody makes up a number
    ("The speed of the pump", "model", "12 rounds in a second.", True),     # made up by the model
    ("Speed", "not_checked", "12 rounds in a second.", True),
    ("2 PUMP", "above", "12 rounds in a second.", True),                 # the same section, named again
    (None, None, "12 rounds in a second.", True)])
def test_a_heading_at_the_top_of_a_page_is_not_lost(title, source, content, joined):
    source, above = ("document", True) if source == "above" else (source, False)
    chunks = _join({"title": title, "title_source": source, "title_above": above, "content": content})
    assert len(chunks) == (1 if joined else 2)
    assert joined or chunks[1]["title"] == title


def test_a_title_that_stands_on_each_page_does_not_cut_a_sentence():
    running = {"title": "Manual of the plant", "title_source": "document", "title_above": True}
    assert len(_join({**running, "content": "12 rounds in a second."}, others=[running])) == 2       # joined, and page 3


@pytest.mark.parametrize("lines,above", [
    (["3 Valve", "12 bolts hold the valve in its place."], True),
    (["3 Valve", "", "12 bolts hold", "the valve in its place."], True),
    (["12 bolts hold the valve in its place.", "3 Valve", "It is closed."], False),
    (["3 Valve", "See the list.", "12 bolts hold the valve in its place."], False)])
def test_a_title_stands_directly_above_its_text(lines, above):
    from app import titles
    data = {"semantic_chunks": [{"title": "3 Valve", "content": "12 bolts hold the valve in its place."}]}
    titles.mark(data, [{"text": line, "kind": "body"} for line in lines], True)
    assert data["semantic_chunks"][0]["title_source"] == "document" and data["semantic_chunks"][0].get("title_above", False) == above
