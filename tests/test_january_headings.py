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


def _join(second):
    chunk = {"chunk_id": "x", "keywords": [], "section_type": "body"}
    return assembly.stitch_pages([(1, [{**chunk, "title": "2 Pump", "content": "The pump runs with"}]), (2, [{**chunk, **second}])])


@pytest.mark.parametrize("title,content,joined", [
    ("3.1 Valve", "12 bolts hold the valve.", False),       # nobody makes up a number
    ("Speed", "12 rounds in a second.", True),              # the model can have made it up
    ("2 PUMP", "12 rounds in a second.", True),             # the same section, named again
    (None, "12 rounds in a second.", True)])
def test_a_heading_with_a_number_at_the_top_of_a_page_is_not_lost(title, content, joined):
    chunks = _join({"title": title, "content": content})
    assert len(chunks) == (1 if joined else 2)
    assert joined or chunks[1]["title"] == title
