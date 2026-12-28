"""What must not be joined over a page break, and a word that is cut there."""
import pytest

from app import assembly as asm
from app import last_look


def _table(page, y0, y1, first, caption=None, n=1):
    rows = "".join(f"<tr><td>{first}{i}</td><td>{i}</td><td>{i + 1}</td></tr>" for i in range(3))
    html = f"<table>{rows}</table>"
    return {"table_id": f"d_p{page}_t{n}", "page": page, "pages": [page], "caption": caption, "html": html,
            "bbox": [[60, y0], [940, y0], [940, y1], [60, y1]], "flat_text": asm.table_flat_text(html, caption),
            "description": None, "crop_path": None}


def test_the_end_of_a_joined_table_is_on_its_last_page():
    """It ends high on page 2, so the table at the top of page 3 is another one."""
    out = asm.stitch_tables([_table(1, 500, 960, "a"), _table(2, 50, 250, "b"), _table(3, 60, 400, "c")])
    assert [t["pages"] for t in out] == [[1, 2], [3]]


def test_a_table_over_three_pages_is_still_one():
    out = asm.stitch_tables([_table(1, 500, 960, "a"), _table(2, 50, 960, "b"), _table(3, 60, 400, "c")])
    assert [t["pages"] for t in out] == [[1, 2, 3]]


@pytest.mark.parametrize("before,caption,tables", [
    ("Table 3 Pump limits", "Table 4 Engine limits", 2),
    ("Table 3. Pump limits", "Table A-4 Engine limits", 2),
    (None, "Table 4 Engine limits", 2),
    ("Table 3 Pump limits", "Table 3 Pump limits", 1),               # the same table again
    ("Table 3 Pump limits", "Table 4 Engine limits (continued)", 1),
    ("Table 3 Pump limits", "Table of pump limits", 1),
    ("Table 3 Pump limits", "Pump limits", 1),
])
def test_a_caption_with_another_number_starts_a_new_table(before, caption, tables):
    out = asm.stitch_tables([_table(5, 500, 950, "a", before), _table(6, 80, 400, "b", caption)])
    assert len(out) == tables


def _chunk(page, content, title="T"):
    return {"chunk_id": f"p{page}_c1", "title": title, "title_source": "document", "content": content,
            "keywords": [], "section_type": "other", "page": page}


@pytest.mark.parametrize("before,after,joined", [
    ("Approved by: J. Doe", "3. Remove the four bolts and lift the cover.", False),
    ("Approved by: J. Doe", "4.2 Installation of the pump", False),
    ("Approved by: J. Doe", "4.2.1 Installation", False),
    ("Approved by: J. Doe", "4.2 INSTALLATION", False),
    ("Approved by: J. Doe", "3. REMOVE THE COVER", False),
    ("Approved by: J. Doe", "5. DO NOT OPEN THE VALVE", False),
    ("The pressure must stay below", "4.2 bar at all times.", True),
    ("The pressure must stay below", "4.2 MPa at all times.", True),
    ("The pressure must stay below", "150.5 PSIG at all times.", True),
    ("The battery must give", "4.5 VOLTS at all times.", True),
    ("The tank has a volume of", "2.5 GALLONS.", True),
    ("Repeat the test after", "2.5 MINUTES.", True),
    ("The value is", "4.2 SECONDS OR LESS.", True),
    ("The value is", "4.2 METERS OR LESS.", True),
    ("The value is", "4.2 METRES OR LESS.", True),
    ("The value is", "4.2 POUNDS OR LESS.", True),
    ("The value is", "4.2 YEARS OR LESS.", True),
    ("The value is", "4.2 DEGREES OR LESS.", True),
    ("The value is", "4.2 YARDS OR LESS.", True),
    ("The value is", "4.2 TONNES OR LESS.", True),
    ("The value is", "4.2 LITRES OR LESS.", True),
    ("The rod measures", "4.2 In diameter, with a smooth surface.", True),
    ("The resistance is", "4.2 MΩ BETWEEN THE TWO WIRES.", True),
    ("Approved by: J. Doe", "4.5 VOLTAGE TEST", False),
    ("Approved by: J. Doe", "4.5 METERING PUMPS", False),
    ("Approved by: J. Doe", "4.5 METERS AND GAUGES", False),
    ("The pipe has a length of", "4.5 METERS.", True),
    ("The limit of the line is", "2.5 BAR (G).", True),
    ("The valve opens at", "3 different points.", True),
    ("The pump of section", "3) is not in use.", True),
    ("The list was made by the", "team in June.", True),
])
def test_a_numbered_section_is_not_the_end_of_the_text_before_it(before, after, joined):
    out = asm.stitch_pages([(2, [_chunk(2, before)]), (3, [_chunk(3, after, "Installation")])])
    assert len(out) == (1 if joined else 2)


@pytest.mark.parametrize("heading", [
    "SECOND STAGE", "METER READING", "METRE RUN", "MINUTE BOOK", "MINUTES OF THE MEETING", "POUND LOCK", "YEAR PLAN", "MONTH END CLOSING",
    "WEEK PLAN", "DEGREE DAYS", "YARD PIPING", "YARDS AND DOCKS", "METERS AND GAUGES", "VOLT METER", "WATT HOUR METER", "OHM METER",
    "GRAM STAIN", "MILE POST LIST", "GALLON JUGS", "LITER BOTTLES", "TONES AND ALARMS", "AMPERE HOUR METER", "NEWTON METHOD"])
def test_a_heading_that_begins_with_the_name_of_one_unit(heading):
    """A value takes the plural: "4.2 SECONDS"."""
    out = asm.stitch_pages([(2, [_chunk(2, "Approved by: J. Doe")]), (3, [_chunk(3, f"4.2 {heading}", "Installation")])])
    assert len(out) == 2


@pytest.mark.parametrize("before,after,other,text", [
    ("Now replace the compo-", "nent before use.", "Each component has a tag.", "Now replace the component before use."),
    ("Now replace the compo-", "nent before use.", "Nothing else.", "Now replace the compo-nent before use."),
    ("This is a well-", "known fault of it.", "Nothing else.", "This is a well-known fault of it."),
    ("The range is 4 -", "about 5 bar.", "Nothing else.", "The range is 4 - about 5 bar."),
    ("The parts of the pump-", "2 valves are new.", "Nothing else.", "The parts of the pump- 2 valves are new."),
])
def test_a_word_that_is_cut_by_the_page_break_is_whole(before, after, other, text):
    out = asm.stitch_pages([(1, [_chunk(1, other), _chunk(1, before)]), (2, [_chunk(2, after)])])
    assert out[1]["content"] == text


def test_the_last_look_knows_the_word_that_was_cut():
    def page(n, *texts):
        chunks = [{"title": None, "content": t, "keywords": [], "section_type": "other"} for t in texts]
        return {"page": n, "ok": True, "data": {"metadata": {}, "summary": None, "semantic_chunks": chunks, "figures": [], "tables": []}}
    pages = [page(1, "Each component has a tag.", "Now replace the compo-"), page(2, "nent before use.", "A second text here.")]
    doc = asm.assemble_document("d", "/x.pdf", "pdf", pages)
    assert "the component before" in doc["chunks"][1]["content"]
    assert last_look.lost(pages, doc) == []
    doc["chunks"][1]["content"] = "Now replace the component"          # really lost: "before use"
    assert last_look.lost(pages, doc)
