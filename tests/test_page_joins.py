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
