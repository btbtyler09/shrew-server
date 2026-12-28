"""The plain text of a table without joined cells comes without a parser, and it is the same text."""
import html
import random

import pytest

from app import assembly
from app.cell_pages import table_html


def slow(table, caption=None):
    return assembly._flat_text(assembly._read(table), caption)


def test_a_plain_table_needs_no_parser(monkeypatch):
    table = table_html([["Part", "Qty"], ["bolt & nut <M8>", " 4\n mm "], ["", "x"]], 1, "Parts > 3")
    want = slow(table, "Parts  > 3")
    monkeypatch.setattr(assembly, "_read", lambda _: pytest.fail("the parser was used"))
    assert assembly.table_flat_text(table, "Parts  > 3") == want == "Parts > 3\nPart | Qty\nbolt & nut <M8> | 4 mm\n | x"


@pytest.mark.parametrize("table", [
    None, "", "text", "<table></table>", "<table><tr></tr></table>", "<table><tr><td></td></tr></table>",
    "<table><tr><td>a</td><td>b</td></tr></table> after", "<table><thead><tr><th>a</th></tr></thead><tbody><tr><td>b</td></tr></tbody></table>",
    '<table><tr><td colspan="2">a</td></tr><tr><td>b</td><td>c</td></tr></table>', '<table><tr><th rowspan="2">a</th><td>b</td></tr><tr><td>c</td></tr></table>',
    "<table><tr><td>a<br>b</td></tr></table>", "<table><tr><td>a<table><tr><td>b</td></tr></table></td></tr></table>",
    "<table><tr><td>a</th><td>b</td></tr></table>", "<table><tr><td>a<td>b</tr></table>", "<table><tr><td>a</td>", "<TABLE><TR><TD>a</TD></TR></TABLE>",
    "<table><tr><td>&copy 1 &#65; &nbsp;x &amp;lt; &unknown; a & b &lt</td></tr></table>", "<table><tr><td>a</td> \n<td>b</td></tr>\n</table>",
    "<table><tr>text<td>a</td></tr></table>", "<table><caption>c</caption><tr><td>a</td></tr></table>", "<table><tr><td><!-- a --></td></tr></table>"])
def test_every_other_table_has_the_same_text_as_before(table):
    assert assembly.table_flat_text(table, None) == slow(table)


def test_many_made_up_tables_have_the_same_text():
    rng = random.Random(622)
    signs = ["a", "7", " ", "\n", "\t", "\r", "&", "<", ">", "&amp;", "&lt", "&#65;", ";", "\"", "'", "\u00a0", "\u2028", "\x1c", "\x85", "\ufeff", "é", "漢", "|", "</td>", "<br>", "]]>", "\x00", "\ud7ff"]
    for n in range(3000):
        rows = [["".join(rng.choices(signs, k=rng.randrange(6))) for _ in range(rng.randrange(5))] for _ in range(rng.randrange(5))]
        table = table_html(rows, rng.randrange(3), "".join(rng.choices(signs, k=3)) if n % 2 else None)
        if n % 3 == 0:
            table = html.unescape(table)
        assert assembly.table_flat_text(table, None) == slow(table), repr(table)


def test_a_very_large_table_needs_no_memory_for_the_look_at_its_form():
    import subprocess
    import sys
    code = ("import resource, sys; from app import assembly; t = '<table>' + ('<tr>' + '<td>12.5</td>' * 200 + '</tr>') * 5000 + '</table>'; "
            "m = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024; a = m(); assert assembly._PLAIN_TABLE.fullmatch(t); print(m() - a)")
    assert int(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout) < 20
