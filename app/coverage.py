"""Is every line of the source text in the model's answer for that page?

The model can leave out a sentence and still give a good page. Where the server
holds the text itself, each line is compared with the page:

- "present": the line, or nearly all of it in the same order, is in the page.
- "missing": a third or more of its words are nowhere in the page. The line can
  be added, because it is certain that the page does not have it.
- "doubtful": the words are there, but not in this order, or a number of the line
  is gone. The model may have written the line in another form ("4 March 2031"
  for "03/04/2031"). Such a line is only reported.

Only words and numbers count. Markup, punctuation, letter case and the targets of
links do not.
"""
from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

PRESENT, MISSING, DOUBTFUL = "present", "missing", "doubtful"

_LINK_TARGET = re.compile(r"\]\(\s*[^)\s]*(?:\s+\"[^\"]*\")?\)")
_TAG = re.compile(r"</?[A-Za-z][^<>]{0,1000}>")
_CODE_MARK = re.compile(r"\s*(?:```+|~~~+)[^`]*$")
_WORD = re.compile(r"[^\W_]+")
_MIN_SAME_ORDER = 0.8       # share of the word triples of a line that make it "present"
_MIN_JOINED = 12            # letters: shorter lines are only compared word by word


_WRITTEN_BREAK = re.compile(r"\\[nrt]")      # a backslash and a letter, as in program code


def words(text: str) -> list[str]:
    text = _WRITTEN_BREAK.sub(" ", text or "")
    text = _TAG.sub(" ", _LINK_TARGET.sub("] ", text))
    return _WORD.findall(unicodedata.normalize("NFKC", html.unescape(text)).casefold())


def text_lines(block: str) -> list[dict]:
    """The lines of a text file for check_page. HTML code and link addresses can
    go over more than one line, so they are taken out before the text is split;
    "text" stays the line as it stands in the file."""
    def out(match):
        return " " + "\n" * match[0].count("\n")
    plain = _TAG.sub(out, _LINK_TARGET.sub(lambda m: "]" + out(m), block))
    return [{"text": line.strip(), "compare": bare, "kind": "body"}
            for line, bare in zip(block.split("\n"), plain.split("\n"))
            if line.strip() and not _CODE_MARK.match(line)]


def page_text(data: dict) -> str:
    """All text of one page as the caller gets it: chunks, tables, figures."""
    parts: list[str] = []
    for chunk in data.get("semantic_chunks") or []:
        parts += [chunk.get("title"), chunk.get("content")]
    for table in data.get("tables") or []:
        parts += [table.get("caption"), table.get("html"), table.get("description")]
    for figure in data.get("figures") or []:
        parts += [figure.get("caption"), figure.get("description")]
    return "\n".join(p for p in parts if p)


class PageIndex:
    def __init__(self, text: str):
        found = words(text)
        self.known = set(found)
        self.spaced = f" {' '.join(found)} "
        self.joined = "".join(found)
        self.triples = set(zip(found, found[1:], found[2:]))

    def state(self, line: str) -> str:
        parts = words(line)
        if not parts or f" {' '.join(parts)} " in self.spaced:
            return PRESENT
        joined = "".join(parts)
        if len(joined) >= _MIN_JOINED and joined in self.joined:
            return PRESENT              # other word breaks: "sub-task", "subtask"
        gone = [w for w in parts if w not in self.known
                and not (len(w) >= 4 and w in self.joined)]
        if len(gone) * 3 >= len(parts):
            return MISSING
        triples = list(zip(parts, parts[1:], parts[2:]))
        same = sum(t in self.triples for t in triples)
        if triples and same >= _MIN_SAME_ORDER * len(triples) and not any(c.isdigit() for w in gone for c in w):
            return PRESENT
        return DOUBTFUL


ADDED_TITLE = "From the file's own text: left out by the conversion"

# When this share of the words of the answer stand in the source text, the two
# belong together, and the source text is good.
_MIN_BACKED = 0.6
_BAD_CHARACTER = re.compile(r"\(cid:\d+\)|[\ufffd\ue000-\uf8ff\x00-\x08\x0e-\x1f]")
_LATIN = re.compile(r"[a-z]")
_LONG_WORD = 40
_PAGE_NUMBER = re.compile(r"\bpage\s*\d+|\b\d+\s*(?:of|/)\s*\d+\b|^\W*\d+\W*$", re.I)


def is_sound(text: str) -> bool:
    """Is this text readable by itself? False for a font without a character
    table (no letters), a wrong character table (letters without sense) and text
    without spaces."""
    dense = re.sub(r"\s+", "", text)
    if not dense:
        return False
    if sum(len(m) for m in _BAD_CHARACTER.findall(dense)) > 0.05 * len(dense):
        return False
    long = sum(len(w) for w in text.split() if len(_LATIN.findall(w.lower())) > _LONG_WORD and "/" not in w)
    if long > 0.3 * len(dense):
        return False
    latin = _LATIN.findall(dense.lower())
    vowels = sum(c in "aeiouy" for c in latin)
    return len(latin) < 40 or 0.22 <= vowels / len(latin) <= 0.65


@dataclass
class PageCheck:
    """``usable``: the source text could be compared. ``lines``: {"text", "sure"}
    for each line that the page does not have. ``lost``: their share of the text."""
    usable: bool = False
    lines: list[dict] = field(default_factory=list)
    lost: float = 0.0

    @property
    def incomplete(self) -> bool:
        return self.usable and self.lost > 0.5


def check_page(lines: list[dict], data: dict) -> PageCheck:
    """Compare the lines of one page ({"text", "kind"}, see
    rasterizer.extract_pdf_lines) with the model's page.

    The two sides decide. A source text that is broken by itself is not usable.
    When it is good and the answer has less than half of it, the page is
    incomplete; that is never the fault of the source text.

    "sure" is False for a doubtful line, for white text, which may not be
    visible, and for a line in the header or footer place that stands on one page
    only. Running headers and footers are left out by the model on purpose.
    """
    answer = page_text(data)
    source = "\n".join(line["text"] for line in lines if line["kind"] != "hidden")
    source_words, answer_words = set(words(source)), words(answer)
    backed = bool(answer_words) and sum(w in source_words for w in answer_words) >= _MIN_BACKED * len(answer_words)
    if not source_words or not (backed or is_sound(source)):
        return PageCheck()
    index = PageIndex(answer)
    found, seen, size, gone = [], set(), 0, 0
    for line in lines:
        text, kind = line["text"], line["kind"]
        if kind not in ("body", "white", "once") or text in seen:
            continue
        seen.add(text)
        state = index.state(line.get("compare", text))
        if kind == "body":
            size += len(text)
            gone += len(text) if state != PRESENT else 0
        if state != PRESENT:
            found.append({"text": text, "sure": state == MISSING and kind == "body"})
    return PageCheck(True, found, gone / size if size else 0.0)


def single_margin_lines(pages: dict[int, list[dict]]) -> None:
    """A line in the header or footer place that stands on one page only, and has
    no page number, is perhaps text of the page: its kind becomes "once"."""
    def key(line):
        return re.sub(r"\d+", "#", line["text"])
    margin = [(key(line), n) for n, lines in pages.items() for line in lines if line["kind"] == "margin"]
    count = Counter(k for k, _ in set(margin))
    for lines in pages.values():
        for line in lines:
            if line["kind"] == "margin" and count[key(line)] == 1 and not _PAGE_NUMBER.search(line["text"]):
                line["kind"] = "once"


def own_text(lines: list[dict]) -> str:
    return "\n".join(line["text"] for line in lines if line["kind"] == "body")
