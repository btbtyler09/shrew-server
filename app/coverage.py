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

PRESENT, MISSING, DOUBTFUL = "present", "missing", "doubtful"

_LINK_TARGET = re.compile(r"\]\([^)\s]*(?:\s+\"[^\"]*\")?\)")
_TAG = re.compile(r"</?[A-Za-z][^<>]*>")
_WORD = re.compile(r"[^\W_]+")
_MIN_SAME_ORDER = 0.8       # share of the word triples of a line that make it "present"
_MIN_JOINED = 12            # letters: shorter lines are only compared word by word


def words(text: str) -> list[str]:
    text = _TAG.sub(" ", _LINK_TARGET.sub("] ", text or ""))
    return _WORD.findall(unicodedata.normalize("NFKC", html.unescape(text)).casefold())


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


def compare(source: str, data: dict) -> dict[str, list[str]]:
    """{"missing": [...], "doubtful": [...]}: lines of ``source``, in its order,
    each text once."""
    index = PageIndex(page_text(data))
    out: dict[str, list[str]] = {MISSING: [], DOUBTFUL: []}
    seen = set()
    for line in source.splitlines():
        line = line.strip()
        if not line or line in seen:
            continue
        seen.add(line)
        state = index.state(line)
        if state != PRESENT:
            out[state].append(line)
    return out
