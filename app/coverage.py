"""Is every line of the source text in the model's answer for that page?

The model can leave out a sentence and still give a good page. Where the server
holds the text itself, each line is compared with the page:

- "present": the line, or nearly all of it in the same order, is in the page.
- "missing": a third or more of its words are nowhere in the page. The line can
  be added, because it is certain that the page does not have it.
- "doubtful": the words are there, but not in this order, or a number of the line
  is gone or has another unit. The model may have written the line in another form ("4 March 2031"
  for "03/04/2031"). Such a line is only reported, unless it is a sentence whose
  words stand far apart: then they belong to other sentences.

Only words and numbers count. Markup, punctuation, letter case and the targets of
links do not.
"""
from __future__ import annotations

import bisect
import html
import itertools
import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from . import changed_numbers, lost_signs
from .contract import envelope

logger = logging.getLogger(__name__)

PRESENT, MISSING, DOUBTFUL = "present", "missing", "doubtful"

_LINK_TARGET = re.compile(r"\]\(\s*[^)\s]*(?:\s+\"[^\"]*\")?\)")
_TAG = re.compile(r"</?[A-Za-z][^<>]{0,1000}>")
_BREAK = re.compile(r"<br\s*/?>", re.I)              # in a cell of a Markdown table
_CODE_MARK = re.compile(r"\s*(?:```+|~~~+)[^`]*$")
_WORD = re.compile(r"[^\W_]+")
_AS_PRINTED = re.compile(r"\d+(?:[.,:/\-\u2010-\u2013\u2212]\d+)+(?![^\W_])|[^\W_]+")       # "0.0", "1,250" and "12-3" are one piece
_MIN_SAME_ORDER = 0.8       # share of the word triples of a line that make it "present"
_MAX_CLOSE = 0.75           # share of the words that a lost sentence has close together
_TABLE = re.compile(r"<table.*?</table>", re.I | re.S)
_LONG_NUMBER = 4            # digits: shorter numbers stand on a page by chance
_MAX_STEPS = 5_000_000      # words of the answer that are looked at for the lines of one page (about 4 s)
_MAX_FEWER = 50             # words of one line that are named because the page has them fewer times
_MIN_JOINED = 8             # letters: shorter lines are only compared word by word


# Formulas: the answer has LaTeX ("$W_2\\sigma$") where the file has "W2σ".
_GREEK = lost_signs.GREEK
_LATEX_SIGN = {"times": "×", "pm": "±", "cdot": "·", "to": "→", "rightarrow": "→", "in": "∈", "approx": "≈", "leq": "≤", "geq": "≥"}
_LATEX_NAMES = {**_GREEK, **{k.capitalize(): v for k, v in _GREEK.items()}, "varepsilon": "ε", "varphi": "φ", **_LATEX_SIGN, **dict.fromkeys(
    "mathcal mathbf mathbb mathrm mathit mathsf boldsymbol bm text textbf textit textrm operatorname left right frac dfrac tfrac "
    "sqrt sum prod int cdots ldots dots mp neq ne sim equiv notin leftarrow infty partial nabla hat bar tilde vec quad qquad "
    "ast star oplus otimes top ell prime".split(), " ")}
_LATEX = re.compile(r"\\(" + "|".join(sorted(_LATEX_NAMES, key=len, reverse=True)) + r")(?![A-Za-z])")
_UPRIGHT = re.compile(r"\\(?:text|textrm|textit|textbf|mathrm|mathbf|mathit|mathsf|operatorname)\s*\{([^{}\\]*)\}")
_MICROMETRE = re.compile(r"\\mu\s*(?:\\(?:text|mathrm)\s*\{\s*m\s*\}|m(?![A-Za-z]))")
# A file can have "rho" where the answer has "\\rho", so the names count, not the signs.
_GREEK_WORD = str.maketrans({sign: name for name, sign in _GREEK.items()} | {"ς": "sigma", "ϕ": "phi", "ϵ": "epsilon"})
_SUBSCRIPT = re.compile(r"(?<=[^\W_])_\{?([^\W_]+)\}?")
_ESCAPED = re.compile(r"\\([_*#\[\]()~`])")      # "MAX\\_FLOW" in Markdown
# Signs of a formula: one of these signs, Greek letters beside Latin ones ("λcoord"),
# or a single small word on its line ("noobj").
_FORMULA = re.compile(r"[=×±→←∈≈≤≥∑∏∫√∂∇∞]|[A-Za-z].*[\u0370-\u03ff]|[\u0370-\u03ff].*[A-Za-z]|^\s*[a-z]+\s*$")
_WRITTEN_BREAK = re.compile(r"\\[nrt]")      # a backslash and a letter, as in program code


# A whole line that is a tag ("P-104") or a value with its unit ("460 V").
_TAG_OR_VALUE = re.compile(
    r"[A-Z]{1,5}[-./]?\d{2,6}[A-Z]?|[-+±]?\d[\d.,/]*\s?(?:[kM]?V|[km]?A|[kM]?W|kVA|kWh|[kM]?Hz|HP|hp|[kM]?Pa|bar|psi[ag]?|PSI[AG]?|"
    r"GPM|gpm|CFM|cfm|MGD|ft|FT|in|IN|mm|cm|km|kg|lbs?|LBS?|°\s?[CF]|%)\.?")


_UNITS = frozenset("""in ft yd mi mm cm m km µm μm um nm mil psi psia psig ksi bar mbar pa kpa mpa gpa kg g mg lb lbs lbf kip kips n kn mn
    w kw mw va kva mva kwh mwh btu v kv mv a ma ka hz khz mhz ghz hp gpm gpd cfm mgd l ml s ms min h hr hrs rpm ohm""".split())
_WITH_UNIT = re.compile(r"(\d+)([^\W\d_]+)")


def _greek_by_name(word: str) -> str:
    if word.isascii() or word.endswith("μm"):       # "40 μm" is a unit
        return word
    return word.translate(_GREEK_WORD)


def words(text: str) -> list[str]:
    found = _WORD.findall(_plain(text))
    return ["epsilon" if word == "eps" else _greek_by_name(word) for word in found]


def _pieces(text: str) -> list[str]:
    """The words, and each number as one piece in one form: "1,250" and "1250", "12\u20133" and "12-3"."""
    return [re.sub(r"[\u2010-\u2013\u2212]", "-", re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", piece)) if piece[0].isdigit() else _greek_by_name(piece)
            for piece in _AS_PRINTED.findall(_plain(text))]


def _plain(text: str) -> str:
    text = _MICROMETRE.sub("μm", text or "")
    text = _UPRIGHT.sub(lambda m: " " * m.string[max(0, m.start() - 1):m.start()].isalpha() + m[1], text)
    text = _ESCAPED.sub(r"\1", _LATEX.sub(lambda m: _LATEX_NAMES[m[1]], text or ""))
    text = _SUBSCRIPT.sub(r"\1", _WRITTEN_BREAK.sub(" ", text))
    text = _TAG.sub(" ", _LINK_TARGET.sub("] ", text))
    return unicodedata.normalize("NFKC", html.unescape(text)).casefold()


def _open_brackets(text: str) -> str:
    """The text of a page has no markup: what stands in angle brackets counts as words."""
    return _BREAK.sub(" ", text).replace("<", " ").replace(">", " ")


def text_lines(block: str) -> list[dict]:
    """The lines of a text file for check_page. HTML code and link addresses can
    go over more than one line, so they are taken out before the text is split;
    "text" stays the line as it stands in the file. The answer has all lines of a
    text file (exact_text), so this only shows how well the model read it."""
    def out(match):
        return " " + "\n" * match[0].count("\n")
    plain = _TAG.sub(out, _LINK_TARGET.sub(lambda m: "]" + out(m), block))
    return [{"text": line.strip(), "compare": bare, "kind": "body"}
            for line, bare in zip(block.split("\n"), plain.split("\n"))
            if line.strip() and not _CODE_MARK.match(line)]


def page_text(data: dict) -> str:
    """All text of one page that the Markdown shows: chunks, tables with their
    captions, captions of figures. The descriptions of tables and figures are
    not in the Markdown, so text that stands only there is missing."""
    parts: list[str] = []
    for chunk in data.get("semantic_chunks") or []:
        parts += [chunk.get("title"), chunk.get("content")]
    for table in data.get("tables") or []:
        parts += [table.get("caption"), table.get("html")]
    for figure in data.get("figures") or []:
        parts.append(figure.get("caption"))
    return "\n".join(p for p in parts if p)


_NEGATIONS = frozenset("not no never without nor cannot none neither".split())
_CUT_WORD = re.compile(r"([^\W\d_]+)[-\u00ad\u2010\u2011]\s*$")


def _letters(text: str) -> str:
    return re.sub(r"[\W_]+", "", text)


class PageIndex:
    def __init__(self, text: str, lines: Iterable[str] = (), once: str | None = None):
        """``lines``: the lines of the file, for the words that are cut at the end of a line.
        ``once``: the text, when ``text`` has it two times."""
        self.cut = {m[1].casefold() for line in lines if (m := _CUT_WORD.search(line))}
        found = words(text)
        self.starts = [0, *itertools.accumulate(map(len, found))]
        self.known = set(found)
        self.spaced = f" {' '.join(found)} "
        self.joined = "".join(found)
        self.triples = set(zip(found, found[1:], found[2:]))
        self.words = found
        self.single = _pieces(text if once is None else once)
        self.steps = _MAX_STEPS
        self.table_words = set(words(" ".join(_TABLE.findall(text))))

    def state(self, line: str) -> str:
        parts = words(line)
        if not parts or f" {' '.join(parts)} " in self.spaced:
            return PRESENT
        joined = "".join(parts)
        if len(joined) >= _MIN_JOINED and self._from_a_word_start(joined):
            return PRESENT              # other word breaks: "sub-task", "subtask"
        gone = [w for w in parts if w not in self.known
                and not (len(w) >= 4 and w in self.joined)]
        if len(gone) * 3 >= len(parts):
            # "dk" can stand in the page as "$d_k$"; a few letters prove nothing.
            sure = any(len(w) >= 4 for w in gone) or _TAG_OR_VALUE.fullmatch(line.strip()) and joined not in self.joined
            return MISSING if sure else DOUBTFUL
        triples = list(zip(parts, parts[1:], parts[2:]))
        same = sum(t in self.triples for t in triples)
        if triples and same >= _MIN_SAME_ORDER * len(triples) and self._has_numbers(parts) and self._has_negations(parts):
            return PRESENT
        return DOUBTFUL

    def _place(self, parts: list[str], need: Counter) -> tuple[Counter, str]:
        """(how often each word stands there, the letters) for the place of the page that has the most words of the line. The
        whole page, when a word that the line has only once is not there: then the line has another order in the page."""
        self.steps -= len(self.single)
        size, have, hit, best, start, end = len(parts) + max(3, len(parts) // 4), Counter(), 0, 0, 0, 0
        for i, word in enumerate(self.single):
            have[word] += 1
            hit += have[word] <= need[word]
            if i >= size:
                old = self.single[i - size]
                hit -= have[old] <= need[old]
                have[old] -= 1
            if hit > best:
                best, start, end = hit, max(0, i + 1 - size), i + 1
            elif hit == best and i == end:
                end += 1
        there = self.single[start:end]
        times = Counter(there)
        if any(not times[word] for word in need):
            there, times = self.single, Counter(self.single)
        return times, _letters("".join(there))

    def fewer_times(self, line: str) -> list[dict]:
        """The words that the line has more often than the page: "Jan Feb Mar" of the second year."""
        parts = _pieces(line)
        need = Counter(parts)
        if len(need) == len(parts) or self.steps <= 0 or f" {' '.join(words(line))} " in self.spaced:
            return []
        times, piece = self._place(parts, need)
        if self.steps <= 0:
            logger.info("words that stand several times: not all lines of a very large page are compared")
        pairs = Counter(zip(parts, parts[1:]))

        def beside(places: list[tuple[str, str]]) -> bool:
            """Each place of the word stands in the page as one piece with the word on this side: "conv3 1", "conv3_1"."""
            return bool(places) and all(piece.count(_letters(a + b)) >= pairs[a, b] for a, b in places)
        lost = {}
        for word in [w for w, n in need.items() if 0 < times[w] < n][:_MAX_FEWER]:
            at = [i for i, w in enumerate(parts) if w == word]
            before, after = [(parts[i - 1], word) for i in at if i], [(word, parts[i + 1]) for i in at if i + 1 < len(parts)]
            if not (len(before) == len(at) and beside(before) or len(after) == len(at) and beside(after)):
                lost[word] = need[word], times[word]
        # Words that stand side by side are one entry, as they are written in the line.
        spans = [m.span() for m in _AS_PRINTED.finditer(line)]
        runs: list[list[int]] = []
        for i, word in enumerate(parts):
            if word in lost:
                same = runs and runs[-1][-1] == i - 1 and lost[parts[i - 1]] == lost[word] and word not in (parts[k] for k in runs[-1])
                runs[-1].append(i) if same else runs.append([i])
        found = {}
        for run in runs:
            text = line[spans[run[0]][0]:spans[run[-1]][1]] if len(spans) == len(parts) else " ".join(parts[k] for k in run)
            file, page = ("1 time" if n == 1 else f"{n} times" for n in lost[parts[run[0]]])
            found.setdefault(" ".join(parts[k] for k in run), {"file": f"{text} ({file})", "answer": f"{text} ({page})"})
        return list(found.values())

    def has_lost(self, value: str) -> bool:
        """The value of a form field is not on the page. The file has it exactly, so one number or one short word is a proof."""
        parts = words(value)
        return (self.state(value) == MISSING or any(c.isdigit() for c in value) and not self._has_numbers(parts)
                or len(parts) <= 3 and any(part not in self.joined for part in parts))

    def _from_a_word_start(self, joined: str) -> bool:
        """The letters stand in the page, and not only as the end of a longer word: "Operable
        valves" is not in "Inoperable valves". The second half of a word that the file cuts is."""
        at = self.joined.find(joined)
        for _ in range(100):
            if at < 0:
                return False
            start = self.starts[bisect.bisect_right(self.starts, at) - 1]
            if start == at or self.joined[start:at] in self.cut:
                return True
            at = self.joined.find(joined, at + 1)
        return True

    def _has_negations(self, parts: list[str]) -> bool:
        """Each "not" of the line stands in the page beside the word before or after it.
        One lost word is little in a long line, but this one turns the meaning around."""
        return all(before and before + word in self.joined or after and word + after in self.joined
                   for before, word, after in zip(["", *parts], parts, [*parts[1:], ""]) if word in _NEGATIONS)

    def has_units(self, line: str) -> bool:
        """Each number of the line that has a unit has the same unit in the page."""
        found, parts = words(line), []
        if "".join(found) in self.joined:
            return True                     # letter for letter the same
        for word in found:
            both = _WITH_UNIT.fullmatch(word)           # "0.125mm"
            parts += both.groups() if both and both[2] in _UNITS else (word,)
        start = 0
        for i, unit in enumerate(parts):
            if unit in _UNITS and i > start:
                number = " ".join(parts[start:i])
                if f" {number} {unit} " not in self.spaced and f" {number}{unit} " not in self.spaced:
                    return False
            if not unit.isdecimal():
                start = i + 1
        return True

    def _has_numbers(self, parts: list[str]) -> bool:
        """Each number of the line stands in the page as a whole ("7", "2" for
        7.2), beside the word before or after it. Its digits alone prove nothing."""
        start = 0
        while start < len(parts):
            end = start
            while end < len(parts) and any(c.isdigit() for c in parts[end]):
                end += 1
            if end > start:
                sides = [parts[max(start - 1, 0):end], parts[start:end + 1]]
                if not any(f" {' '.join(side)} " in self.spaced for side in sides if len(side) > end - start or len(parts) == end - start):
                    return False
            start = end + 1
        return True


ADDED_TITLE = "From the file's own text: left out by the conversion"

# When this share of the words of the answer stand in the source text, the two
# belong together, and the source text is good.
_MIN_BACKED = 0.6
_BAD_CHARACTER = re.compile(r"\(cid:\d+\)|[\ufffd\ue000-\uf8ff\x00-\x08\x0e-\x1f]")
_LATIN = re.compile(r"[a-z]")
_LATIN_WORD = re.compile(r"(?<![^\W_])[A-Za-z\u00c0-\u017f]{4,}(?![^\W_])")
_VOWELS = "aeiouyàáâãäåæèéêëìíîïòóôõöøùúûüýœąęėěįųůőű"
_NO_VOWEL_RUN = re.compile(f"[^{_VOWELS}]{{5,}}")
_LONG_WORD = 40
_PAGE_NUMBER = re.compile(r"\bpage\s*\d+(?:\s*(?:of|/)\s*\d+)?|\b\d+\s*(?:of|/)\s*\d+\b|^\W*\d+\W*$", re.I)


def _has_lost_number(index: PageIndex, line: str) -> bool:
    """A formula can be written in many ways, but its result cannot: "Q = 0.16617" is on the page or not."""
    return "=" in line and any(len(w) >= _LONG_NUMBER and w.isdecimal() and w not in index.joined for w in words(line))


def _add_formulas_beside(found: list[dict]) -> None:
    """A formula that is not on the page, directly beside a line that is surely lost, is lost too."""
    for before, line, after in zip([None, *found], found, [*found[1:], None]):
        if line.pop("formula", False) and "=" in line["text"] and any(n and n["sure"] and abs(n["at"] - line["at"]) == 1 for n in (before, after)):
            line["beside"] = True
    for line in found:
        del line["at"]
        if line.pop("beside", False):
            line["sure"] = True


def _is_lost_sentence(index: PageIndex, line: str, sentence: bool) -> bool:
    """A sentence whose words are all in the page, but nowhere close together:
    they belong to other sentences. A date or a name in another form leaves most
    words close together. A line across the cells of a table does not, so a line
    whose words are in a table is never sure."""
    parts = words(line)
    if len(parts) < 10 or not sentence or line.count("|") > 1:
        return False
    if sum(w in index.table_words for w in parts) >= 0.7 * len(parts):
        return False
    need, have, size = Counter(parts), Counter(), len(parts) + max(3, len(parts) // 4)
    hit = best = 0
    for i, word in enumerate(index.words):
        have[word] += 1
        hit += have[word] <= need[word]
        if i >= size:
            old = index.words[i - size]
            hit -= have[old] <= need[old]
            have[old] -= 1
        best = max(best, hit)
    return best < _MAX_CLOSE * len(parts)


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
    # A wrong character table gives letters without sense ("7KH SXPS"). Measured on
    # 315 good pages: none has so few vowels, or so many words that nobody can say.
    found = [w.lower() for w in _LATIN_WORD.findall(text)]
    if len(found) < 8:
        return True                 # tags on a drawing ("PMP-101"), another script
    letters = "".join(found)
    vowels = sum(c in _VOWELS and c != "y" for c in letters) / len(letters)
    odd = sum(bool(_NO_VOWEL_RUN.search(w)) or not any(c in _VOWELS for c in w) for w in found) / len(found)
    return vowels >= 0.30 and odd <= 0.22


@dataclass
class PageCheck:
    """``usable``: the source text could be compared. ``lines``: {"text", "sure"}
    for each line that the page does not have. ``lost``: their share of the text.
    ``labels``: text inside a figure of the page that the page does not have.
    ``numbers_compared``: False when the text of the file has lost its decimal points."""
    usable: bool = False
    lines: list[dict] = field(default_factory=list)
    lost: float = 0.0
    labels: list[str] = field(default_factory=list)
    numbers_compared: bool = True

    @property
    def incomplete(self) -> bool:
        return self.usable and self.lost > 0.5


_NO_STAMP = 10              # lines with a sentence: more than a stamp or a note on a scan has
_FIGURE_EDGE = 10           # how far a label may stand outside the box, 0-1000
_SMALL_WORD = re.compile(r"(?<![^\W\d_])[a-z]{3,}(?![^\W\d_])")


_ANY_WORD = re.compile(r"[^\W\d_]{2,}")
_NO_SPACES = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")     # Chinese and Japanese: some two signs are a word
_SENTENCE_END = re.compile(r"(?:[^\W\d_]{2}|[)\]\"'”»])\s*[.!?…؟]\s*$|[。！？]\s*$")
_SHORT_FORM_END = re.compile(r"\b(?:etc|inc|ltd|corp|co|no|nos|rev|typ|approx|max|min|dia|dwg|sht|fig|qty|elev?|ref|spec|vol|hwy|st|ave)\s*\.\s*$", re.I)
_LINE_WORDS, _BLOCK_WORDS, _NEXT_LINE = 5, 8, 40


def _sentences(lines: list[dict]) -> set[int]:
    """The places of the lines that are sentences or a part of one. Four words in small letters are enough.
    In CAPITALS, and in a script without small letters, a label looks the same as a sentence. There the lines
    directly below each other count together: they are full of words, and one of them ends as a sentence does."""
    found = {i for i, line in enumerate(lines) if len(_SMALL_WORD.findall(line["text"])) >= 4}
    done, blocks = [], []                           # blocks: those that the next line can belong to, one for each column
    for i in sorted((i for i, line in enumerate(lines) if i not in found and line.get("at") and line["kind"] != "hidden"),
                    key=lambda i: lines[i]["at"][1]):
        x0, y0, x1, _ = lines[i]["at"]
        done += [block for block in blocks if y0 - lines[block[-1]]["at"][1] > _NEXT_LINE]
        blocks = [block for block in blocks if y0 - lines[block[-1]]["at"][1] <= _NEXT_LINE]
        for block in blocks:
            left, above, right, _ = lines[block[-1]]["at"]
            if y0 - above > 4 and (abs(x0 - left) <= _FIGURE_EDGE or abs(x0 + x1 - left - right) <= 2 * _FIGURE_EDGE):
                block.append(i)
                break
        else:
            blocks.append([i])
    for block in done + blocks:
        texts = [lines[i]["text"] for i in block]
        size = [len(_ANY_WORD.findall(_NO_SPACES.sub(" ", text))) + len(_NO_SPACES.findall(text)) / 2 for text in texts]
        full = size[:-1] or size                    # the last line of a paragraph can be short
        if sum(size) >= _BLOCK_WORDS and sum(full) >= _LINE_WORDS * len(full) and any(
                _SENTENCE_END.search(text) and not _SHORT_FORM_END.search(text) for text in texts):
            found.update(block)
    return found


def _is_label(line: dict, boxes: list, sentence: bool) -> bool:
    """A line that starts and ends in a figure, and is no sentence. A sentence
    counts as text there too: the model can call a page of text a picture."""
    return not sentence and any(_inside(line, box) for box in boxes)


def _inside(line: dict, box, e: int = _FIGURE_EDGE) -> bool:
    x0, y0, x1, y1, at = *box, line.get("at")
    return bool(at) and all(x0 - e <= x <= x1 + e and y0 - e <= y <= y1 + e for x, y in (at[:2], at[2:]))


def _rows_of(lines: list[dict], places: list[int]) -> list[list[int]]:
    """The lines at the same height are one row, from left to right: a file can have each cell as a line."""
    rows: list[list[int]] = []
    for i in sorted(places, key=lambda i: lines[i]["at"][1]):
        if rows and abs(lines[i]["at"][1] - lines[rows[-1][0]]["at"][1]) <= 4:
            rows[-1].append(i)
        else:
            rows.append([i])
    return [sorted(row, key=lambda i: lines[i]["at"][0]) for row in rows]


def _tables_called_figures(lines: list[dict], figures: list) -> list[list[list[int]]]:
    """The rows (each a list of places in ``lines``) of each figure whose text stands like a
    table: three rows or more, and nearly all start at the same left edge and have two words
    or numbers. The model sometimes gives a table as a picture. An axis has single numbers,
    and the labels of a drawing start at many places. The caption stands in the answer already."""
    tables = []
    for figure in figures:
        box, caption = envelope(figure.get("bbox")), words(figure.get("caption") or "")
        inside = [i for i, line in enumerate(lines) if box and line["kind"] in ("body", "once") and _inside(line, box, 3)
                  and words(line["text"]) != caption]
        rows = _rows_of(lines, inside)
        full = [lines[row[0]]["at"][0] for row in rows if sum(len(words(lines[i]["text"])) for i in row) >= 2]
        in_line = max((sum(abs(x - left) <= _FIGURE_EDGE for x in full) for left in full), default=0)
        if in_line >= 3 and in_line >= 0.8 * len(rows):
            tables.append(rows)
    return tables


def check_page(lines: list[dict], data: dict, picture: bool = False) -> PageCheck:
    """Compare the lines of one page ({"text", "kind"}, see
    rasterizer.extract_pdf_lines) with the model's page.

    The two sides decide. A source text that is broken by itself is not usable.
    When it is good and the answer has less than half of it, the page is
    incomplete; that is never the fault of the source text.

    "sure" is False for a doubtful line, for white text, which may not be
    visible, and for a line in the header or footer place that stands on one page
    only. Running headers and footers are left out by the model on purpose.

    A page that is only a picture (a drawing) gets all visible text of the file,
    also labels and margin lines: without it, nobody finds the drawing by its
    number, and there is no text that it could repeat.

    ``picture``: a picture covers the page. When the answer has other words than
    the file, the page is a scan and the file's text is a stamp on it. A missing
    stamp does not make the page incomplete; many sentences are no stamp.
    """
    answer = page_text(data)
    source = "\n".join(line["text"] for line in lines if line["kind"] != "hidden")
    source_words, answer_words = set(words(source)), words(answer)
    backed = bool(answer_words) and sum(w in source_words for w in answer_words) >= _MIN_BACKED * len(answer_words)
    if not source_words or not (backed or is_sound(source)):
        return PageCheck()
    only_picture = bool(data.get("figures")) and not page_text({**data, "figures": []}).strip()
    # A second time with the words in brackets, for a text such as <tool_call>. The
    # markup of a table is no text: "Table 4" must not be found in it.
    opened = _open_brackets(_TABLE.sub(lambda m: _TAG.sub(" ", m[0]), answer))
    index = PageIndex(f"{answer}\n{opened}" if _TAG.search(answer) else answer, [line["text"] for line in lines], opened)
    boxes = [box for box in (envelope(f.get("bbox")) for f in data.get("figures") or []) if box]
    found, labels, seen, size, gone, written, signs = [], [], set(), 0, 0, None, None
    in_table, lost_rows, sentences = set(), {}, _sentences(lines)
    for table in _tables_called_figures(lines, data.get("figures") or []):
        in_table.update(i for row in table for i in row)
        texts = [" ".join(lines[i]["text"] for i in row) for row in table]
        if 2 * sum(index.state(text) != PRESENT for text in texts) >= len(table):
            first = min(i for row in table for i in row)       # all rows: a table with holes is worse than one row twice
            sound = [not any(lines[i].get("scrambled") for i in row) for row in table]
            lost_rows |= {i: [] for row in table for i in row} | {first: list(zip(texts, sound))}
    for at, line in enumerate(lines):
        text, kind = line["text"], line["kind"]
        if at in lost_rows:
            found += [{"text": row, "sure": sure, "at": at} for row, sure in lost_rows[at]]
            size, gone = (n + sum(len(row) for row, _ in lost_rows[at]) for n in (size, gone))
            continue
        if only_picture and kind in ("margin", "once") and not _PAGE_NUMBER.search(text):
            kind = "once"
        # In the box of a figure it is a label, also in the place of a header: the tags of
        # two drawings look like a running line, and the title of a drawing stands at its edge.
        inside = at not in in_table and _is_label(line, boxes, at in sentences)
        edge = kind == "margin" and inside
        # Each text once, but a label does not hide a lost line with the same text.
        label = edge or inside and not (only_picture and kind != "white")
        if kind not in ("body", "white", "once") and not edge or (text, label) in seen:
            continue
        seen.add((text, label))
        compare = _open_brackets(line.get("compare", text))
        state = MISSING if any(index.has_lost(value) for value in line.get("values", ())) else index.state(compare)
        other_unit = state == PRESENT and not index.has_units(compare)
        numbers = []
        if state == PRESENT and not inside and any(c.isdigit() for c in compare):
            written = written or changed_numbers.Page(answer)
            numbers = written.changed(compare) + (written.changed_units(compare, _UNITS) if other_unit else [])
        if state == PRESENT and not inside and lost_signs.may_have(text):
            signs = signs or lost_signs.Signs(answer)
            numbers = numbers + signs.lost(text)
        if state == PRESENT and not inside and at not in sentences:         # one lost "the" of a sentence is no news
            numbers = numbers + index.fewer_times(compare)
        elif state == DOUBTFUL and not inside and not index.has_units(compare):
            written = written or changed_numbers.Page(answer)
            numbers = written.changed_units(compare, _UNITS)
        if inside:
            if state != PRESENT and label:
                labels.append(text)
            elif state != PRESENT:
                found.append({"text": text, "sure": True, "at": at})
            continue
        if kind == "body" and (not only_picture or at in sentences):
            size += len(text)
            gone += len(text) if state != PRESENT else 0
        if state == PRESENT and (other_unit or numbers):        # the model "corrected" the author: only the reader can decide
            found.append({"text": text, "sure": False, "at": at, "only_numbers": not other_unit,
                          **({"numbers": numbers} if numbers else {})})
        elif state != PRESENT:
            formula = not only_picture and "values" not in line and bool(_FORMULA.search(text))
            lost = _has_lost_number(index, compare) if formula else state == MISSING or _is_lost_sentence(index, compare, at in sentences)
            sound = not line.get("scrambled") and (kind == "body" or only_picture and kind == "once")
            found.append({"text": text, "sure": sound and (only_picture or lost), "at": at, "formula": formula and sound,
                          **({"numbers": numbers} if numbers else {})})
    found, no_points = changed_numbers.without_lost_points([line["text"] for line in lines if line["kind"] != "hidden"], found)
    for line in found:
        line.pop("only_numbers", None)
    _add_formulas_beside(found)
    counts = backed or not picture or sum(lines[i]["kind"] == "body" for i in sentences) >= _NO_STAMP
    return PageCheck(True, found, gone / size if size and counts else 0.0, labels, not no_points)


def _same_on_each_page(text: str, n: int) -> set[str]:
    """What a running header with this text has in common on all its pages: the text, or
    the text without the one number that grows with the pages, or without its page number
    ("page 3 of 10", which can begin again in each part). Other digits are content:
    "UC = 0.4988" and "UC = 0.5120" are two results, not one header, and a number that
    stands alone, or "3/4", is a page number only when it grows."""
    forms = {text}
    number = _PAGE_NUMBER.search(text)
    if number and re.search(r"[^\W\d]", number[0]):
        forms.add(text[:number.start()] + re.sub(r"\d+", "#", number[0]) + text[number.end():])
    for number in list(re.finditer(r"\d{1,9}", text))[:8]:
        forms.add(f"{text[:number.start()]}#{int(number[0]) - n}#{text[number.end():]}")
    return forms


def single_margin_lines(pages: dict[int, list[dict]]) -> None:
    """Settle what is a running header or footer.

    A line just inside the page that stands at the same place on three pages or
    more, with a page of them near by, or on both pages of a document with two, is
    one too: its kind becomes "margin". A line in the header or footer place that
    stands on one page only, and has no page number, is perhaps text of the page:
    its kind becomes "once"."""
    order = {n: i for i, n in enumerate(sorted(pages))}
    near = [(n, line) for n, lines in pages.items() for line in lines
            if line["kind"] == "body" and line.get("at") and not 120 < line["at"][1] < 880]
    where: dict[tuple, set] = {}            # the text with its height on the page, and the next step up and down
    for n, line in near:
        for form in _same_on_each_page(line["text"], n):
            for step in (-1, 0, 1):
                where.setdefault((form, line["at"][1] // 10 + step), set()).add(order[n])
    for n, line in near:
        for form in _same_on_each_page(line["text"], n):
            found, i = where[form, line["at"][1] // 10], order[n]
            if len(found) >= min(3, max(2, len(pages))) and not found.isdisjoint((i - 2, i - 1, i + 1, i + 2)):
                line["kind"] = "margin"
                break
    margin = [(n, line) for n, lines in pages.items() for line in lines if line["kind"] == "margin"]
    count = Counter(form for n, form in {(n, form) for n, line in margin for form in _same_on_each_page(line["text"], n)})
    for n, line in margin:
        if not _PAGE_NUMBER.search(line["text"]) and all(count[form] == 1 for form in _same_on_each_page(line["text"], n)):
            line["kind"] = "once"


def own_text(lines: list[dict]) -> str:
    """The text of the file for a page that the model failed on. A running header
    or footer is left out, but not on a page without a sentence: on a drawing it
    is the title line."""
    drawing = not any(lines[i]["kind"] == "body" for i in _sentences(lines))
    return "\n".join(line.get("own", line["text"]) for line in lines if line["kind"] in ("body", "once")
                     or drawing and line["kind"] == "margin" and not _PAGE_NUMBER.search(line["text"]))
