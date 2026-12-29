"""Does the answer say which check boxes and radio buttons of a form are set?

The model writes the marks of some forms and leaves out those of others. Then "Seal is dry" is in the
text, and nobody sees that its box is set. ``labels`` finds the text beside each box of a page, ``lost``
gives the set boxes that have no mark beside this text in the answer. ``write`` puts the mark into the text
when the page shows it and its place is without doubt.
"""
from __future__ import annotations

import bisect
import html
import re
import unicodedata

EMPTY, CHECKED, CHOSEN = "☐", "☒", "◉"
_MOST = 1000            # boxes of one page that get a label
_MOST_PLACES = 5000     # places of one label in the answer
_NEAR = 25.0            # points between a box and its label
_ROW = 6.0              # points between the middles of the boxes of one line
_GAP = 15.0             # points: a wider gap ends the label

# --- the page ----------------------------------------------------------------------------------------------------


def labels(chars: list[tuple[float, float, float, str, int]], boxes: list[dict]) -> list[dict]:
    """``chars``: (left, middle of its height, right, character, number of its line) in points of the page as it is shown, y downwards.
    A character after a space has it in front: " a".
    ``boxes``: {"at": (left, top, right, bottom), "on", "radio"}. Returns {"on", "radio", "label", "row", "marks", "line"} for
    each box in reading order. "row": the text at the left end of the line when it is not the label, "Is the pit dry?"
    for "Yes". "marks": the boxes of the line as they are set, for boxes in columns far from the text."""
    boxes = sorted(boxes[:_MOST], key=lambda b: b["at"][1] + b["at"][3])
    chars = sorted((c for c in chars if c[3].strip()), key=lambda c: c[1])
    of_line: dict[int, list] = {}
    for char in sorted(chars):
        of_line.setdefault(char[4], []).append(char)
    heights, middles = [c[1] for c in chars], [(b["at"][1] + b["at"][3]) / 2 for b in boxes]
    found = []
    for box, middle in zip(boxes, middles):
        left, top, right, bottom = box["at"]
        near = min(max(4.0, (bottom - top) / 2), 8.0)
        window = chars[bisect.bisect_left(heights, middle - near):bisect.bisect_right(heights, middle + near)]

        def nearest(fits, gap) -> list:
            """The characters that fit, of the line of text that is the nearest to the box."""
            here = [c for c in window if fits(c)]
            if not here:
                return []
            line = min(here, key=lambda c: gap(c) + 3 * abs(c[1] - middle))[4]
            return [c for c in of_line[line] if fits(c) and abs(c[1] - middle) <= near + 6]
        beside = [b for b in boxes[bisect.bisect_left(middles, middle - near):bisect.bisect_right(middles, middle + near)]]
        starts, ends = sorted(b["at"][0] for b in beside), sorted(b["at"][2] for b in beside)
        after, before = bisect.bisect_right(starts, left), bisect.bisect_left(ends, right) - 1
        stop = starts[after] if after < len(starts) else float("inf")
        start = ends[before] if before >= 0 else float("-inf")
        behind = _run(nearest(lambda c: right - 1 <= c[0] and c[2] <= stop + 1, lambda c: c[0] - right))
        ahead = _run(nearest(lambda c: start - 1 <= c[0] and c[2] <= left + 1, lambda c: left - c[2]), backwards=True)
        far = _run(nearest(lambda c: c[0] < starts[0], lambda c: c[0] / 100), limit=3 * _GAP)
        if behind and re.fullmatch(r"\(?(\d{1,3}[a-z]?|[a-z]|[ivx]{1,4})[.)]?|\W+", "".join(c[3] for c in ahead).strip(), re.I):
            ahead = []                                  # "3. [x] Seal is dry"
        found.append((box, sorted(beside, key=lambda b: b["at"][0]), (behind, behind[0][0] - right if behind else None),
                      (ahead, left - ahead[-1][2] if ahead else None), far))
    # Text at both sides, both near: the other boxes of the page show at which side their labels are.
    def side(after: float | None, before: float | None) -> int:
        """1: the label is at the right for sure. -1: at the left. 0: not sure."""
        after, before = (4 * _NEAR if gap is None else max(gap, 1.0) for gap in (after, before))
        return (2 * after < before and after <= _NEAR) - (2 * before < after and before <= _NEAR)
    votes = sum(side(after, before) for _, _, (_, after), (_, before), _ in found)
    out, row_no, row_at = [], 0, None
    for (box, beside, (behind, after), (ahead, before), far), middle in zip(found, middles):
        if row_at is not None and middle - row_at > _ROW:
            row_no, row_at = row_no + 1, None
        row_at = middle if row_at is None else row_at
        at_right = (side(after, before) or votes) >= 0
        run, gap = (behind, after) if at_right else (ahead, before)
        if gap is None or gap > _NEAR:
            run, gap = (ahead, before) if at_right else (behind, after)
        label = _text(run) if gap is not None and gap <= _NEAR else ""
        row, marks = _text(far), ""
        if not label and len(beside) == 1:
            label = row
        elif not label and row:
            marks = " ".join(EMPTY if not b["on"] else CHOSEN if b["radio"] else CHECKED for b in beside)
        out.append((row_no, box["at"][0], {"on": box["on"], "radio": box["radio"], "label": label,
                                           "row": "" if row == label else row, "marks": marks, "line": row_no,
                                           **({"drawn": True} if box.get("drawn") else {})}))
    return [box for *_, box in sorted(out, key=lambda b: b[:2])]


def _run(chars: list, backwards: bool = False, limit: float = _GAP) -> list:
    """The characters up to the first wide gap, from the left, or from the right."""
    if backwards:
        for i in range(len(chars) - 1, 0, -1):
            if chars[i][0] - chars[i - 1][2] > limit:
                return chars[i:]
        return chars
    for i in range(1, len(chars)):
        if chars[i][0] - chars[i - 1][2] > limit:
            return chars[:i]
    return chars


def _text(run: list) -> str:
    text = "".join(c[3] for c in run)[:300]
    return " ".join(re.sub(r"[.\u2026_\s]{4,}", " ", text).strip(" .:_").split()) if re.search(r"\w", text) else ""


# --- the answer --------------------------------------------------------------------------------------------------

_S, _W, _E = "\ue001", "\ue002", "\ue003"           # a mark, a sign that is a mark only beside a label, an empty box
_SIGNS = str.maketrans({**dict.fromkeys("☒☑✓✔✅⊠⊗◉⦿⊙🗹🗷🗸🔘\uf0fe\uf0fd\uf052\uf053", f" {_S} "),
                        **dict.fromkeys("■●◼⬛✗✘✕✖×⬤\uf0fc\uf0fb", f" {_W} "),
                        **dict.fromkeys("☐□◻⬜❏❑▢○◯\uf0a8\uf06f\uf0a3", f" {_E} ")})
_LATEX = {**dict.fromkeys(("boxtimes", "checkmark", "CheckedBox", "XBox", "odot", "otimes"), _S),
          **dict.fromkeys(("blacksquare", "bullet", "times"), _W), **dict.fromkeys(("square", "Box", "Square", "bigcirc"), _E)}
_COMMAND = re.compile(r"\\([A-Za-z]+)")
_BRACKETS = re.compile(r"\[ ?([xX\ue001\ue002]) ?\]|\( ?([xX\ue001\ue002]) ?\)|(\[ {0,3}\]|\( {0,3}\))")
_CHECKED = re.compile(r"(?<![\w-])checked(?!\s*=\s*[\"']?false)", re.I)
_SAID = {"checked", "selected", "ticked"}
_NUMBER = re.compile(r"\d{1,3}|[a-wyz]|[ivx]{2,4}")
_INPUT = re.compile(r"<input\b([^<>]{0,300})>", re.I)
_NEW_LINE = re.compile(r"</?(?:tr|p|br|li|div|table|thead|tbody|h\d)\b[^<>]{0,300}>", re.I)
_TAG = re.compile(r"</?[A-Za-z][^<>]{0,300}>")
_TOKEN = re.compile(r"[\ue001-\ue003]|\n|[^\W_]+")


def _tokens(text: str) -> list[str]:
    """Words, marks and ends of lines."""
    text = re.sub("[\ue001-\ue003]", "", html.unescape(text))
    text = _INPUT.sub(lambda m: f" {_S if _CHECKED.search(m[1]) else _E} ", text)
    text = _TAG.sub(" ", _NEW_LINE.sub("\n", text)).translate(_SIGNS)
    text = _COMMAND.sub(lambda m: f" {_LATEX.get(m[1], '')} ", re.sub(r"\\([\[\]()])", r"\1", text))
    text = _BRACKETS.sub(lambda m: f" {_E if m[3] else _S} ", text)
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


class _Answer:
    def __init__(self, text: str):
        tokens = _tokens(text)
        self.marks = tokens.count(_S)
        self.words, self.line_of, self.lines, line = [], [], [], []
        for token in [*tokens, "\n"]:
            if token != "\n":
                line.append(len(self.words))
                self.words.append(token)
                self.line_of.append(len(self.lines))
            elif line:
                self.lines.append((line[0], line[-1]))
                line = []
        # The letters without spaces: the file and the model divide words in different ways. Where each word starts and ends:
        self.starts, self.ends, at, parts = {}, {}, 0, []
        for i, word in enumerate(self.words):
            if word in (_S, _W, _E):
                word = "\n"                             # no label goes over a mark
            self.starts[at], self.ends[at + len(word)] = i, i
            parts.append(word)
            at += len(word)
        self.joined = "".join(parts)

        self.taken = bytearray(len(self.joined))        # the letters that belong to a longer label

    def places(self, label: str) -> list[tuple[int, int]]:
        """The first and the last word of each place of the label. Ask for the longer labels first: "No" does not stand in "No answer"."""
        label = "".join(_words(label))
        out, at = [], self.joined.find(label) if label else -1
        while at >= 0 and len(out) < _MOST_PLACES:
            first, last, end = self.starts.get(at), self.ends.get(at + len(label)), at + len(label)
            if first is not None and last is not None and not (self.taken[at] and self.taken[end - 1]):
                out.append((first, last))
                self.taken[at:end] = b"\1" * len(label)
                at = end - 1
            at = self.joined.find(label, at + 1)
        return out

    def state(self, first: int, last: int) -> str | None:
        """A mark (_S), an empty box (_E), or nothing (None) beside these words."""
        def sign(i: int, line: int) -> str | None:
            """The mark at this place, in the same line or in a line that has only marks."""
            if not 0 <= i < len(self.words):
                return None
            word, here = self.words[i], self.line_of[i]
            if here != line:
                marks = self.words[self.lines[here][0]:self.lines[here][1] + 1]
                return None if set(marks) - {_S, _W, _E} else _E if set(marks) == {_E} else _S
            return _S if word in (_S, _W, "x") else _E if word == _E else None

        def said(start: int, stop: int) -> str | None:
            """The state as a word: "Seal is dry: checked", "Not selected: Seal is dry". Nothing else stands there in the line."""
            word = " ".join(self.words[start:stop]) if stop - start in (1, 2) else ""
            return _S if word in _SAID else _E if word.removeprefix("not ") in _SAID or word.removeprefix("un") in _SAID else None

        top, bottom = self.line_of[first], self.line_of[last]
        before = sign(first - 1, top) or said(self.lines[top][0], first)
        after = sign(last + 1, bottom) or said(last + 1, self.lines[bottom][1] + 1)
        if before is None and first and self.line_of[first - 1] == top and _NUMBER.fullmatch(self.words[first - 1]):
            before = sign(first - 2, top)               # "[x] 3. Seal is dry"
        begins, ends = self.words[self.lines[top][0]] in (_S, _W, _E), self.words[self.lines[bottom][1]] in (_S, _W, _E)
        if begins and ends:
            return _S if _S in (before, after) else before or after
        return after or before if ends else before or after

    def run(self, first: int, last: int) -> list[str]:
        """The marks behind these words in the same line, or in front of them."""
        def marks(i: int, step: int, end: int) -> list[str]:
            out = []
            while i != end + step and (word := self.words[i]) in (_S, _W, _E, "x"):
                out.append(_E if word == _E else _S)
                i += step
            return out[::step]
        return (marks(last + 1, 1, self.lines[self.line_of[last]][1])
                or marks(first - 1, -1, self.lines[self.line_of[first]][0]))


def _words(label: str) -> list[str]:
    return [t for t in _tokens(label) if t not in (_S, _W, _E, "\n")]


def lost(boxes: list[dict], answer: str) -> list[dict]:
    """[{"text": "☒ Seal is dry", "numbers": [{"file": "☒ Seal is dry", "answer": "Seal is dry"}]}] for each set box whose mark is
    not in the answer. No "numbers" when the label is not in the answer too. "write": (mark, label) when nothing is in doubt for ``write``."""
    if not any(box["on"] for box in boxes):
        return []
    page, groups = _Answer(answer), {}
    for i, box in enumerate(boxes):                     # boxes in columns far from their text: the text has all of them
        far = not box["label"] and bool(box["row"])
        groups.setdefault((box["row"] if far else box["label"], far), []).append(i)
    places = {key: page.places(key[0]) for key in sorted(groups, key=lambda key: -len("".join(_words(key[0]))))}
    states = {key: [page.state(*place) for place in places[key]] for key in groups if not key[1]}
    # Marks that stand at no label: the model can have put a mark at another place.
    spare = page.marks - sum(state.count(_S) for state in states.values())
    sure = spare == 0
    out: dict[int, dict] = {}
    for (label, far), group in groups.items():
        if not label or not far:
            continue
        lines: dict = {}
        for i in group:
            lines.setdefault(boxes[i].get("line"), []).append(i)
        runs = [page.run(*place) for place in places[label, far]]
        spare -= sum(run.count(_S) for run in runs)
        for n, line in enumerate(lines.values()):
            wanted = [mark != EMPTY for mark in boxes[line[0]]["marks"].split()]
            mine = [runs[n]] if len(runs) == len(lines) else runs
            if not any(wanted) or any([mark == _S for mark in run] == wanted or len(run) != len(wanted) and run.count(_S) >= sum(wanted)
                                      for run in mine):
                continue
            if spare >= sum(wanted) and not any(mine):
                spare -= sum(wanted)
                continue
            first = next(i for i in line if boxes[i]["on"])
            said = " ".join([label, *(CHECKED if mark == _S else EMPTY for mark in max(mine, key=len, default=[]))])
            text = f"{label} {boxes[first]['marks']}"
            out[first] = {"text": text, **({"numbers": [{"file": text, "answer": said}]} if mine else {})}
    for (label, far), group in groups.items():
        wanted = [i for i in group if boxes[i]["on"]]
        if not label or far or not wanted:
            continue
        here = states[label, far]
        if len(here) == len(group):
            pairs, known = [(i, state) for i, state in zip(group, here) if boxes[i]["on"] and state != _S], True
        else:
            missing = max(0, len(wanted) - here.count(_S))
            state = _E if here and None not in here else None
            pairs, known = [(i, state) for i in wanted[:missing]], missing == len(wanted)
        for i, state in pairs:
            if state is None and spare > 0:
                spare -= 1
                continue
            said = f"{CHOSEN if boxes[i]['radio'] else CHECKED} {label}"
            row = f"{boxes[i]['row']} " if known and len(group) > 1 and boxes[i]["row"] else ""
            out[i] = {"text": row + said, **({"numbers": [{"file": said, "answer": f"{EMPTY} {label}" if state == _E else label}]} if here else {}),
                      **({"write": (said[0], label)} if sure and state is None and len(here) == len(group) == 1 and boxes[i].get("drawn") else {})}
    bare = [i for i, box in enumerate(boxes) if box["on"] and not (box["label"] or box["row"])]
    for i in bare[:max(0, len(bare) - max(0, spare))]:
        out[i] = {"text": CHOSEN if boxes[i]["radio"] else CHECKED}
    return [out[i] for i in sorted(out)]


def write(data: dict, lines: list[str], mark: str, label: str) -> bool:
    """Put the mark in front of the label in the answer of the page (its text and tables), when the label stands there
    once, and once in the lines of the file. True: it is written."""
    parts = re.findall(r"[^\W_]+", label)
    find = re.compile(r"(?<![^\W_])" + r"[^\w<>|\n]{1,6}".join(map(re.escape, parts)) + r"(?![^\W_])", re.I)
    places = [(item, key) for name, keys in (("semantic_chunks", ("content", "title")), ("tables", ("html", "caption")), ("figures", ("caption",)))
              for item in data.get(name) or [] for key in keys if item.get(key)]
    found = [(item, key, m.start()) for item, key in places for m in find.finditer(_TAG.sub(lambda m: "<" * len(m[0]), item[key]))]
    if not parts or len(found) != 1 or found[0][1] not in ("content", "html") or sum(len(find.findall(line)) for line in lines) != 1:
        return False
    item, key, at = found[0]
    item[key] = f"{item[key][:at]}{mark} {item[key][at:]}"
    return True
