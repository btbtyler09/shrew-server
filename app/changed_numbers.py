"""Has the model written a number with another point, comma, minus sign or unit?

The words of "1.5" and "1,5" are the same, and "1.5" and "15" are the same letter for
letter. So coverage finds the line in the page, and the changed number passes. Here each
number of the line is compared as it is written, in the place where the line stands.
"""
from __future__ import annotations

import html
import re
import unicodedata

_MINUS = "-\u2010\u2011\u2012\u2013\u2014\u2212"
# Not the numbers in a name: "m2", "x20".
_NUMBER = re.compile(r"(?<![^\W_])(?<!\d[.,])(?:\d+(?:[.,]\d+)*|\.\d+)")
_WIDE = re.compile(r"\d+(?:\s*[.,]\s*\d+|[ '’]\d{3}(?!\d))+")     # "1 . 5", "1 250", "1'250"
_THOUSANDS = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")
_SIGN = re.compile(rf"(?:^|[\s(\[=,;:|<>])([{_MINUS}])$")
_UNIT = re.compile(r"\s*([^\W\d_]+)")

_TAG = re.compile(r"</?[A-Za-z][^<>]{0,1000}>")
_RAISED = re.compile(r"\s*\^\s*\{?([^{}\s]*)\}?|</?su[pb]\b[^<>]*>", re.I)
_ESCAPED = re.compile(r"\\([_*#\[\]()~`%&$.-])")
_LATEX_SPACE = re.compile(r"\\[,;:! ]|~|\\[A-Za-z]+")
_POINT_ALONE = re.compile(r"(?<=\d)\s+\.\s*(?=\d)|(?<=\d)\s*\.\s+(?=\d)")
_MAX_PLACES = 50


def _written(text: str) -> str:
    """The text with its points, commas and signs, but without the marks of LaTeX and HTML."""
    text = re.sub(r"\{([.,])\}", r"\1", text or "").replace("$", "")
    text = _TAG.sub(" ", _LATEX_SPACE.sub(" ", _ESCAPED.sub(r"\1", text)))
    return unicodedata.normalize("NFKC", html.unescape(text))


def _form(number: str) -> str:
    """The pattern for a number in the page: "1,250" can be "1250", but "1.5" is not "15" or "1,5"."""
    whole, point, rest = number.partition(".")
    if _THOUSANDS.fullmatch(number) or whole.isdecimal():
        digits = whole.replace(",", "")
        start = "".join(("[, '’]?" if i and (len(digits) - i) % 3 == 0 else "") + d for i, d in enumerate(digits))
    else:
        start = whole.replace(",", r"(?:\s*,\s*|\s+)")          # "100,50.0" can be two cells
    if point and whole in ("", "0"):
        start = "0?"
    rest = re.sub("[.,]", lambda m: r"\." if m[0] == "." else r"(?:\s*,\s*|\s+)", point + rest)
    return rf"(?<!\d)(?<!\d\.){start}{rest}(?!\d)(?!\.\d)"


def _letters(text: str) -> tuple[str, list[int]]:
    """The letters and digits alone, and the place of each one in the text."""
    found = [(low, i) for i, c in enumerate(text) if c.isalnum() for low in c.casefold() if low.isalnum()]
    return "".join(c for c, _ in found), [i for _, i in found]


def _numbers(line: str) -> list[tuple[str, int]]:
    """(number, its place). "100,50.0" is two numbers; "1,250", "1,5" and "1.250,50" are one."""
    found = []
    for match in _NUMBER.finditer(line):
        number, at = match[0], match.start()
        whole = _THOUSANDS.fullmatch(number) or number.count(",") == 1 and "." not in number.split(",")[1]
        for part in [number] if whole else number.split(","):
            found.append((part, at))
            at += len(part) + 1
    return found


class Page:
    """The text of one page of the answer."""

    def __init__(self, text: str):
        plain = _written(text)
        # Once more with "12.5^{1}" as "12.51", as the file has it, and "1 . 5" as "1.5".
        raised = _POINT_ALONE.sub(".", _written(_RAISED.sub(lambda m: m[1] or "", text or "")))
        self.text = plain if raised == plain else f"{plain}\n\n{raised}"
        self.letters, self.at = _letters(self.text)

    def _places(self, line: str) -> list[str]:
        """The parts of the page with the letters and digits of the line. When it is not found as
        a whole (a formula in it is written in another way) or too often, the whole page counts."""
        letters, places, start = _letters(line)[0], [], -1
        while letters and len(places) <= _MAX_PLACES and (start := self.letters.find(letters, start + 1)) >= 0:
            first, last = self.at[start], self.at[start + len(letters) - 1]
            places.append(self.text[max(first - 3, 0):last + 4])
        return places if 0 < len(places) <= _MAX_PLACES else [self.text]

    def changed(self, line: str) -> list[dict]:
        """[{"file", "answer"}] for each number of the line that is written in another way.
        "answer" is None when the number in the answer is not found."""
        line = _written(line)
        numbers = []
        for number, at in _numbers(line):
            sign = _SIGN.search(line[max(at - 2, 0):at])
            wide = next((w[0] for w in _WIDE.finditer(line) if w.start() <= at < w.end()), None)
            numbers.append((number, sign[1] if sign else "", wide))
        if not numbers:
            return []
        best = None
        for place in self._places(line):
            bad = [(place, number, sign) for number, sign, wide in numbers if not self._has(place, number, sign, wide)]
            if best is None or len(bad) < len(best):
                best = bad
        return [{"file": sign + number, "answer": self._reading(place, number, sign)} for place, number, sign in dict.fromkeys(best)]

    @staticmethod
    def _has(place: str, number: str, sign: str, wide: str | None) -> bool:
        before = rf"[{_MINUS}]\s*" if sign else ""
        forms = [number]
        if wide:                            # the gaps can be in the file only
            forms += [re.sub(r"\s", "", wide), re.sub(r"[\s'’]", "", wide)]
        return any(re.search(before + _form(form), place) for form in forms)

    @staticmethod
    def _reading(place: str, number: str, sign: str) -> str | None:
        digits = "[.,' ]*".join(re.sub(r"\D", "", number))
        found = re.search(rf"(?:(?<![^\s(\[=,;:|<>])[{_MINUS}])?(?<!\d){digits}(?!\d)", place)
        return found[0] if found and found[0] != sign + number else None

    def changed_units(self, line: str, units: frozenset) -> list[dict]:
        """The same for "0.1405 mm" in the file and "0.1405 in" in the answer."""
        line, found = _written(line), []
        for match in _NUMBER.finditer(line):
            unit = _UNIT.match(line, match.end())
            if not unit or unit[1].casefold() not in units:
                continue
            here = {m[1]: m[0] for m in re.finditer(_form(match[0]) + _UNIT.pattern, self.text)}
            if here and unit[1].casefold() not in {name.casefold() for name in here}:
                found.append({"file": line[match.start():unit.end()], "answer": next(iter(here.values()))})
        return found


def _only_a_point_more(change: dict) -> bool:
    """"15" in the file and "1.5" in the answer: the same digits and sign, and a point."""
    file, answer = change["file"], change["answer"] or ""
    return not re.search("[.,]", file) and bool(re.search(r"\d[.,]\d", answer)) and re.sub("[.,]", "", answer) == file


def without_lost_points(lines: list[str], found: list[dict]) -> tuple[list[dict], bool]:
    """(found, True) without the hints that come from a font without a character for the
    point: the file has no point in any number, and the answer has one more in three lines or
    more. Then the answer is right. All other changes in ``found`` stay."""
    lost = [entry for entry in found if any(map(_only_a_point_more, entry.get("numbers") or []))]
    if len(lost) < 3 or any(re.search(r"\d[.,]\d", _written(line)) for line in lines):
        return found, False
    kept = []
    for entry in found:
        if entry in lost:
            numbers = [change for change in entry["numbers"] if not _only_a_point_more(change)]
            entry = {key: value for key, value in entry.items() if key != "numbers"} | ({"numbers": numbers} if numbers else {})
            if not numbers and entry.get("only_numbers"):
                continue
        kept.append(entry)
    return kept, True
