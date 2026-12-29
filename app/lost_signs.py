"""Has the model left out the sign in front of a number?

"σ ≤ 36 MPa" and "σ 36 MPa" have the same words, so coverage finds the line in the page.
Here each number of the line that has a sign (≤ ≥ < > ± ≈) is looked up in the page together
with the word or number beside it. The same for Δ in front of a letter and Ω behind a
number. Without anything beside it, a number proves nothing. A minus sign: see changed_numbers.
"""
from __future__ import annotations

import bisect
import html
import itertools
import re
import unicodedata

GREEK = {name: chr(0x3B1 + i) for i, name in enumerate(
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho - sigma tau upsilon phi chi psi omega".split())
    if name != "-"}
_NAME = {sign: name for name, sign in GREEK.items()} | {"µ": "mu", "ϕ": "phi", "ϵ": "epsilon"}
_LATEX = {**GREEK, **{name.capitalize(): sign.upper() for name, sign in GREEK.items()}, "varepsilon": "ε", "varphi": "φ",
          **dict.fromkeys(("le", "leq", "leqslant", "leqq"), "≤"), **dict.fromkeys(("ge", "geq", "geqslant", "geqq"), "≥"),
          "lt": "<", "gt": ">", "pm": "±", "approx": "≈", "sim": "≈", "simeq": "≈"}
_COMMAND = re.compile(r"\\([A-Za-z]+)|\\[,;:! ]")
_TAG = re.compile(r"</?[A-Za-z][^<>]{0,1000}>")
_LOWERED = re.compile(r"\s{0,4}[_^]\s{0,4}\{?|</?su[bp]\b[^<>]*>", re.I)       # "x_{max}" is "xmax" in the file
_SAME = str.maketrans("∆△⩽≦⩾≧∼≅", "ΔΔ≤≤≥≥≈≈")
_TWO_SIGNS = re.compile(r"(<\s?=)|(>\s?=)|(\+\s?/\s?[-\u2212]|\+[-\u2212](?=\s?\d))|((?<!~)~(?=\s?\d))")
_OHM = re.compile(r"(?<=\d)(\s{0,4}[kKMmGμ]?)\s{0,4}(?:Ω|ohms?\b)", re.I)
_TOKEN = re.compile(r"([≤≥<>±≈¤]|Δ(?=\s?[A-Za-z]))|(\d+(?:[.,]\d+)*|\.\d+)|([^\W\d_]+)")
_ANY = re.compile(r"[≤≥<>±≈∆△ΔΩ\u2126⩽≦⩾≧∼≅]|\+\s?/\s?[-\u2212]")
_IN_WORDS = {"than", "most", "least", "about", "approximately", "minus", "delta"}
_BESIDE = 5
_MAX_PLACES = 100


def _plain(text: str) -> str:
    text = _COMMAND.sub(lambda m: f" {_LATEX.get(m[1], '')} ", re.sub(r"\\([<>])", r"\1", text).replace("{,}", ",").replace("$", " "))
    text = unicodedata.normalize("NFKC", html.unescape(_TAG.sub(" ", text))).translate(_SAME)
    text = _TWO_SIGNS.sub(lambda m: "≤" if m[1] else "≥" if m[2] else "±" if m[3] else "≈", text)
    return _OHM.sub(r"\1 ¤ ", text)


def _tokens(text: str) -> list[tuple[str, str, str]]:
    """(word or number, its sign, how it is written)."""
    found, sign, said = [], "", ""
    for match in _TOKEN.finditer(text):
        if match[1] == "¤":
            if found:
                found[-1] = (found[-1][0], "Ω", found[-1][2])
        elif match[1]:
            sign = match[1]
        else:
            written = match[0]
            token = written.replace(",", "") if match[2] else _NAME.get(written.casefold(), written.casefold())
            fits = sign and bool(match[2]) == (sign != "Δ")
            found.append((token, sign if fits else f"({said})" if said in _IN_WORDS else "", written))
            sign, said = "", token
    return found


def _written(tokens: list, at: int) -> str:
    token, sign, text = tokens[at]
    if sign == "Ω" and not token[0].isdigit() and at:
        return f"{tokens[at - 1][2]} {text}Ω"
    return text + " Ω" if sign == "Ω" else sign + text if sign == "Δ" else f"{sign} {text}" if sign and sign[0] != "(" else text


def may_have(line: str) -> bool:
    return bool(_ANY.search(line))


class Signs:
    """The signs on one page of the answer."""

    def __init__(self, text: str):
        joined = re.sub("[{}]", "", _LOWERED.sub("", text))
        self.pages = []
        for tokens in map(_tokens, map(_plain, dict.fromkeys((text, joined)))):
            words, beside = [token for token, _, _ in tokens], {}
            for i, (a, b) in enumerate(zip(words, words[1:])):
                beside.setdefault((a, b), []).append(i)         # the place of the first of the two
            starts = list(itertools.accumulate((len(word) + 1 for word in words), initial=0))
            self.pages.append((tokens, f" {' '.join(words)} ", starts, beside))

    def lost(self, line: str) -> list[dict]:
        """[{"file", "answer"}] for each sign of the line that the page does not have at this place."""
        tokens = _tokens(_plain(line))
        signs = [i for i, (_, sign, _) in enumerate(tokens) if sign and sign[0] != "("]
        if not signs or len(tokens) < 2:
            return []
        places = [[(page, start + i) for i in signs] for page, start in self._whole(tokens)]
        if places:
            return min((_changes(tokens, signs, place) for place in places), key=len)
        there = [self._beside(tokens, i) for i in signs]
        return [change for i, found in zip(signs, there) if found
                for change in min((_changes(tokens, [i], [place]) for place in found), key=len)]

    def _whole(self, line: list):
        """The places where all words and numbers of the line stand one after the other."""
        text, n = f" {' '.join(token for token, _, _ in line)} ", 0
        for tokens, page, starts, _ in self.pages:
            at = page.find(text)
            while at >= 0 and n < _MAX_PLACES:
                yield tokens, bisect.bisect_left(starts, at)
                n, at = n + 1, page.find(text, at + 1)

    def _beside(self, line: list, i: int) -> list:
        """The places of this number with the most of the words beside it. None when there are too many."""
        best, there, token = 1, [], line[i][0]
        for tokens, _, _, beside in self.pages:
            before = [at + 1 for at in beside.get((line[i - 1][0], token), ())] if i else []
            after = beside.get((token, line[i + 1][0]), ()) if i + 1 < len(line) else ()
            if len(before) + len(after) > _MAX_PLACES:
                return []
            for at in {*before, *after}:
                size = _same(line, i, tokens, at, -1) + _same(line, i, tokens, at, 1)
                if size >= best:
                    there, best = [*(there if size == best else []), (tokens, at)], size
        return there


def _changes(line: list, signs: list[int], place: list) -> list[dict]:
    out = []
    for i, (tokens, at) in zip(signs, place):
        there, said = tokens[at][1], f"({line[i - 1][0]})" if i else ""       # "than ±10": the word stands there without a sign too
        if there == line[i][1] or there[:1] == "(" and there != said:
            continue
        answer = _written(tokens, at)
        if line[i][1] == "Ω" and not line[i][0][0].isdigit() and at:
            answer = f"{tokens[at - 1][2]} {answer}"
        out.append({"file": _written(line, i), "answer": answer})
    return out


def _same(line: list, i: int, page: list, at: int, step: int) -> int:
    """How many words and numbers on this side are the same, one after the other."""
    n = 0
    while n < _BESIDE:
        a, b = i + step * (n + 1), at + step * (n + 1)
        if not (0 <= a < len(line) and 0 <= b < len(page)) or line[a][0] != page[b][0]:
            break
        n += 1
    return n
