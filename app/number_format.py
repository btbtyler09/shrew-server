"""A number or text as its Excel number format shows it.

The format can say more than the stored value: a unit, a sign, a word, the dashes
of a part number. The rules, in this order:

- No digit is taken away: 1234.56 with the format ``#,##0`` stays 1234.56. A value
  that is shown divided by 1000 keeps its full number, without the "k".
- A word instead of a number is taken: "< 0.05", "none", "yes".
- No thousands separators.
"""

from __future__ import annotations

import operator
import re
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache

# A width ("_)") and a fill ("* ") show nothing of their own.
_TOKEN = re.compile(r"""
    "(?P<quoted>[^"]*)" | \\(?P<escaped>.) | [_*]. | \[(?P<bracket>[^\]]*)\] | (?P<end>;)
  | (?P<fraction>(?:[0#?]+\s+)?[0#?]+\s*/\s*[0-9#?]+)
  | (?P<number>General | [0#?](?:[0#?.,]*[0#?])?(?P<scale>,*)(?:E[+-]0+)?)
  | (?P<other>.)""", re.X | re.S | re.I)
_CONDITION = re.compile(r"(<=|>=|<>|<|>|=)\s*(-?\d+(?:\.\d+)?)$")
_COMPARE = {"<=": operator.le, ">=": operator.ge, "<>": operator.ne, "<": operator.lt, ">": operator.gt, "=": operator.eq}
_SPACES = " \u00a0\u202f"
_NO_WORD = _SPACES + "-–(),.:;_'"          # alone beside a number, these say nothing
_CURRENCY = "$€£¥"
_MAX_CODE = 1000                            # Excel allows about 250 characters


@dataclass(frozen=True)
class Section:
    """One part of a format, between semicolons."""
    condition: tuple[str, float] | None
    parts: tuple[tuple[str, str], ...]      # (kind, text): text, sign, number, currency, value (@)
    percent: bool = False
    scaled: bool = False                    # shown divided by 1000

    def numbers(self) -> list[str]:
        return [text for kind, text in self.parts if kind == "number"]

    def beside(self) -> tuple[str, str]:
        """The words before and after the number."""
        at = next(i for i, (kind, _) in enumerate(self.parts) if kind == "number")
        found = []
        for part in (self.parts[:at], self.parts[at + 1:]):
            text = "".join(t for kind, t in part if kind == "text" or kind == "sign" and t not in "()")
            found.append(text if text.strip(_NO_WORD) and not self.scaled else "")
        return found[0].lstrip(_SPACES + "-"), found[1].rstrip(_SPACES + "-")

    def currency(self) -> tuple[str, str]:
        """The currency before and after the number."""
        at = next(i for i, (kind, _) in enumerate(self.parts) if kind == "number")
        return tuple(next((t for kind, t in part if kind == "currency"), "") for part in (self.parts[:at], self.parts[at + 1:]))


@lru_cache(maxsize=1024)
def _sections(code: str) -> list[Section]:
    def new():
        return {"condition": None, "parts": [], "percent": False, "scaled": False}
    found, now = [], new()
    if len(code) > _MAX_CODE:
        return []
    for m in _TOKEN.finditer(code + ";"):
        text, parts = m[0], now["parts"]
        if m["end"]:
            found.append(Section(**{**now, "parts": tuple(parts)}))
            now = new()
        elif m["quoted"] is not None or m["escaped"]:
            text = m["escaped"] or m["quoted"] or ""
            # One bracket of a pair stands for a negative amount, also in "($".
            opens, closes = "(" in text and ")" not in text, ")" in text and "(" not in text
            text = text.replace("(", "", 1) if opens else text.replace(")", "", 1) if closes else text
            parts += [("sign", "(")] * opens
            if text.strip() and text.strip() in _CURRENCY:
                parts.append(("currency", text.strip()))
            elif text:
                parts.append(("sign" if text == "-" else "text", text))
            parts += [("sign", ")")] * closes
        elif m["bracket"] is not None:
            condition = _CONDITION.match(m["bracket"])
            if condition:
                now["condition"] = condition[1], float(condition[2])
            elif m["bracket"].startswith("$") and m["bracket"][1:].split("-")[0]:
                parts.append(("currency", m["bracket"][1:].split("-")[0]))
        elif m["fraction"]:
            parts.append(("number", "General"))
        elif m["number"]:
            now["scaled"] |= bool(m["scale"])
            # "# ##0": a blank between the digits is a thousands separator.
            if len(parts) > 1 and parts[-1][0] == "sign" and parts[-1][1] in _SPACES and parts[-2][0] == "number" \
                    and re.search("[#?]", parts[-2][1]):
                parts.pop()
                text = parts.pop()[1] + text
            parts.append(("number", text))
        elif m["other"]:
            if text == "%":
                now["percent"] = True
            elif text == "@":
                parts.append(("value", text))
            elif text in _CURRENCY:
                parts.append(("currency", text))
            elif not text.isalnum() and text not in ".,_*\"\\[]":
                parts.append(("sign", text))
    return found


def _for_number(value, sections: list[Section]) -> tuple[Section | None, bool]:
    """(the section for this value, is it one for negative values only)."""
    sections = [s for s in sections[:3] if not any(kind == "value" for kind, _ in s.parts)]
    if any(s.condition for s in sections):
        for n, s in enumerate(sections):
            if _COMPARE[s.condition[0]](value, s.condition[1]) if s.condition else (
                    n != 1 or len(sections) < 3 or value < 0):
                return s, False
        return None, False
    n = 1 if value < 0 else 2 if value == 0 else 0
    if n < len(sections):
        return sections[n], n == 1
    return (sections[0] if sections else None), False


def _filled(digits: str, section: Section) -> str | None:
    """The digits of a whole number in a pattern with more than one group: 000-0000."""
    groups = section.numbers()
    if not digits.isdigit() or section.percent or any(re.search(r"[^0#?]", g) for g in groups):
        return None
    if len(digits) < sum(map(len, groups)) and re.search("[#?]", "".join(groups)):
        return None
    digits = digits.zfill(sum(map(len, groups)))
    out, end = [], len(digits)
    for kind, text in reversed(section.parts):
        if kind == "number":
            start = end - len(text)
            groups.pop()
            out.append(digits[start if groups else 0:end])
            end = start
        else:
            out.append(text)
    return "".join(reversed(out)).strip()


def number(value, plain: str, code: str) -> str:
    """The number as its format shows it. ``plain`` is all digits of its absolute value."""
    section, for_negative = _for_number(value, sections := _sections(code))
    minus = "-" if value < 0 else ""
    if section is None or not section.parts:
        return minus + plain
    groups = section.numbers()
    if not groups:
        words = "".join(text for kind, text in section.parts if kind in ("text", "sign")).strip()
        if not re.search(r"[^\W_]", words):
            return minus + plain
        # "yes";;"no" says what the value means. One word for all values does not.
        return words if len(sections) > 1 else f"{words} [stored value: {minus}{plain}]"
    if len(groups) > 1:
        return minus + (_filled(plain, section) or plain)

    text, pattern = plain, groups[0]
    if section.percent:
        text = format((Decimal(plain) * 100).normalize(), "f")
    if re.fullmatch("0{2,}", pattern):
        text = text if "." in text else text.zfill(len(pattern))
    decimals = re.search(r"\.(0+)", pattern)
    if decimals and "e" not in pattern.lower():
        whole, _, part = text.partition(".")
        text = f"{whole}.{part.ljust(len(decimals[1]), '0')}"
    text += "%" if section.percent else ""
    first, last = section.currency()
    if first:
        text = first + (" " if first[-1].isalpha() else "") + text
    if last:
        text = f"{text} {last}"
    before, after = section.beside()
    text = f"{before}{text}{after}"
    if not minus:
        return text
    signs = [t for kind, t in section.parts if kind == "sign"]
    if for_negative and "(" in signs and ")" in signs:
        return f"({text})"
    # "5 below" says that it is negative, if the positive value has other words.
    words = for_negative and re.search(r"[^\W_]", before + after) and "-" not in signs and (
        not sections[0].numbers() or sections[0].beside() != (before, after))
    return text if words else minus + text


def words(value: str, code: str) -> str:
    """A text as its format shows it: ``@" (checked)"`` adds a word."""
    section = next((s for s in reversed(_sections(code)) if any(kind == "value" for kind, _ in s.parts)), None)
    if section is None or len(section.parts) == 1:
        return value
    return "".join(value if kind == "value" else text for kind, text in section.parts if kind != "number").strip()
