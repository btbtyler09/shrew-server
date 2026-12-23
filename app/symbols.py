"""Signs that Office files store as a letter in a symbol font.

"Ω" is the letter W in the font Symbol, and the arrow that PowerPoint makes of
"-->" is the letter à in Wingdings. Without that font the letter is shown.
"""

from __future__ import annotations

import html
import re

_SYMBOL = dict(zip("ABCDEFGHIKLMNOPQRSTUWXYZabcdefghiklmnopqrstuwxyz",
                   "ΑΒΧΔΕΦΓΗΙΚΛΜΝΟΠΘΡΣΤΥΩΞΨΖαβχδεφγηικλμνοπθρστυωξψζ"))
_SYMBOL |= {"j": "φ", "J": "ϑ", "V": "ς", "v": "ϖ", "£": "≤", "³": "≥", "±": "±", "´": "×", "¸": "÷", "¹": "≠", "»": "≈", "º": "≡",
            "¥": "∞", "°": "°", "·": "•", "®": "→", "¬": "←", "\xad": "↑", "¯": "↓", "Þ": "⇒", "Û": "⇔", "å": "∑", "Ö": "√",
            "¶": "∂", "ò": "∫", "D": "Δ", "Æ": "∅", "Î": "∈", "\"": "∀", "~": "∼", "^": "⊥", "Ð": "∠", "²": "″", "¢": "′"}
_WINGDINGS = {"ü": "✓", "û": "✗", "þ": "☑", "ý": "☒", "¨": "☐", "o": "☐", "x": "☒", "à": "→", "ß": "←", "á": "↑", "â": "↓",
              "è": "➔", "ð": "⇨", "ó": "⬄", "l": "●", "n": "■", "§": "▪", "Ø": "➢", "q": "❑", "v": "❖", "J": "☺", "L": "☹"}
_SIGNS = {"symbol": _SYMBOL, "wingdings": _WINGDINGS}
_SAME = set(" \t\n0123456789.,;:()[]{}<>=+-/%|!?&_")       # the same in Symbol


def text(font: str | None, stored: str) -> str:
    """The text as the reader sees it. Text with a letter that is no known sign stays."""
    signs = _SIGNS.get((font or "").strip().lower())
    if not signs or not stored:
        return stored
    out = []
    for c in stored:
        c = chr(ord(c) - 0xF000) if 0xF020 <= ord(c) <= 0xF0FF else c
        if c in signs:
            out.append(signs[c])
        elif c.isspace() or signs is _SYMBOL and c in _SAME:
            out.append(c)
        else:
            return stored
    return "".join(out)


_FONTS = rb"(Symbol|Wingdings)"
_REST = rb"((?:(?!</?%s:(?:rPr|t|r|p)\b).){0,2000}</%s:rPr>\s*<%s:t\b[^<>]*>)([^<]*)(?=</%s:t>)"
_WORD = re.compile(rb'(<w:rFonts\b[^<>]*")' + _FONTS + rb'("[^<>]*/>)' + _REST % ((b"w",) * 4), re.S)
_SLIDE = re.compile(rb'(<a:(?:latin|sym)\b[^<>]*typeface=")' + _FONTS + rb'("[^<>]*/>)' + _REST % ((b"a",) * 4), re.S)


_INSERTED = re.compile(rb'<w:sym\b[^<>]*w:font="' + _FONTS + rb'"[^<>]*w:char="([0-9A-Fa-f]{4})"[^<>]*/>')


def with_signs(xml: bytes) -> bytes:
    """The XML of a Word file or a slide with these letters written as signs."""
    def sign(m):
        stored = html.unescape(m[5].decode("utf-8"))
        shown = text(m[2].decode(), stored)
        # Beside a normal font, PowerPoint names the symbol font for one sign only.
        if shown == stored or m[1].startswith(b"<a:sym") and (len(stored.strip()) != 1 or stored.strip().isascii()):
            return m[0]
        rest = re.sub(rb'<a:sym\b[^<>]*"' + _FONTS + rb'"[^<>]*/>', b"", m[4])
        return rest + html.escape(shown, quote=False).encode("utf-8")
    def inserted(m):
        stored = chr(int(m[2], 16))
        shown = text(m[1].decode(), stored)
        return m[0] if shown == stored else b"<w:t>" + html.escape(shown, quote=False).encode("utf-8") + b"</w:t>"
    if b"Symbol" not in xml and b"Wingdings" not in xml:
        return xml
    return _SLIDE.sub(sign, _WORD.sub(sign, _INSERTED.sub(inserted, xml)))
