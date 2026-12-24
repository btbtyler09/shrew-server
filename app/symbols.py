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
_WINGDINGS |= dict(zip(map(chr, range(0x80, 0x96)), "⓪①②③④⑤⑥⑦⑧⑨⑩⓿❶❷❸❹❺❻❼❽❾❿"))
_WINGDINGS_2 = dict(zip("ijklmnopqrstuvwxyz{|}~", "⓪①②③④⑤⑥⑦⑧⑨⑩⓿❶❷❸❹❺❻❼❽❾❿"))
_WINGDINGS_2 |= {"O": "✗", "P": "✓", "Q": "☒", "R": "☑", "S": "☒", "T": "☒", "£": "☐", "¢": "■"}
_WINGDINGS_3 = dict(zip("fghiklmpqrstuvw", "←→↑↓↖↗↙▲▼△▽◀▶◁▷"))
_WEBDINGS = {"a": "✓", "r": "✗", "c": "☐", "g": "■", "n": "●", "i": "ℹ", "3": "◀", "4": "▶", "5": "▲", "6": "▼"}
_SIGNS = {"symbol": _SYMBOL, "wingdings": _WINGDINGS, "wingdings 2": _WINGDINGS_2, "wingdings 3": _WINGDINGS_3,
          "webdings": _WEBDINGS}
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


_FONTS = rb"(Symbol|Wingdings(?: [23])?|Webdings)"
_REST = rb"((?:(?!</?%s:(?:rPr|t|r|p)\b).){0,2000}</%s:rPr>\s*<%s:t\b[^<>]*>)([^<]*)(?=</%s:t>)"
_WORD = re.compile(rb'(<w:rFonts\b[^<>]*")' + _FONTS + rb'("[^<>]*/>)' + _REST % ((b"w",) * 4), re.S)
_SLIDE = re.compile(rb'(<a:(?:latin|sym)\b[^<>]*typeface=")' + _FONTS + rb'("[^<>]*/>)' + _REST % ((b"a",) * 4), re.S)


_INSERTED = re.compile(rb'<w:sym\b[^<>]*w:font="' + _FONTS + rb'"[^<>]*w:char="([0-9A-Fa-f]{4})"[^<>]*/>')


# Open documents (.odt, .odp): the text names a style, and the style names the font.
_ODF_FACE = re.compile(rb'<style:font-face\b(?=[^<>]*\bstyle:name="([^"]*)")(?=[^<>]*\bsvg:font-family="(?:&apos;|\')?' + _FONTS
                       + rb'(?:&apos;|\')?")[^<>]*>')
_ODF_STYLE = re.compile(rb'<style:style\b(?=[^<>]*\bstyle:name="([^"]*)")[^<>/]*>((?:(?!</style:style>).){0,4000})</style:style>', re.S)
_ODF_FONT = re.compile(rb'\b(style:font-name|fo:font-family)="(?:&apos;|\')?([^"\']*?)(?:&apos;|\')?"')
_ODF_TEXT = re.compile(rb'(<text:(span|p|h)\b[^<>]*\btext:style-name="([^"]*)"[^<>]*(?<!/)>)([^<]+)(?=</text:\2>)')


def _open_document(xml: bytes) -> bytes:
    faces = {m[1]: m[2].decode() for m in _ODF_FACE.finditer(xml)}
    fonts = {}
    for style in _ODF_STYLE.finditer(xml):
        for kind, name in _ODF_FONT.findall(style[2]):
            name = faces.get(name) if kind == b"style:font-name" else name.decode("utf-8", "replace")
            if name and name.lower() in _SIGNS:
                fonts[style[1]] = name

    def sign(m):
        stored = html.unescape(m[4].decode("utf-8"))
        shown = text(fonts.get(m[3]), stored)
        return m[0] if shown == stored else m[1] + html.escape(shown, quote=False).encode("utf-8")
    return _ODF_TEXT.sub(sign, xml) if fonts else xml


def names_a_font(data: bytes) -> bool:
    """Does an old binary file (.ppt) name one of these fonts?"""
    return any(name.encode("utf-16-le") in data for name in ("Symbol", "Wingdings", "Webdings"))


def with_signs(xml: bytes) -> bytes:
    """The XML of a Word file, a slide or an open document with these letters written as signs."""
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
    if not any(name in xml for name in (b"Symbol", b"Wingdings", b"Webdings")):
        return xml
    if b"<text:" in xml:
        return _open_document(xml)
    return _SLIDE.sub(sign, _WORD.sub(sign, _INSERTED.sub(inserted, xml)))
