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
_NAMED = re.compile(rb'"' + _FONTS + rb'"')
# (tag that names the font, the font in it, the next tag that ends the search, end of the
# properties with the text after them), for Word and for slides. One pattern for all of
# this searches the same text again and again when a file has many starts and no end.
_WORD, _SLIDE = ((re.compile(tag % name), re.compile(rb"</?%s:(?:rPr|t|r|p)\b" % name),
                  re.compile(rb"</%s:rPr>\s*<%s:t\b[^<>]*>([^<]*)(?=</%s:t>)" % (name, name, name)))
                 for tag, name in ((rb"<%s:rFonts\b[^<>]*/>", b"w"), (rb"<%s:(?:latin|sym)\b[^<>]*/>", b"a")))
_SECOND_FONT = re.compile(rb"<a:sym\b[^<>]*/>")
_FAR = 2000                 # bytes from the name of the font to the end of the properties

_INSERTED = re.compile(rb"<w:sym\b[^<>]*/>")
_SIGN_FONT, _SIGN = re.compile(rb'w:font="' + _FONTS + rb'"'), re.compile(rb'w:char="([0-9A-Fa-f]{4})"')


# Open documents (.odt, .odp): the text names a style, and the style names the font.
_ODF_FACE = re.compile(rb'<style:font-face\b(?=[^<>]*\bstyle:name="([^"]*)")(?=[^<>]*\bsvg:font-family="(?:&apos;|\')?' + _FONTS
                       + rb'(?:&apos;|\')?")[^<>]*>')
_ODF_STYLE = re.compile(rb'<style:style\b(?=[^<>]*\bstyle:name="([^"<>]*)")[^<>/]*>')
_ODF_FONT = re.compile(rb'\b(style:font-name|fo:font-family)="(?:&apos;|\')?([^"\']*?)(?:&apos;|\')?"')
_ODF_TEXT = re.compile(rb'(<text:(span|p|h)\b[^<>]*(?<!/)>)([^<]+)(?=</text:\2>)')
_ODF_STYLE_NAME = re.compile(rb'\btext:style-name="([^"]*)"')


def _open_document(xml: bytes) -> bytes:
    faces = {m[1]: m[2].decode() for m in _ODF_FACE.finditer(xml)}
    fonts = {}
    end = 0
    for style in _ODF_STYLE.finditer(xml):
        if end < style.end():
            end = xml.find(b"</style:style>", style.end())
        if end < 0:
            break
        for kind, name in _ODF_FONT.findall(xml, style.end(), end) if end - style.end() <= 2 * _FAR else ():
            name = faces.get(name) if kind == b"style:font-name" else name.decode("utf-8", "replace")
            if name and name.lower() in _SIGNS:
                fonts[style[1]] = name

    def sign(m):
        style = _ODF_STYLE_NAME.search(m[1])
        stored = html.unescape(m[3].decode("utf-8"))
        shown = text(fonts.get(style[1]) if style else None, stored)
        return m[0] if shown == stored else m[1] + html.escape(shown, quote=False).encode("utf-8")
    return _ODF_TEXT.sub(sign, xml) if fonts else xml


def names_a_font(data: bytes) -> bool:
    """Does an old binary file (.ppt) name one of these fonts?"""
    return any(name.encode("utf-16-le") in data for name in ("Symbol", "Wingdings", "Webdings"))


def with_signs(xml: bytes) -> bytes:
    """The XML of a Word file, a slide or an open document with these letters written as signs."""
    def signs(data: bytes, tag: re.Pattern, stop: re.Pattern, tail: re.Pattern) -> bytes:
        out, done, near, found = [], 0, None, None
        for m in tag.finditer(data):
            font = _NAMED.findall(m[0])
            if not font or m.start() < done:
                continue
            if near is None or near.start() < m.end():
                near = stop.search(data, m.end())
                if near is None:
                    break
                found = tail.match(data, near.start())
            if found is None or near.start() - m.end() > _FAR:
                continue
            stored = html.unescape(found[1].decode("utf-8"))
            shown = text(font[-1].decode(), stored)
            # Beside a normal font, PowerPoint names the symbol font for one sign only.
            if shown == stored or m[0].startswith(b"<a:sym") and (len(stored.strip()) != 1 or stored.strip().isascii()):
                continue
            rest = _SECOND_FONT.sub(lambda s: b"" if _NAMED.search(s[0]) else s[0], data[m.end():found.start(1)])
            out += [data[done:m.start()], rest, html.escape(shown, quote=False).encode("utf-8")]
            done = found.end()
        return b"".join([*out, data[done:]])

    def inserted(m):
        font, char = _SIGN_FONT.search(m[0]), _SIGN.search(m[0])
        if not font or not char:
            return m[0]
        stored = chr(int(char[1], 16))
        shown = text(font[1].decode(), stored)
        return m[0] if shown == stored else b"<w:t>" + html.escape(shown, quote=False).encode("utf-8") + b"</w:t>"
    if not any(name in xml for name in (b"Symbol", b"Wingdings", b"Webdings")):
        return xml
    if b"<text:" in xml:
        return _open_document(xml)
    return signs(signs(_INSERTED.sub(inserted, xml), *_WORD), *_SLIDE)
