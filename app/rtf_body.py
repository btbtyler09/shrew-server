"""The body of an Outlook mail that is stored as RTF only.

``unpack`` undoes the compression (MS-OXRTFCP). ``read`` gives the text of the
RTF, or the HTML that Outlook packed into it (MS-OXRTFEX, ``\\fromhtml1``).
Only the text is read: no fonts, sizes, colours or pictures.
"""

from __future__ import annotations

import codecs
import re
import struct

_START = (b"{\\rtf1\\ansi\\mac\\deff0\\deftab720{\\fonttbl;}{\\f0\\fnil \\froman \\fswiss \\fmodern "
          b"\\fscript \\fdecor MS Sans SerifSymbolArialTimes New RomanCourier{\\colortbl\\red0\\green0\\blue0"
          b"\r\n\\par \\pard\\plain\\f0\\fs20\\b\\i\\u\\tab\\tx")


def unpack(raw: bytes) -> bytes:
    """The RTF of a PidTagRtfCompressed value. Raises ValueError if it cannot be read."""
    if len(raw) < 16:
        raise ValueError("the RTF body is shorter than its header")
    _, size, kind, _ = struct.unpack_from("<II4sI", raw)
    if kind == b"MELA":
        return raw[16:16 + size]
    if kind != b"LZFu":
        raise ValueError(f"the RTF body has an unknown form {kind!r}")
    window = bytearray(_START.ljust(4096, b"\0"))
    at, out, pos = len(_START), bytearray(), 16
    try:
        while True:
            flags = raw[pos]
            pos += 1
            for bit in range(8):
                if flags >> bit & 1:
                    pair = raw[pos] << 8 | raw[pos + 1]
                    pos += 2
                    start = pair >> 4
                    if start == at:        # the end mark
                        return bytes(out)
                    piece = range(start, start + (pair & 15) + 2)
                else:
                    piece = None
                for source in piece or (None,):
                    if source is None:
                        byte = raw[pos]
                        pos += 1
                    else:
                        byte = window[source % 4096]
                    out.append(byte)
                    window[at] = byte
                    at = (at + 1) % 4096
    except IndexError:
        if len(out) >= size:               # some writers leave the end mark out
            return bytes(out[:size])
        raise ValueError("the RTF body is cut off") from None


_TOKEN = re.compile(r"\\([a-zA-Z]+)(-?\d+)? ?|\\'([0-9a-fA-F]{2})|\\(.)|([{}])|[\r\n]+|([^\\{}\r\n]+)|\\", re.DOTALL)

# Groups that hold no text of the mail.
_NO_TEXT = {"fonttbl", "colortbl", "stylesheet", "info", "pict", "filetbl", "objdata", "mhtmltag", "fldinst"}
_CHARACTERS = {
    "par": "\n", "line": "\n", "sect": "\n", "page": "\n", "row": "\n", "nestrow": "\n", "tab": "\t",
    "cell": " | ", "nestcell": " | ", "emdash": "\u2014", "endash": "\u2013", "lquote": "\u2018", "rquote": "\u2019",
    "ldblquote": "\u201c", "rdblquote": "\u201d", "bullet": "\u2022", "emspace": "\u2003", "enspace": "\u2002",
}
_CODE_PAGE_OF_CHARSET = {0: 1252, 128: 932, 129: 949, 130: 1361, 134: 936, 136: 950, 161: 1253, 162: 1254, 163: 1258,
                         177: 1255, 178: 1256, 186: 1257, 204: 1251, 222: 874, 238: 1250}


def _codec(code_page: int, other: str = "cp1252") -> str:
    name = {65001: "utf-8", 10000: "mac_roman"}.get(code_page, f"cp{code_page}")
    try:
        return codecs.lookup(name).name
    except LookupError:
        return other


def read(rtf: bytes) -> tuple[str, bool]:
    """(text, False), or (HTML source, True) if the RTF was made from HTML."""
    if not rtf.lstrip().startswith(b"{\\rtf"):
        raise ValueError("the body is not RTF")
    source = rtf.decode("latin-1")
    html = re.search(r"\\fromhtml1(?!\d)", source) is not None
    default, fonts, table_font = "cp1252", {}, 0
    first_font = 0
    # What a group keeps for itself: no text here, left out (\htmlrtf, \deleted), inside a tag, characters after \u, codec.
    state = {"skip": False, "out": False, "deleted": False, "tag": False, "uc": 1, "codec": None, "fonts": False}
    stack: list[dict] = []
    out: list[str] = []
    decoder, drop, opened, starred, pos = None, 0, False, False, 0

    def shown() -> bool:
        return not state["skip"] and not state["deleted"] and (state["tag"] or not state["out"])

    def write_bytes(data: bytes) -> None:
        nonlocal decoder
        codec = state["codec"] or default
        if decoder is None or decoder[0] != codec:
            flush()
            decoder = (codec, codecs.getincrementaldecoder(codec)("replace"))
        out.append(decoder[1].decode(data))

    def flush() -> None:
        nonlocal decoder
        if decoder is not None:
            out.append(decoder[1].decode(b"", True))
            decoder = None

    while pos < len(source):
        token = _TOKEN.match(source, pos)
        pos = token.end()
        word, number, byte, sign, brace, text = token.groups()
        number = int(number) if number and len(number) < 12 else None
        if brace:
            flush()
            drop = 0
            if brace == "{":
                stack.append(dict(state))
            elif stack:
                state = stack.pop()
            opened, starred = brace == "{", False
            continue
        if word == "bin":
            pos += max(0, number or 0)
            continue
        if sign == "*" and opened:
            starred = True
            continue
        first, opened = opened or starred, False
        if word:
            if first and word == "htmltag" and html:
                state["tag"] = True
            elif first and (starred or word in _NO_TEXT):
                state["skip"], state["fonts"] = True, word == "fonttbl" or state["fonts"]
            starred = False
            if word == "ansicpg" and number:
                default = _codec(number)
            elif word == "deff":
                first_font = number or 0
            elif word == "f" and number is not None:
                if state["fonts"]:
                    table_font = number
                else:
                    state["codec"] = fonts.get(number)
            elif word == "fcharset" and state["fonts"]:
                if number in _CODE_PAGE_OF_CHARSET:
                    fonts[table_font] = _codec(_CODE_PAGE_OF_CHARSET[number])
            elif word == "plain":
                state["codec"], state["deleted"] = fonts.get(first_font), False
            elif word == "uc":
                state["uc"] = max(0, number if number is not None else 1)
            elif word == "htmlrtf":
                state["out"] = html and number != 0
            elif word == "deleted":
                state["deleted"] = number != 0
            elif word == "u" and number is not None:
                if shown():
                    flush()
                    out.append(chr(number & 0xFFFF))
                drop = state["uc"]
            elif word in _CHARACTERS and shown():
                flush()
                out.append(_CHARACTERS[word])
            continue
        starred = False
        if byte:
            if drop:
                drop -= 1
            elif shown():
                write_bytes(bytes([int(byte, 16)]))
        elif sign:
            if drop:
                drop -= 1
            elif shown():
                flush()
                out.append({"~": "\u00a0", "_": "\u2011", "-": "", "\n": "\n", "\r": "\n"}.get(sign, sign if sign in "\\{}" else ""))
        elif text:
            if drop:
                drop, text = max(0, drop - len(text)), text[drop:]
            if text and shown():
                write_bytes(text.encode("latin-1"))
    flush()
    # \u gives UTF-16: put the two halves of a sign together.
    done = "".join(out).encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    if not html:
        done = re.sub(r" \| (?=\n|\Z)", "", done)
    return done.strip(), html
