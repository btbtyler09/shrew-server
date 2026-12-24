"""Tracked changes and comments of text documents (.docx, .odt), and signs.

LibreOffice prints deleted and new text side by side: "45" changed to "54" is
read as "4554". So the changes are accepted in a copy of the file before it is
printed. Comments are not printed at all; they are read from the file.

``accept_changes`` cuts exact pieces out of the XML and changes no other byte:
Office files name their namespaces in attribute values too, and a rewrite by an
XML library loses them.
"""

from __future__ import annotations

import re
import xml.parsers.expat
import zipfile

from . import ooxml, symbols

_CHANGE = re.compile(rb"<(?:[\w.-]+:)?(?:del|ins|moveFrom|moveTo|changed-region)[\s/>]")
_TAG = re.compile(rb"<(?:[^\"'>]|\"[^\"]*\"|'[^']*')*>")

# Word: cut with all that is inside / cut the tags and keep what is inside.
_CUT = {"del", "moveFrom", "moveFromRangeStart", "moveFromRangeEnd", "moveToRangeStart", "moveToRangeEnd"}
_OPEN = {"ins", "moveTo"}
_CONTENT = {"t", "sym", "drawing", "pict", "object", "footnoteReference", "endnoteReference", "fldSimple", "instrText"}
_ODT_CUT = {"tracked-changes", "change", "change-start", "change-end"}


def _parts(z: zipfile.ZipFile) -> list[str]:
    return [n for n in z.namelist() if n in ("content.xml", "styles.xml") or n.startswith(("word/", "ppt/slides/")) and n.endswith(".xml")]


def _read(z: zipfile.ZipFile, name: str) -> bytes:
    if z.getinfo(name).file_size > ooxml.MAX_PART_BYTES:
        raise ValueError(ooxml.part_too_large())
    return z.read(name)


def has_changes(path: str) -> bool:
    with zipfile.ZipFile(path) as z:
        return any(_CHANGE.search(_read(z, name)) for name in _parts(z))


def has_signs(path: str) -> bool:
    """Is a sign stored as a letter in a symbol font?"""
    with zipfile.ZipFile(path) as z:
        return any(symbols.with_signs(data) != data for data in (_read(z, name) for name in _parts(z)))


# A list line of a slide whose first line starts to the right of the others. Some versions
# of LibreOffice (25.8 and 26.2, not 26.8) print it without a space after the bullet: "•Baseline".
_SHAPE = re.compile(rb"<p:sp[ >].*?</p:sp>", re.S)
_LINE = re.compile(rb"<a:pPr\b([^>]*?)(/>|>.*?</a:pPr>)", re.S)
_INDENT, _MARGIN = re.compile(rb'\bindent="(\d+)"'), re.compile(rb'\bmarL="(\d+)"')
_NO_LIST = re.compile(rb'<p:ph\b[^>]*\btype="(?:title|ctrTitle|subTitle|dt|ftr|sldNum)"')


def with_hanging_bullets(xml_bytes: bytes) -> bytes:
    """The list lines of a slide with the bullet at the margin and the text after it."""
    def line(m: re.Match, in_list: bool) -> bytes:
        indent, margin = _INDENT.search(m.group(1)), _MARGIN.search(m.group(1))
        listed = in_list or b"<a:buChar" in m.group(2) or b"<a:buAutoNum" in m.group(2)
        if not indent or not margin or not int(indent.group(1)) or not listed or b"<a:buNone" in m.group(2):
            return m.group(0)
        by = int(indent.group(1))
        tag = _INDENT.sub(b'indent="-%d"' % by, m.group(1), count=1)
        return b"<a:pPr" + _MARGIN.sub(b'marL="%d"' % (int(margin.group(1)) + by), tag, count=1) + m.group(2)

    def shape(m: re.Match) -> bytes:
        in_list = b"<p:ph" in m.group(0) and not _NO_LIST.search(m.group(0))
        return _LINE.sub(lambda x: line(x, in_list), m.group(0))
    return _SHAPE.sub(shape, xml_bytes) if _INDENT.search(xml_bytes) else xml_bytes


def has_first_line_bullets(path: str) -> bool:
    with zipfile.ZipFile(path) as z:
        return any(with_hanging_bullets(data) != data for data in (_read(z, name) for name in _parts(z)))


def accept_changes(source: str, target: str) -> None:
    """Write a copy of the file with its text as it is after the changes, with the
    letters of symbol fonts as signs, and with a space after each bullet."""
    with zipfile.ZipFile(source) as z, zipfile.ZipFile(target, "w") as out:
        parts = set(_parts(z))
        for info in z.infolist():
            data = _read(z, info.filename) if info.filename in parts else z.read(info)
            if info.filename in parts:
                data = with_hanging_bullets(symbols.with_signs(_accepted(data) if _CHANGE.search(data) else data))
            out.writestr(info, data)


def _accepted(xml_bytes: bytes) -> bytes:
    if xml_bytes[:2] in (b"\xff\xfe", b"\xfe\xff"):
        raise ValueError("UTF-16")          # the places in the bytes would be wrong
    cuts: list[tuple[int, int]] = []
    parser = xml.parsers.expat.ParserCreate(namespace_separator=" ")
    # One frame for each open element. "waiting" is a paragraph whose end is deleted: what to cut if another paragraph follows.
    stack = [{"name": "", "waiting": None}]

    def tag_end(at: int) -> int:
        return _TAG.match(xml_bytes, at).end()

    def start(full: str, _attributes) -> None:
        space, _, name = full.rpartition(" ")
        at, parent = parser.CurrentByteIndex, stack[-1]
        word = "wordprocessingml" in space
        frame = {"name": name if word else "", "odt": name if ":text:" in space else "", "at": at,
                 "waiting": None, "content": False, "deleted": False, "section": False, "join": None}
        waiting, parent["waiting"] = parent["waiting"], None
        if waiting and word and name == "p":
            if waiting[0] == "drop":
                cuts.append(waiting[1])
            else:                           # one paragraph out of two: "…</w:p><w:p><w:pPr>…</w:pPr>…"
                frame["join"] = (waiting[1][0], tag_end(at))
        if word and name in _CONTENT and not any(f["name"] in _CUT for f in stack):
            for f in stack:
                f["content"] = True
        if word and name == "sectPr":
            for f in stack:
                f["section"] = True
        stack.append(frame)

    def end(_full: str) -> None:
        frame, parent = stack.pop(), stack[-1]
        name, at, here = frame["name"], frame["at"], parser.CurrentByteIndex
        first = tag_end(at)
        empty = xml_bytes[first - 2:first] == b"/>"      # <w:del/>: there is no end tag
        stop = first if empty else xml_bytes.index(b">", here) + 1
        if name in _CUT or name.endswith("Change") or frame["odt"] in _ODT_CUT:
            cuts.append((at, stop))
            if name in ("del", "moveFrom"):
                if parent["name"] == "trPr":
                    stack[-2]["deleted"] = True
                elif parent["name"] == "rPr" and stack[-2]["name"] == "pPr" and stack[-3]["name"] == "p":
                    stack[-3]["deleted"] = True
        elif name in _OPEN:
            cuts.append((at, first))
            if not empty:
                cuts.append((here, stop))
        elif name == "tr" and frame["deleted"]:
            cuts.append((at, stop))
        elif name == "pPr" and parent["join"]:
            if not frame["section"]:
                cuts.append(parent["join"])
                cuts.append((at, stop))
            parent["join"] = None
        elif name == "p":
            if frame["join"]:               # a paragraph without properties
                cuts.append(frame["join"])
            if frame["deleted"] and not frame["section"]:
                parent["waiting"] = ("join", (here, stop)) if frame["content"] else ("drop", (at, stop))

    parser.StartElementHandler, parser.EndElementHandler = start, end
    parser.Parse(xml_bytes, True)

    out, pos = [], 0
    for a, b in sorted(cuts):
        if a > pos:
            out.append(xml_bytes[pos:a])
        pos = max(pos, b)
    out.append(xml_bytes[pos:])
    return b"".join(out)


_ABOUT_MAX = 120


def comments(path: str) -> list[str]:
    """A line for each comment: who, about which words, and the comment."""
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        if "content.xml" in names:
            out = []
            for note in ooxml.named(ooxml.read_part(z, "content.xml"), "annotation"):
                who = "".join(t.text or "" for t in ooxml.named(note, "creator"))
                text = "\n".join("".join(p.itertext()) for p in ooxml.named(note, "p"))
                out.append(_comment(who, "", text))
            return [c for c in out if c]
        if "word/comments.xml" not in names:
            return []
        about = _commented_words(ooxml.read_part(z, "word/document.xml"))
        out = []
        for note in ooxml.named(ooxml.read_part(z, "word/comments.xml"), "comment"):
            fields = {k.rsplit("}", 1)[-1]: v for k, v in note.attrib.items()}
            out.append(_comment(fields.get("author", ""), about.get(fields.get("id"), ""), ooxml.shape_text(note)))
        return [c for c in out if c]


def _comment(who: str, about: str, text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    if len(about) > _ABOUT_MAX:
        about = about[:_ABOUT_MAX].rstrip() + "…"
    head = ", ".join(piece for piece in (who.strip(), f"about “{about}”" if about else "") if piece)
    return f"{head}: {text}" if head else text


def _commented_words(root) -> dict[str, str]:
    """{number of a comment: the words that it is about}."""
    open_now, words = set(), {}
    for element in root.iter():
        name = element.tag.rsplit("}", 1)[-1]
        if name in ("commentRangeStart", "commentRangeEnd"):
            number = next((v for k, v in element.attrib.items() if k.endswith("}id")), None)
            if name.endswith("Start"):
                open_now.add(number)
            else:
                open_now.discard(number)
        elif name in ("t", "p") and open_now:
            for number in open_now:
                words[number] = words.get(number, "") + ((element.text or "") if name == "t" else " ")
    return {number: " ".join(text.split()) for number, text in words.items()}
