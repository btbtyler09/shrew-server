"""Small readers for the XML inside Office files. Names are compared without
their namespace, so the strict format is read too."""

from __future__ import annotations

import posixpath
import xml.etree.ElementTree as ET
import xml.parsers.expat
import zipfile

from .refusal import Refusal


# A part that says it is larger is not read: a small file can unpack to a huge one.
MAX_PART_BYTES = 64 * 1024 * 1024


def part_too_large() -> str:
    return (f"A part of the file is larger than {MAX_PART_BYTES >> 20} MB when unpacked. The file was not converted. "
            "Save the file again without very large objects, then convert it.")


def no_dtd(*_args) -> None:
    """For StartDoctypeDeclHandler: stops before the declarations are read. No Office program writes them."""
    raise ET.ParseError("a part of the file has a DTD")


class _Begun(Exception):
    """The first element: what comes now is not a DTD."""


def _check_head(data: bytes) -> None:
    def begun(*_args) -> None:
        raise _Begun
    parser = xml.parsers.expat.ParserCreate()
    parser.StartDoctypeDeclHandler, parser.StartElementHandler = no_dtd, begun
    try:
        parser.Parse(data, True)
    except (_Begun, xml.parsers.expat.ExpatError):      # a damaged part: the reader says so
        pass


def read_part(z: zipfile.ZipFile, name: str):
    """The root element of one part of the file."""
    if z.getinfo(name).file_size > MAX_PART_BYTES:
        raise Refusal(part_too_large(), "file_too_large")
    data = z.read(name)
    _check_head(data)
    return ET.fromstring(data)


def named(element, name: str):
    """All elements with this name, without the second copy for old programs."""
    for child in element:
        local = child.tag.rsplit("}", 1)[-1]
        if local == name:
            yield child
        elif local != "Fallback":
            yield from named(child, name)


def each(element):
    """All elements inside this one in order, without the second copy for old programs."""
    for child in element:
        if child.tag.rsplit("}", 1)[-1] != "Fallback":
            yield child
            yield from each(child)


def relation_id(element) -> str | None:
    return next((v for k, v in element.attrib.items() if k.endswith("}id")), None)


def links(z: zipfile.ZipFile, part: str) -> dict[str, tuple[str, str]]:
    """{relationship id: (type, part)} of one part of the file."""
    folder, base = posixpath.split(part)
    rels = f"{folder}/_rels/{base}.rels"
    if rels not in z.namelist():
        return {}
    return {r.get("Id"): (r.get("Type") or "", posixpath.normpath(posixpath.join("/" + folder, r.get("Target") or ""))[1:])
            for r in read_part(z, rels)}


def shape_text(shape) -> str:
    """The text of one shape: a line for each paragraph that has text. The field
    with the page number is no text."""
    def text(paragraph):
        numbers = {id(t) for field in named(paragraph, "fld") if field.get("type") == "slidenum" for t in named(field, "t")}
        return "".join(t.text or "" for t in named(paragraph, "t") if id(t) not in numbers)
    lines = [text(p) for p in named(shape, "p")]
    return "\n".join(line for line in lines if line.strip())


# The parts of a notes page that repeat on every page.
_NOT_A_NOTE = ("sldImg", "sldNum", "hdr", "ftr", "dt")


def slide_notes(path: str) -> list[dict]:
    """{"notes", "hidden", "comments"} for each slide of a .pptx, in the order of the slides.
    Each part is read once, also when many links lead to it."""
    read: dict[str, list[str]] = {}

    def comments_of(part: str) -> list[str]:
        texts = ("\n".join(t.text or "" for t in named(comment, "text")) or shape_text(comment)
                 for comment in named(read_part(z, part), "cm"))
        return [text.strip() for text in texts if text.strip()]

    def notes_of(part: str) -> list[str]:
        texts = [shape_text(shape) for shape in named(read_part(z, part), "sp")
                 if not any(ph.get("type") in _NOT_A_NOTE for ph in named(shape, "ph"))]
        return ["\n".join(t for t in texts if t)]
    with zipfile.ZipFile(path) as z:
        names, start = set(z.namelist()), "ppt/presentation.xml"
        parts, out = links(z, start), []
        for slide in named(read_part(z, start), "sldId"):
            _, part = parts.get(relation_id(slide), ("", ""))
            if part not in names:
                out.append({"notes": "", "hidden": False, "comments": []})
                continue
            found, comments = [], []
            for kind, target in dict.fromkeys(links(z, part).values()):
                for end, reader, texts in (("/comments", comments_of, comments), ("/notesSlide", notes_of, found)):
                    if kind.endswith(end) and target in names:
                        if target not in read:
                            read[target] = reader(target)
                        texts += read[target]
            hidden = read_part(z, part).get("show") in ("0", "false")
            out.append({"notes": "\n".join(t for t in found if t), "hidden": hidden, "comments": comments})
    return out
