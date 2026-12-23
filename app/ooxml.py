"""Small readers for the XML inside Office files. Names are compared without
their namespace, so the strict format is read too."""

from __future__ import annotations

import posixpath
import xml.etree.ElementTree as ET
import zipfile


def named(element, name: str):
    """All elements with this name, without the second copy for old programs."""
    for child in element:
        local = child.tag.rsplit("}", 1)[-1]
        if local == name:
            yield child
        elif local != "Fallback":
            yield from named(child, name)


def relation_id(element) -> str | None:
    return next((v for k, v in element.attrib.items() if k.endswith("}id")), None)


def links(z: zipfile.ZipFile, part: str) -> dict[str, tuple[str, str]]:
    """{relationship id: (type, part)} of one part of the file."""
    folder, base = posixpath.split(part)
    rels = f"{folder}/_rels/{base}.rels"
    if rels not in z.namelist():
        return {}
    return {r.get("Id"): (r.get("Type") or "", posixpath.normpath(posixpath.join("/" + folder, r.get("Target") or ""))[1:])
            for r in ET.fromstring(z.read(rels))}


def shape_text(shape) -> str:
    """The text of one shape: a line for each paragraph that has text."""
    lines = ["".join(t.text or "" for t in named(p, "t")) for p in named(shape, "p")]
    return "\n".join(line for line in lines if line.strip())


# The parts of a notes page that repeat on every page.
_NOT_A_NOTE = ("sldImg", "sldNum", "hdr", "ftr", "dt")


def slide_notes(path: str) -> list[dict]:
    """{"notes", "hidden"} for each slide of a .pptx, in the order of the slides."""
    with zipfile.ZipFile(path) as z:
        names, start = set(z.namelist()), "ppt/presentation.xml"
        parts, out = links(z, start), []
        for slide in named(ET.fromstring(z.read(start)), "sldId"):
            _, part = parts.get(relation_id(slide), ("", ""))
            if part not in names:
                out.append({"notes": "", "hidden": False})
                continue
            found = []
            for kind, notes in links(z, part).values():
                if not kind.endswith("/notesSlide") or notes not in names:
                    continue
                for shape in named(ET.fromstring(z.read(notes)), "sp"):
                    if not any(ph.get("type") in _NOT_A_NOTE for ph in named(shape, "ph")):
                        found.append(shape_text(shape))
            hidden = ET.fromstring(z.read(part)).get("show") in ("0", "false")
            out.append({"notes": "\n".join(t for t in found if t), "hidden": hidden})
    return out
