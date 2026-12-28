"""The name of a file as it was sent. On the disk the file has a name of our own, and LibreOffice prints that name (and our
folder) where a document shows its own name."""
import os
import re
from xml.sax.saxutils import escape

_sent: dict[str, str] = {}          # {our name without the ending: the name that was sent}


def _key(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def keep(path: str, name: str | None) -> None:
    name = "".join(c for c in re.split(r"[\\/]", name or "")[-1] if c.isprintable()).strip()
    _sent[_key(path)] = name or "document"


def forget(path: str) -> None:
    _sent.pop(_key(path), None)


def of(path: str) -> str:
    """The name that was sent. For any other file, the path as it is."""
    return _sent.get(_key(path), path)


def is_ours(text: str, path: str) -> bool:
    return text == _key(path) and text in _sent


def put_back(text: str, path: str, form=str) -> str:
    """The text with the name that was sent, in place of each form of ours."""
    ours = _key(path)
    if ours not in _sent or ours not in text:
        return text
    name, folder = _sent[ours], re.escape(os.path.dirname(path))
    return re.sub(rf"(?:(?:file://)?{folder}/)?(\[?){re.escape(ours)}(\.[A-Za-z]\w*)?",
                  lambda m: m[1] + form(name if m[2] else os.path.splitext(name)[0]), text)


def _as_xml(name: str) -> str:
    return escape(name, {'"': "&quot;"}).encode("ascii", "xmlcharrefreplace").decode("ascii")


def put_back_xml(data: bytes, path: str) -> bytes:
    """The same in the bytes of an XML file. Nothing else in it changes, so its encoding need not be known."""
    if _key(path).encode() not in data:
        return data
    return put_back(data.decode("latin-1"), path, _as_xml).encode("latin-1")
