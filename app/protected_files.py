"""Is a file locked for certain people? Its outer form says it. Such a PDF can open without an error and show only
a cover page ("This document is protected"), and a password does not help."""
import io

import olefile
from pypdf import PdfReader

from .refusal import CERTIFICATE, RIGHTS_PROTECTED, Refusal

_READ_MAX = 32 * 1024 * 1024
_FILES_MAX = 20                     # attached files
_COVER_PAGES = 3                    # a longer PDF with a locked file in it is a document of its own
_LOCKED_NAME = "MicrosoftIRMServices Protected PDF.pdf"
_SENTENCES = {"rights_protected": RIGHTS_PROTECTED, "certificate": CERTIFICATE}


class _Bounded(io.BufferedReader):
    left = _READ_MAX

    def read(self, size=-1):
        data = super().read(self.left if size is None or size < 0 else size)
        self.left -= len(data)
        if self.left <= 0:
            raise ValueError("too much to read")
        return data


class _Outside(PdfReader):
    def _handle_encryption(self, password):
        self._override_encryption = True        # the kind of the lock can be read without a key


def _at(place, *keys):
    """The entry behind these keys, or None."""
    for key in keys:
        place = place.get(key) if isinstance(place, dict) else None
        place = place.get_object() if place is not None else None
    return place


def _list(value):
    return value if isinstance(value, list) else [] if value is None else [value]


def _pdf(path: str) -> str | None:
    with _Bounded(io.FileIO(path)) as file:
        reader = _Outside(file, strict=True, xref_stream_maximum_entries=100_000)
        kind = _at(reader.trailer, "/Encrypt", "/Filter")
        if kind in ("/MicrosoftIRMServices", "/Adobe.PubSec"):
            return "certificate" if kind == "/Adobe.PubSec" else "rights_protected"
        names = _at(reader.trailer, "/Root", "/Names", "/EmbeddedFiles", "/Names")       # name, file, name, file
        for entry in _list(_at(reader.trailer, "/Root", "/AF"))[:_FILES_MAX] + _list(names)[1:2 * _FILES_MAX:2]:
            entry = entry.get_object()
            if _at(entry, "/AFRelationship") == "/EncryptedPayload" or _LOCKED_NAME in (_at(entry, "/F"), _at(entry, "/UF")):
                return "rights_protected" if reader.get_num_pages() <= _COVER_PAGES else None
    return None


def _office(path: str) -> str | None:
    with olefile.OleFileIO(path) as ole:
        if ole.exists("\x06DataSpaces/TransformInfo/DRMEncryptedTransform") or ole.exists("\tDRMContent"):
            return "rights_protected"
        if ole.exists("EncryptedPackage"):
            info = ole.openstream("EncryptionInfo").read(1_000_000)
            if b"keyEncryptor/certificate" in info and b"keyEncryptor/password" not in info:
                return "certificate"
    return None


def protection_reason(path: str) -> str | None:
    """None also when nobody can say it."""
    try:
        return _office(path) if olefile.isOleFile(path) else _pdf(path) if path.lower().endswith(".pdf") else None
    except Exception:  # noqa: BLE001 - a broken file has any fault, and it keeps its old answer
        return None


def check_file(path: str) -> None:
    reason = protection_reason(path)
    if reason:
        raise Refusal(_SENTENCES[reason], reason)
