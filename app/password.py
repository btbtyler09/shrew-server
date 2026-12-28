"""Does an Office file have a password? The file says it itself. LibreOffice says the same words for such a file
and for a broken one. Ask only when the file did not open: some locked files open without a question."""
import struct
import zipfile

import olefile

_FILE_PASS = 0x2F                   # the record of a workbook with a password
_ENCRYPTED = 0x0100                 # the bit in the head of a Word file


def has_password(path: str) -> bool:
    """False also when nobody can say it."""
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z, z.open("META-INF/manifest.xml") as part:       # OpenDocument
                return b"encryption-data" in part.read(4_000_000)
        with olefile.OleFileIO(path) as ole:
            if ole.exists("EncryptedPackage"):
                return True
            if ole.exists("WordDocument"):
                return bool(struct.unpack("<H", ole.openstream("WordDocument").read(12)[10:12])[0] & _ENCRYPTED)
            for name in ("Workbook", "Book"):
                if ole.exists(name):
                    return _FILE_PASS in _records(ole.openstream(name).read(4096))
    except Exception:  # noqa: BLE001 - a broken file has any fault
        pass
    return False


def _records(data: bytes):
    """The kinds of the first records of a workbook."""
    at = 0
    while at + 4 <= len(data):
        kind, size = struct.unpack("<HH", data[at:at + 4])
        yield kind
        at += 4 + size
