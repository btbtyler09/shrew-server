"""Made-up files of each kind for the tests of damaged files. No file comes from a real project."""
import io
import random
import struct
import zipfile

FREE, END, NONE = 0xFFFFFFFF, 0xFFFFFFFE, 0xFFFFFFFF


def ole(streams: dict[str, bytes]) -> bytes:
    """A small file of the old Office kind (compound file, sectors of 512 bytes). `a/b` is a stream in the storage `a`.
    Each stream is filled to 4,096 bytes, so that it needs no second table."""
    data = {name: text.ljust(4096, b"\0") for name, text in streams.items()}
    inside: dict[str, dict] = {"": {}}                  # {storage: {name: is it a stream}}
    for path in data:
        parts = path.split("/")
        for n, name in enumerate(parts):
            inside.setdefault("/".join(parts[:n]), {})[name] = n == len(parts) - 1
    paths = [""] + [f"{storage}/{name}".lstrip("/") for storage, names in inside.items()
                    for name in sorted(names, key=lambda x: (len(x), x.upper()))]
    folders = -(-len(paths) // 4)
    fat, body, first = [0xFFFFFFFD] + [n + 2 for n in range(folders - 1)] + [END], b"", {}
    for path, text in data.items():
        first[path] = len(fat)
        fat += [len(fat) + n + 1 for n in range(len(text) // 512 - 1)] + [END]
        body += text
    assert len(fat) <= 128, "too much for one table"
    folder = b""
    for path in paths:
        storage, _, name = path.rpartition("/")
        same = sorted(inside[storage], key=lambda x: (len(x), x.upper()))
        after = same[same.index(name) + 1:] if path else []
        right = paths.index(f"{storage}/{after[0]}".lstrip("/")) if after else NONE
        within = sorted(inside.get(path, {}), key=lambda x: (len(x), x.upper()))
        child = paths.index(f"{path}/{within[0]}".lstrip("/")) if within else NONE
        raw = (name or "Root Entry").encode("utf-16-le")
        folder += raw.ljust(64, b"\0") + struct.pack(
            "<HBBIII16xI8x8xIQ", len(raw) + 2, 2 if path in data else 1 if path else 5, 1, NONE, right, child, 0,
            first.get(path, END if not path else 0), len(data.get(path, b"")))
    folder = folder.ljust(512 * folders, b"\0")
    head = (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + bytes(16)
            + struct.pack("<HHHHH6xIIIIIIIII", 0x3E, 3, 0xFFFE, 9, 6, 0, 1, 1, 0, 4096, END, 0, END, 0)
            + struct.pack("<109I", 0, *[FREE] * 108))
    return head + struct.pack("<128I", *fat, *[FREE] * (128 - len(fat))) + folder + body


def mail() -> bytes:
    """A mail with a body, a time, a recipient and an attached mail."""
    def words(text):
        return text.encode("utf-16-le")
    fixed = bytes(32) + struct.pack("<HHIQ", 0x40, 0x39, 0, 133_000_000_000_000_000) + struct.pack("<HHIQ", 3, 0x3FDE, 0, 1252)
    inner = "__attach_version1.0_#00000000/__substg1.0_3701000D/"
    return ole({"__properties_version1.0": fixed, "__substg1.0_0037001F": words("Pump P-101"),
                "__substg1.0_1000001F": words("The made-up pump is open."), "__substg1.0_0C1A001E": b"Made Up",
                "__recip_version1.0_#00000000/__substg1.0_3001001F": words("Some Body"),
                "__recip_version1.0_#00000000/__properties_version1.0": bytes(8) + struct.pack("<HHIQ", 3, 0xC15, 0, 1),
                inner + "__properties_version1.0": bytes(24) + fixed[32:], inner + "__substg1.0_1000001F": words("The inner mail.")})


def damaged(data: bytes, cuts: int, changes: int, seed: int = 7):
    """(what was done, the damaged file): cut at `cuts` places, and other bytes at `changes` places. Half of the changes
    are in the first 1,500 bytes, where the tables of most kinds are."""
    dice = random.Random(seed)
    for n in range(cuts):
        end = [8, 100, 600][n] if n < 3 else len(data) * (n - 2) // (cuts - 2)
        yield f"cut{min(end, len(data) - 1)}", data[:min(end, len(data) - 1)]
    for n in range(changes):
        at = dice.randrange(min(len(data), 1500) if n % 2 else len(data))
        some = bytes(dice.randrange(256) for _ in range(dice.choice((1, 4, 16, 64))))
        yield f"at{at}x{len(some)}", data[:at] + some + data[at + len(some):]
    if data[:2] == b"PK":                               # the same inside of a part, in a zip that is whole
        for n in range(changes // 2):
            out = io.BytesIO()
            with zipfile.ZipFile(io.BytesIO(data)) as old, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as new:
                parts = old.namelist()
                hit = dice.choice(parts)
                for name in parts:
                    text = old.read(name)
                    if name == hit:
                        at = dice.randrange(len(text) or 1)
                        text = text[:at] if n % 2 else text[:at] + b"<&\0\xff" + text[at + 4:]
                    new.writestr(name, text)
            yield f"part{n}-{hit.rsplit('/', 1)[-1]}", out.getvalue()
