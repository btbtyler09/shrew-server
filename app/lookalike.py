"""Numbers of a Word or PowerPoint file that the model read with a look-alike character.

The server makes the page picture from the file, so it has the exact text. The
model reads the picture, and "OBQl-5088" becomes "CBQI-5088". Such a number gets
the spelling of the file, under strict conditions:

- only look-alike characters differ, one for one;
- the whole line of the file stands at this place in the answer, with two or more
  other words or numbers that are exactly the same;
- one spelling only: no second number on the page that looks the same, and the
  number of the model stands nowhere in the file;
- the line of the file is not in the answer already: then this one is from a
  picture. Captions and descriptions of pictures are never changed.

Not for PDFs: their text can be wrong, for example from an old OCR.
"""

from __future__ import annotations

import re

_CLASSES = ("O0QCo", "1lIi", "5Ss", "8B", "2Zz", "6G")
_SHAPE = str.maketrans({c: group[0] for group in _CLASSES for c in group})
_TOKEN = re.compile(r"[^\W_]+(?:[-./,_][^\W_]+)*")
_MARKUP = re.compile(r"</?[A-Za-z][^<>]*>|&#?\w+;")
_MIN_OTHERS = 2


def _shape(token: str) -> str:
    return token.translate(_SHAPE)


def tokens(text: str) -> list[tuple[str, int, int]]:
    """The words and numbers with their places. Markup becomes blanks, so the places stay right."""
    plain = _MARKUP.sub(lambda m: " " * len(m[0]), text or "")
    return [(m[0], m.start(), m.end()) for m in _TOKEN.finditer(plain)]


def _has_digit(token: str) -> bool:
    return any(c.isdigit() for c in token)


def _key(token: str) -> str:
    """What two readings of the same word or number have in common."""
    return _shape(token) if _has_digit(token) or _has_digit(_shape(token)) and "-" in token else token.casefold()


def _fields(data: dict):
    for chunk in data.get("semantic_chunks") or []:
        yield chunk, "title"
        yield chunk, "content"
    for table in data.get("tables") or []:
        yield table, "caption"
        yield table, "html"


def restore(lines: list[dict], data: dict, file_tokens: set[str]) -> list[dict]:
    """Correct the page in place and give {"old", "new"} for each change.

    ``lines``: the lines of the page in the file. ``file_tokens``: all words and
    numbers of the file, of every page."""
    source = [[t for t, _, _ in tokens(line["text"])] for line in lines
              if line["kind"] not in ("hidden", "white") and not line.get("scrambled")]
    spellings: dict[str, set[str]] = {}
    for line in lines:
        for token, _, _ in tokens(line["text"]):
            spellings.setdefault(_shape(token), set()).add(token)
    known = file_tokens.union(*spellings.values()) if spellings else file_tokens

    fields = [(box, key, found, [_key(t) for t, _, _ in found])
              for box, key in _fields(data) if (found := tokens(box.get(key)))]
    starts: dict[str, list[tuple[int, int]]] = {}
    for f, (_, _, _, keys) in enumerate(fields):
        for i, key in enumerate(keys):
            starts.setdefault(key, []).append((f, i))

    edits: dict[tuple[int, int], str] = {}
    lined = {tuple(parts) for parts in source}
    for parts in map(list, lined):
        if not any(_has_digit(t) for t in parts):
            continue
        keys, size = [_key(t) for t in parts], len(parts)
        places = [(f, i) for f, i in starts.get(keys[0], []) if fields[f][3][i:i + size] == keys]
        wrong = [(f, i) for f, i in places if [t for t, _, _ in fields[f][2][i:i + size]] != parts]
        times = source.count(parts)
        if not wrong or len(places) > times:
            continue
        for f, i in wrong:
            read = [t for t, _, _ in fields[f][2][i:i + size]]
            if sum(a == b for a, b in zip(read, parts)) < _MIN_OTHERS:
                continue
            for k, (old, new) in enumerate(zip(read, parts)):
                if (old != new and _has_digit(new) and _shape(old) == _shape(new)
                        and spellings[_shape(new)] == {new} and old not in known):
                    edits[f, i + k] = new

    changes, same = [], {}
    for (f, i), new in sorted(edits.items(), reverse=True):
        box, key, found, _ = fields[f]
        old, start, end = found[i]
        box[key] = box[key][:start] + new + box[key][end:]
        changes.append({"old": old, "new": new})
        same[old] = new
    for box, key in [(data, "summary"), *((t, "description") for t in data.get("tables") or [])]:
        if same and isinstance(box.get(key), str):
            for token, start, end in reversed(tokens(box[key])):
                if token in same:
                    box[key] = box[key][:start] + same[token] + box[key][end:]
    for chunk in data.get("semantic_chunks") or []:
        if same and isinstance(chunk.get("keywords"), list):
            chunk["keywords"] = [same.get(word, word) if isinstance(word, str) else word for word in chunk["keywords"]]
    return changes[::-1]
