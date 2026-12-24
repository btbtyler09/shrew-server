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

In a table row one or two long part numbers can also differ in another character
("IS18-0717-l0" read as "I818-0717-I0"), when the row and the line of the file fit
each other only, and no similar number stands in the file. See ``_near_rows``.

Not for PDFs: their text can be wrong, for example from an old OCR.
"""

from __future__ import annotations

import re
from collections import Counter

from .fidelity import edit_distance

_CLASSES = ("O0QCo", "1lIi", "5Ss", "8B", "2Zz", "6G")
_SHAPE = str.maketrans({c: group[0] for group in _CLASSES for c in group})
_TOKEN = re.compile(r"[^\W_]+(?:[-./,_][^\W_]+)*")
_MARKUP = re.compile(r"</?[A-Za-z][^<>]*>|&#?\w+;")
_ROW = re.compile(r"<tr\b.*?</tr>", re.S | re.I)
_MIN_OTHERS = 2
# An amount, a date, a value with its unit: no part number. The row can be from the
# picture of an older table, and the model left out the row of the text.
_VALUE = re.compile(r"^[^A-Za-z]*$|[.,]|^\d+[A-Za-z]{1,4}$|^[A-Za-z]{1,4}\d+$|(?<![a-z])(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", re.I)
_NEAR_LENGTH, _NEAR_CHANGES, _NEAR_TOKENS = 8, 2, 2   # a shorter number can be another one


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


def _near(read: str, true: str) -> bool:
    return (not _VALUE.search(read) and not _VALUE.search(true)
            and min(len(read), len(true)) >= _NEAR_LENGTH and _has_digit(read) and _has_digit(true)
            and abs(len(read) - len(true)) <= _NEAR_CHANGES
            and edit_distance(_shape(read), _shape(true)) <= _NEAR_CHANGES)


def _fits(read: list[str], true: list[str]) -> bool:
    """A table row and a line of the file: the same but for one or two long numbers."""
    if len(read) != len(true) or sum(a == b for a, b in zip(read, true)) < _MIN_OTHERS:
        return False
    other = [(a, b) for a, b in zip(read, true) if _key(a) != _key(b)]
    return 0 < len(other) <= _NEAR_TOKENS and all(_near(a, b) for a, b in other)


def _near_rows(fields: list, source: list[list[str]], edits: dict, known: set[str]) -> dict[tuple[int, int], str]:
    """The changes in rows with a number that differs in another character than a look-alike."""
    rows, read_lines = [], Counter()
    for f, (box, key, found, _) in enumerate(fields):
        read = [edits.get((f, i), t) for i, (t, _, _) in enumerate(found)]
        spans = [m.span() for m in _ROW.finditer(box[key])] if key == "html" else [(0, len(box[key]))]
        for start, end in spans:
            place = [i for i, (_, a, b) in enumerate(found) if start <= a and b <= end]
            parts = [read[i] for i in place]
            if key == "html":
                rows.append((f, place, parts))
            text = f" {' '.join(parts)} "
            for line in {tuple(x) for x in source}:
                if len(line) > _MIN_OTHERS:
                    read_lines[line] += text.count(f" {' '.join(line)} ")
    free = [list(x) for x, n in Counter(map(tuple, source)).items() if len(x) > _MIN_OTHERS and read_lines[x] < n
            for _ in range(n - read_lines[x])]
    pairs = [(r, x) for r, (_, _, parts) in enumerate(rows) for x, line in enumerate(free) if _fits(parts, line)]
    of_row, of_line = Counter(r for r, _ in pairs), Counter(x for _, x in pairs)
    changes = {}
    for r, x in pairs:
        if of_row[r] > 1 or of_line[x] > 1:
            continue
        f, place, parts = rows[r]
        box, key, found, _ = fields[f]
        for i, old, new in zip(place, parts, free[x]):
            _, start, end = found[i]
            beside = box[key][max(start - 1, 0):start] + box[key][end:end + 1]
            if old == new or not _has_digit(new) or old in known or any(c in "-/_" for c in beside):
                continue
            shape, true = _shape(old), _shape(new)
            limit = edit_distance(shape, true)
            if not any(t != new and abs(len(t) - len(old)) <= limit and edit_distance(_shape(t), shape) <= limit
                       for t in known):
                changes[f, i] = new
    return changes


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
    edits.update(_near_rows(fields, source, edits, known))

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


def join_broken_words(lines: list[dict], data: dict, file_tokens: set[str]) -> list[dict]:
    """"Odaly s Fen nimore" is "Odalys Fennimore" on the page: join the pieces, in
    place, and give {"old", "new"} for each. The model breaks rare names, and a search
    does not find them.

    Two pieces are joined only when the text of the page has them as one word and
    nowhere as two, and when one of them is no word of its own: it stands nowhere else
    in the file or in the answer. (The text of some PDFs has no spaces: "purchaseorder".)
    Letters only: a number is never changed."""
    seen = [[t for t, _, _ in tokens(line["text"])] for line in lines if line["kind"] not in ("hidden", "white")]
    whole = {t for parts in seen for t in parts if t.isalpha()}
    apart = {pair for parts in seen for pair in zip(parts, parts[1:])}
    texts = [*_fields(data), (data, "summary"), *((t, "description") for t in data.get("tables") or [])]
    texts = [(box, key) for box, key in texts if isinstance(box.get(key), str)]
    words = [(chunk["keywords"], i) for chunk in data.get("semantic_chunks") or []
             if isinstance(chunk.get("keywords"), list) for i, w in enumerate(chunk["keywords"]) if isinstance(w, str)]
    known, pairs, alone = {t.casefold() for t in file_tokens} | {t.casefold() for t in whole}, Counter(), Counter()
    for box, key in texts + words:
        found = tokens(box[key])
        alone.update(t for t, _, _ in found)
        for (a, _, end), (b, start, _) in zip(found, found[1:]):
            if box[key][end:start] == " " and a + b in whole and (a, b) not in apart:
                pairs[a, b] += 1
    changes = []
    for (a, b), times in pairs.items():
        if all(piece.casefold() in known or alone[piece] > times for piece in (a, b)):
            continue
        pattern = re.compile(rf"(?<!\w){a} {b}(?!\w)")
        for box, key in texts + words:
            box[key] = pattern.sub(a + b, box[key])
        changes.append({"old": f"{a} {b}", "new": a + b})
    return changes
