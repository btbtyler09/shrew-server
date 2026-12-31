#!/usr/bin/env python3
"""Which stored summaries have a cut value? Versions from September to 0.6.8 ended a sentence at each full stop, so the summary
of a document with two or more pages could have "53." for "53.9%", "$472. 6 billion", or "the U. Department".

python3 look_at_summaries.py FILE...    Each file is an answer of the server, or has one JSON object with "summary" in each line.
Prints the name of each suspicious document ("id" of the line, or file and line), and the places. Changes nothing."""
import json
import re
import sys

_WORD = re.compile(r"(?<![\w.])\$?(\w[\w.,@/-]*\.)(?=[\s\"')\]]|$)(\s+\S+)?")


def _is_cut(word: str, after: str, text: str) -> bool:
    if re.fullmatch(r"[A-Z]\.", word):         # "the U. Department", but also "R. Robertson"
        if not after[:1].isupper():
            return False
        pair = rf"(?<!\w){re.escape(word)}\s*"
        return not text or bool(re.search(pair + r"[A-Z]\.", text)) and not re.search(pair + re.escape(after.rstrip(".,;:")), text, re.I)
    if re.search(rf"(?<![\w.]){re.escape(word[:-1])}(?!\.?\w)", text):       # the page has it whole
        return False
    return bool(re.search(rf"(?<![\w.]){re.escape(word)}\w", text) or re.fullmatch(r"[\d,]+\.", word) and after[:1].isdigit() and not text)


def places(summary: str, text: str) -> list[str]:
    """``text`` is the converted text (``markdown``). Without it, only signs in the summary itself count."""
    return [" ".join(summary[max(0, m.start() - 20):m.end() + 15].split())
            for m in _WORD.finditer(summary) if _is_cut(m[1], (m[2] or "").strip(), text)]


def _answers(path: str):
    with open(path, encoding="utf-8") as file:
        raw = file.read()
    try:
        yield path, json.loads(raw)
    except ValueError:
        for number, line in enumerate(raw.splitlines(), 1):
            if line.strip():
                one = json.loads(line)
                yield str(one.get("id") or f"{path}:{number}"), one


def main(paths: list[str]) -> int:
    seen = bad = 0
    for path in paths:
        for name, one in _answers(path):
            seen += 1
            found = places(one.get("summary") or "", one.get("markdown") or one.get("text") or "")
            if found:
                bad += 1
                print(name, *found, sep="\t")
    print(f"{bad} of {seen} summaries are suspicious", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) if sys.argv[1:] else __doc__)
