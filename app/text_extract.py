"""Text-family input extraction.

Reads txt/md/rtf/html/csv/eml/msg/xlsx/xlsm/xls/ods into a markdown string for
the Stage 3 pipeline, bypassing rasterization and VLM transcription.
"""

import codecs
import csv
import logging
import os
import re
import subprocess
from pathlib import Path

from . import sent_name
from .msg_extract import MAX_MAIL_DEPTH, NOT_OPENED as MAIL_NOT_OPENED
from .refusal import Refusal, the_file_is_the_cause

logger = logging.getLogger("shrew.text_extract")

_HTML_DOCUMENT = re.compile(r"\s*(?:<\?xml[^<>]*>\s*)?<(?:!doctype\s+html|html|head|body)\b", re.IGNORECASE)


_MAX_COLSPAN = 100


def _to_markdown(html: str) -> str:
    """HTML without its scripts and styles, as Markdown."""
    from bs4 import BeautifulSoup
    from markdownify import markdownify

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    for cell in soup.find_all(["td", "th"], colspan=True):
        # The converter writes one empty cell for each column, up to 1000 for each number.
        # It takes "²" for a number and then fails.
        if not cell["colspan"].isdecimal():
            del cell["colspan"]
        elif int(cell["colspan"][:9]) > _MAX_COLSPAN:
            cell["colspan"] = str(_MAX_COLSPAN)
    return markdownify(str(soup), heading_style="ATX").strip()


def _maybe_html(text: str) -> str:
    """A body whose kind the mail does not say: HTML only when it is a whole document.
    A tag somewhere in a text says nothing, because a manual or a log can have one."""
    return _to_markdown(text) if _HTML_DOCUMENT.match(text) else text.strip()


# Whole-file text inputs are read into memory in one piece (and HTML builds a
# DOM several times the source size on top), so bound them up front. A file
# over the cap is REJECTED with a clear error, never silently truncated —
# same contract as the §5.4 text-page rule.
MAX_TEXT_MB = float(os.environ.get("MAX_TEXT_MB", "50"))


def check_text_size(path: str) -> None:
    size = os.path.getsize(path)
    cap = MAX_TEXT_MB * 1024 * 1024
    if size > cap:
        raise Refusal(
            f"The file is {size / 1e6:.0f} MB. It was not converted. The limit for text files is "
            f"MAX_TEXT_MB={MAX_TEXT_MB:.0f} MB. Split the file, or increase MAX_TEXT_MB.", "file_too_large", 413)


_BYTE_ORDER_MARKS = ((codecs.BOM_UTF8, "utf-8"), (codecs.BOM_UTF32_LE, "utf-32-le"), (codecs.BOM_UTF32_BE, "utf-32-be"),
                     (codecs.BOM_UTF16_LE, "utf-16-le"), (codecs.BOM_UTF16_BE, "utf-16-be"))
_HTML_CHARSET = re.compile(rb"<meta\b[^<>]{0,300}?charset\s*=\s*[\"']?\s*([\w.:-]{1,40})", re.I)

# The character sets that a browser takes from a file (WHATWG Encoding Standard), by their Python name.
# Many files say "iso-8859-1" or "ascii" and are Windows-1252; the smaller Asian sets have a larger one too.
_LARGER_SET = {"iso8859-1": "cp1252", "ascii": "cp1252", "iso8859-9": "cp1254", "iso8859-11": "cp874", "tis-620": "cp874",
               "gb2312": "gb18030", "gbk": "gb18030", "shift_jis": "cp932", "euc_kr": "cp949", "big5": "cp950"}
_KNOWN_SETS = {*_LARGER_SET.values(), *(f"cp{n}" for n in range(1250, 1259)), "cp866", "koi8-r", "koi8-u", "mac-roman", "mac-cyrillic",
               *(f"iso8859-{n}" for n in (2, 3, 4, 5, 6, 7, 8, 10, 13, 14, 15, 16)), "euc_jp", "iso2022_jp", "big5hkscs"}
_OTHER_NAMES = {"sjis": "cp932", "windows-31j": "cp932", "macintosh": "mac-roman", "csmacintosh": "mac-roman", "mac": "mac-roman",
                "mac-ukrainian": "mac-cyrillic", "dos-874": "cp874", "logical": "iso8859-8", "visual": "iso8859-8", "sun_eu_greek": "iso8859-7",
                "koi": "koi8-r", "koi8": "koi8-r", "koi8-ru": "koi8-u", "csisolatin9": "iso8859-15",
                "gb_2312": "gb2312", "gb_2312-80": "gb2312", "csgb2312": "gb2312", "cn-big5": "big5",
                "cseuckr": "euc_kr", "csksc56011987": "euc_kr", "iso-ir-149": "euc_kr", "ks_c_5601-1989": "euc_kr", "ksc_5601": "euc_kr",
                "cseucpkdfmtjapanese": "euc_jp"}
_ISO_8859 = re.compile(r"(?:cs)?iso[-_]?8859-?(\d+?)(?:-?[ei])?")       # "iso88591", "iso-8859-8-i"
# Not for HTML files, but mails have them, and Python reads them.
_MAIL_SETS = {"utf-7", "hz", "johab", "iso2022_kr", "mac-latin2", "mac-greek", "mac-turkish", "mac-iceland", "koi8-t", "cp437", "cp720", "cp737",
              "cp775", *(f"cp{n}" for n in (850, 852, 855, 856, 857, 858, 860, 861, 862, 863, 864, 865, 869)),
              *(f"iso2022_jp_{n}" for n in (1, 2, 3, 2004, "ext"))}


def _named_set(name: str, mail: bool = False) -> str | None:
    """The Python name of a character set that a file names. None for a name that says nothing:
    UTF-8 and UTF-16 show in the bytes, and Python also knows names that are no character sets."""
    name = name.strip().lower().removeprefix("x-").removeprefix("x-")
    iso = _ISO_8859.fullmatch(name)
    name = f"iso8859-{iso[1]}" if iso else re.sub(r"^windows-(?=\d)", "cp", _OTHER_NAMES.get(name, name))
    try:
        name = codecs.lookup(name).name
    except (LookupError, ValueError):
        return None
    name = _LARGER_SET.get(name, name)
    return name if name in _KNOWN_SETS or mail and name in _MAIL_SETS else None


def decode_bytes(data: bytes, is_html: bool = False) -> str:
    """The text of a file that does not say its character set, or says it in its first bytes.
    What is good UTF-8 is UTF-8. Other text is what an HTML file names, or Windows-1252,
    which Excel and old programs write in Western Europe and America."""
    for mark, codec in _BYTE_ORDER_MARKS:
        if data.startswith(mark):
            return data[len(mark):].decode(codec, "replace")
    start = data[:4000]
    if len(start) >= 4 and start.count(0) >= 0.3 * len(start):       # UTF-16 without a mark: "H\0e\0"
        return data.decode("utf-16-le" if start[1::2].count(0) > start[::2].count(0) else "utf-16-be", "replace")
    said = _HTML_CHARSET.search(data[:4096]) if is_html else None
    named = _named_set(said[1].decode("ascii", "replace")) if said else None
    if named == "iso2022_jp" and b"\x1b" in data:       # its bytes are good UTF-8 too
        return data.decode(named, "replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    if named:
        return data.decode(named, "replace")
    text = data.decode("utf-8", "replace")
    if sum(c > "\x7f" for c in text) > 2 * text.count("\ufffd"):
        return text                     # UTF-8 with a broken place
    logger.warning("a text is not UTF-8 and does not say its character set; it is read as Windows-1252")
    return data.decode("cp1252", "replace")


def _read_text(path: str, is_html: bool = False) -> str:
    check_text_size(path)
    return decode_bytes(Path(path).read_bytes(), is_html).replace("\r\n", "\n").replace("\r", "\n")


def extract_txt(path: str) -> str:
    return _read_text(path)


def extract_md(path: str) -> str:
    return _read_text(path)


def extract_rtf(path: str, output_dir: str) -> str:
    """Convert RTF to plain text via LibreOffice, then read the result."""
    from .rasterizer import run_libreoffice

    basename = os.path.basename(path)
    logger.info(f"Converting {basename} to text via LibreOffice")

    run_libreoffice("txt", path, output_dir)

    stem = os.path.splitext(basename)[0]
    txt_path = os.path.join(output_dir, f"{stem}.txt")
    if not os.path.exists(txt_path):
        raise Refusal(
            "The LibreOffice conversion gave no text file. The document was not converted. Make sure that the file "
            "opens, then convert it again.", "crashed"
        )
    return sent_name.put_back(Path(txt_path).read_text(encoding="utf-8", errors="replace"), path)


def extract_html(path: str) -> str:
    """Parse HTML, strip scripts/styles, convert to markdown."""
    return _to_markdown(_read_text(path, is_html=True))


# The largest cell is the largest file. Python's own limit of 131,072 characters stops the whole file.
csv.field_size_limit(2**31 - 1)
_DECIMAL_COMMA = re.compile(r"\s*[-+]?\d[\d.]*,\d+\s*")


def _csv_open_at_end(line: str, sign: str, quoted: bool = False) -> bool:
    """Is a quoted cell still open at the end of the line? ``quoted``: it was open at its start.
    The rules are those of Python's csv."""
    if '"' not in line:
        return quoted
    # 0: start of a field, 1: unquoted, 2: quoted, 3: just closed a quote.
    state = 2 if quoted else 0
    line = line.rstrip("\r\n")
    i = 0
    while i < len(line):
        char = line[i]
        if state == 2:
            if char == '"':
                if i + 1 < len(line) and line[i + 1] == '"':
                    i += 2
                    continue
                state = 3
        elif state == 3:
            state = 0 if char == sign else 1
        elif state == 0:
            if char == '"':
                state = 2
            elif char != sign:
                state = 1
        elif char == sign:
            state = 0
        i += 1
    return state == 2


def _csv_parse(lines: list[str], sign: str) -> list[list[str]]:
    """The rows. A quote that is opened and not closed takes no other rows into its cell:
    then the signs of this line count as they stand there. Each line is looked at a few times only."""
    if not any('"' in line for line in lines):
        return list(csv.reader(lines, delimiter=sign))
    opens = [_csv_open_at_end(line, sign) for line in lines]
    stays = [_csv_open_at_end(line, sign, True) for line in lines]      # a cell that is open before the line is so after it
    # The line that ends a cell which is open before line i. None: no line does, or a sign follows its quote.
    closes: list[int | None] = [None] * (len(lines) + 1)
    for i in range(len(lines) - 1, -1, -1):
        if opens[i - 1] or stays[i - 1]:
            sound = _csv_sound('"' + lines[i] + ('"' if stays[i] else ""), sign)
            closes[i] = None if not sound else closes[i + 1] if stays[i] else i

    rows, at = [], 0
    while at < len(lines):
        end = at if not opens[at] else closes[at + 1] if _csv_sound(lines[at] + '"', sign) else None
        if end is None:
            rows.append(next(csv.reader([lines[at]], delimiter=sign, quoting=csv.QUOTE_NONE)))
            at += 1
        else:
            rows.append(next(csv.reader(lines[at:end + 1], delimiter=sign)))
            at = end + 1
    return rows


def _csv_sound(line: str, sign: str) -> bool:
    try:
        list(csv.reader([line], delimiter=sign, strict=True))
        return True
    except csv.Error:
        return False


def _csv_sign(text: str) -> tuple[str, str]:
    """The sign between the columns, and the text without a line "sep=;". A comma, but
    another sign when it gives the same number of columns in the first rows and the
    comma does not, or stands only inside of numbers ("3,5")."""
    named = re.match(r"sep=([,;|\t])\r?\n", text, re.I)
    if named:
        return named[1], text[named.end():]
    lines = [line for line in text[:200000].splitlines()[:200] if line.strip()][:100]

    def columns(sign: str) -> int:
        widths = [len(row) for row in _csv_parse(lines, sign) if row]
        most = max(set(widths), key=widths.count, default=1)
        return most if len(widths) > 1 and widths.count(most) >= 0.9 * len(widths) else 1

    def commas_are_text(sign: str) -> bool:
        """Every row, also the heading, has the same number of columns, and the heading is not that of a comma file:
        it has no comma, or only commas before a space ("Weight, kg") while in half of the rows or more a whole
        cell is a number such as "12,50"."""
        rows = [row for row in _csv_parse(lines, sign) if row]
        numbers = sum(any(_DECIMAL_COMMA.fullmatch(cell) for cell in row) for row in rows)
        heading = " ".join(cell for cell in rows[0] if not _DECIMAL_COMMA.fullmatch(cell))
        return len({len(row) for row in rows}) == 1 and (
            "," not in heading or 2 * numbers >= len(rows) and not re.search(r",(?! )", heading))

    commas = columns(",")
    for sign in (";", "\t"):
        if columns(sign) > 1 and (commas == 1 or not re.search(r"(?<!\d),|,(?!\d)", "\n".join(lines)) or commas_are_text(sign)):
            return sign, text
    return ",", text


def _csv_rows(text: str) -> list[list[str]]:
    sign, text = _csv_sign(text)
    lines = re.findall(r"[^\r\n]*(?:\r\n|\n|\r)|[^\r\n]+", text)      # not splitlines: it also cuts at other signs
    return _csv_parse(lines, sign)


def read_csv(path: str):
    """Read a CSV as one sheet without a name. The first row is the heading."""
    from .spreadsheet_extract import Sheet, cut_grid
    check_text_size(path)
    rows = [row for row in _csv_rows(decode_bytes(Path(path).read_bytes())) if any(cell.strip() for cell in row)]
    width = max((len(r) for r in rows), default=0)
    kept_rows, kept_cols, cut = cut_grid(list(range(len(rows))), list(range(width)))
    for c in cut:
        logger.warning("a CSV has %d %s; the first %d are kept", c["total"], c["what"], c["kept"])
    return Sheet(None, cut=cut, rows=[rows[r][:len(kept_cols)] + [""] * (len(kept_cols) - len(rows[r])) for r in kept_rows])


def extract_csv(path: str, cuts: list | None = None) -> str:
    """Render a CSV as a single GFM markdown table."""
    from .spreadsheet_extract import cut_text, markdown_table
    sheet = read_csv(path)
    if cuts is not None:
        cuts.extend({"sheet": sheet.name, **c} for c in sheet.cut)
    return "\n\n".join([*cut_text(sheet), markdown_table(sheet.rows)]).strip()


def _format_email_preamble(
    subject: str | None,
    sender: str | None,
    to: str | None,
    cc: str | None,
    date: str | None,
    attachments: list[str],
) -> str:
    lines = []
    if subject:
        lines.append(f"**Subject:** {subject}")
    if sender:
        lines.append(f"**From:** {sender}")
    if to:
        lines.append(f"**To:** {to}")
    if cc:
        lines.append(f"**Cc:** {cc}")
    if date:
        lines.append(f"**Date:** {date}")
    if attachments:
        # The reader must see that their text is not here.
        lines.append(f"**Attachments:** {', '.join(attachments)}")
    return "\n".join(lines)


BODY_NOT_CONVERTED = ("**Body not converted:** this mail has a text that cannot be read. "
                      "Open the original file.")


def _mail_text(preamble: str, body: str, mails: list[str]) -> str:
    """The mail, then the mails that are attached to it."""
    return "\n\n".join(piece for piece in (preamble, body, *mails) if piece).strip()


def _attached_mail(text: str) -> str:
    return f"## Attached mail\n\n{text}"


def _mail_not_converted(name: str) -> str:
    return f"**Attached mail (content not converted):** {name}"


def _mail_losses() -> dict:
    return {"mail_body": 0, "attached_total": 0, "attached_kept": 0, "attached_lost": []}


_MOST_NAMES = 500           # of the attached mails that are not converted; `total` minus `kept` is the number of all


def _record_mail_cuts(cuts: list | None, losses: dict) -> None:
    if cuts is None:
        return
    if losses["mail_body"]:
        cuts.append({"sheet": None, "what": "mail_body", "kept": 0, "total": losses["mail_body"]})
    if losses["attached_total"] != losses["attached_kept"]:
        cuts.append({"sheet": None, "what": "attached_mails", "kept": losses["attached_kept"],
                     "total": losses["attached_total"], "names": [name[:1000] for name in losses["attached_lost"][:_MOST_NAMES]]})


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold()))


def _html_holds_more(plain: str, html: str) -> bool:
    """Does the HTML form of a mail say something that its plain form leaves out?

    Many programs write a plain part that only says "your program does not show
    HTML", or one without the tables. One lost number is enough; a few other
    words (a hidden preview line, the text of a button) are not.
    """
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "title"]):
        tag.decompose()
    there = _words(soup.get_text(" "))
    lost = there - _words(plain)
    return len(lost) * 10 > len(there) or any(any(c.isdigit() for c in word) for word in lost)


OTHER_TEXT = "**Only in another version of this mail's text:**"
_NO_WORDS = re.compile(r"!\[[^\[\]]*\]\([^()]*(?:\([^()]*\)[^()]*)?\)|\]\([^()]*(?:\([^()]*\)[^()]*)?\)|\[cid:[^\[\]]*\]|<?(?:https?://|mailto:|www\.)[^\s>]*>?")


def _with_other_text(body: str, others: list[str]) -> str:
    """The body, then the lines that only another version of it has. A mail can
    hold its text two or three times (plain, HTML, RTF), and nothing makes the
    writing program keep them the same. A line counts as different when a number
    or a third of its words is not there; addresses of links do not count."""
    there, more = _words(body), []
    for line in (line.strip() for other in others for line in other.split("\n")):
        found = _words(_NO_WORDS.sub(" ", line))
        lost = found - there
        if len(lost) * 3 >= len(found) > 0 or any(c.isdigit() for word in lost for c in word):
            more.append(line)
            there |= found
    return "\n\n".join([body, OTHER_TEXT, *more]) if body and more else body


def _part_text(part) -> str:
    data, said = part.get_payload(decode=True) or b"", part.get_content_charset() or ""
    named = _named_set(said, mail=True) if said not in ("us-ascii", "ascii") else None      # ascii: nothing said, or said wrongly
    if said in ("utf-16", "utf-16le", "utf-16be") and b"\0" in data:
        named = said
    return data.decode(named, "replace") if named else decode_bytes(data, part.get_content_type() == "text/html")


def _as_markdown(texts: list[tuple[str, bool]]) -> str:
    return "\n\n".join(filter(None, (
        _to_markdown(text) if is_html else text.strip() for text, is_html in texts)))


def _walk_mail(part, depth: int, names: list[str], mails: list[str], others: list[str],
               choices: int = 0, losses: dict | None = None) -> list[tuple[str, bool]]:
    """The texts of a part as (text, is it HTML). Adds the attachments to `names`
    and `mails`, and the version of a text that is not taken to `others`.
    `choices` counts the alternatives around this part: each compares all the text
    inside it, so after some of them all versions are kept without a choice."""
    losses = losses if losses is not None else _mail_losses()
    kind, name = part.get_content_type(), part.get_filename()
    if kind in ("message/rfc822", "message/global"):
        inner = part.get_payload(0) if part.is_multipart() else None
        losses["attached_total"] += 1
        if inner is None or depth >= MAX_MAIL_DEPTH:
            title = (_header(inner, "subject") if inner is not None else None) or name or "mail without a subject"
            losses["attached_lost"].append(title)
            mails.append(_mail_not_converted(title))
        else:
            losses["attached_kept"] += 1
            mails.append(_attached_mail(_convert_mail(inner, depth + 1, losses)))
        return []
    if part.is_multipart() and part.get_content_maintype() == "message":     # why a mail came back
        return [("\n\n".join(decode_bytes(p.as_bytes()).strip() for p in part.get_payload()), False)]
    if part.is_multipart():
        choice = kind == "multipart/alternative" and choices < MAX_MAIL_DEPTH
        branches = [_walk_mail(p, depth, names, mails, others, choices + choice, losses) for p in part.iter_parts()]
        if not choice:
            return [text for branch in branches for text in branch]
        branches = [b for b in branches if any(text.strip() for text, _ in b)]
        plain = next((b for b in branches if not any(is_html for _, is_html in b)), None)
        html = next((b for b in reversed(branches) if any(is_html for _, is_html in b)), None)
        if plain is None or html is None:
            return plain or html or []
        more = _html_holds_more("\n".join(t for t, _ in plain), "\n".join(t for t, _ in html))
        others.append(_as_markdown(plain if more else html))
        return html if more else plain
    if kind in ("text/plain", "text/html") and not name and not part.is_attachment():
        return [(_part_text(part), kind == "text/html")]
    names.append(name or f"attachment without a name ({kind})")
    return []


def _header(msg, name: str) -> str | None:
    """A line of the head of a mail. Python leaves out an address that it cannot take apart
    ("a@", "Team; a@b.org"), or ends with an error (3.11): then the line as it stands."""
    try:
        value = msg.get(name)
        if not getattr(value, "defects", None):
            return value
    except Exception:  # noqa: BLE001 - one damaged line must not cost the mail
        value = ""
    raw = next(text for key, text in msg.raw_items() if key.lower() == name)
    try:                                    # as a line without a structure: only its encoded words are read
        line = str(msg.policy.header_factory("subject", " ".join(raw.split())))
    except Exception:  # noqa: BLE001
        line = raw.encode("utf-8", "replace").decode()
    return value if set(re.findall(r"\w+", line)) <= set(re.findall(r"\w+", value)) and value else line


def _convert_mail(msg, depth: int, losses: dict | None = None) -> str:
    losses = losses if losses is not None else _mail_losses()
    names: list[str] = []
    mails: list[str] = []
    others: list[str] = []
    texts = _walk_mail(msg, depth, names, mails, others, losses=losses)
    body = _with_other_text(_as_markdown(texts), others)
    preamble = _format_email_preamble(
        *(_header(msg, name) for name in ("subject", "from", "to", "cc", "date")),
        names,
    )
    return _mail_text(preamble, body, mails)


def extract_eml(path: str, cuts: list | None = None) -> str:
    """Parse an .eml MIME message into a markdown preamble + body."""
    check_text_size(path)
    from email import policy
    from email.parser import BytesParser

    losses = _mail_losses()
    with the_file_is_the_cause(MAIL_NOT_OPENED), open(path, "rb") as f:
        text = _convert_mail(BytesParser(policy=policy.default).parse(f), 0, losses)
    _record_mail_cuts(cuts, losses)
    return text


def extract_msg(path: str, cuts: list | None = None) -> str:
    """Parse a .msg Outlook message into a markdown preamble + body."""
    check_text_size(path)
    from .msg_extract import read_msg

    losses = _mail_losses()
    text = _outlook_text(read_msg(path), losses)
    _record_mail_cuts(cuts, losses)
    return text


def _outlook_text(fields: dict, losses: dict | None = None) -> str:
    losses = losses if losses is not None else _mail_losses()
    recipients_to = fields["to"]
    if not recipients_to and fields["recipients"]:
        recipients_to = ", ".join(
            r["email"] or r["name"] or "" for r in fields["recipients"]
        ).strip(", ")

    # The first form of the body that holds a text: HTML, plain, RTF, HTML as a string.
    rtf = fields["rtf"]
    versions = [text for text in (
        _to_markdown(fields["html"] or ""),
        _maybe_html(fields["body"] or ""),
        _to_markdown(rtf) if fields["rtf_is_html"] else rtf,
        _to_markdown(fields["html_string"] or "")) if text.strip()]
    body = _with_other_text(versions[0], versions[1:]) if versions else ""
    if not body and fields["body_unread"]:
        body = BODY_NOT_CONVERTED
        losses["mail_body"] += 1
    preamble = _format_email_preamble(
        fields["subject"],
        fields["sender"],
        recipients_to,
        fields["cc"],
        fields["sent_date"],
        fields["attachments"],
    )
    attached = []
    for mail in fields["mails"]:
        losses["attached_total"] += 1
        if isinstance(mail, str):
            losses["attached_lost"].append(mail)
            attached.append(_mail_not_converted(mail))
        else:
            losses["attached_kept"] += 1
            attached.append(_attached_mail(_outlook_text(mail, losses)))
    return _mail_text(preamble, body, attached)


def extract_text(path: str, file_type: str, output_dir: str, cuts: list | None = None) -> str:
    """Dispatch to the right extractor for text/csv inputs.

    `file_type` is accepted for caller compatibility but dispatch is by
    extension so the mapping is uniform.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return extract_csv(path, cuts=cuts)
    if ext == ".txt":
        return extract_txt(path)
    if ext == ".md":
        return extract_md(path)
    if ext == ".rtf":
        return extract_rtf(path, output_dir)
    if ext in {".html", ".htm"}:
        return extract_html(path)
    if ext == ".eml":
        return extract_eml(path, cuts=cuts)
    if ext == ".msg":
        return extract_msg(path, cuts=cuts)
    if ext in {".xlsx", ".xlsm", ".xls", ".ods"}:
        from .spreadsheet_extract import extract_spreadsheet
        return extract_spreadsheet(path, output_dir, cuts=cuts)
    raise ValueError(f"extract_text: unsupported extension {ext}")
