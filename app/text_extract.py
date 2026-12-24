"""Text-family input extraction.

Reads txt/md/rtf/html/csv/eml/msg/xlsx/xlsm/xls/ods into a markdown string for
the Stage 3 pipeline, bypassing rasterization and VLM transcription.
"""

import csv
import logging
import os
import re
import subprocess
from pathlib import Path

from .msg_extract import MAX_MAIL_DEPTH

logger = logging.getLogger("shrew.text_extract")

_HTML_MARKERS = re.compile(r"<(html|body|div|p|br|table|a\s|span|h[1-6])", re.IGNORECASE)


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


def _html_or_text_to_markdown(content: str) -> str:
    """Convert a body string to markdown. If it looks like HTML, parse + convert.
    Otherwise return as-is (already plain text).
    """
    if not content:
        return ""
    if _HTML_MARKERS.search(content):
        return _to_markdown(content)
    return content.strip()


# Whole-file text inputs are read into memory in one piece (and HTML builds a
# DOM several times the source size on top), so bound them up front. A file
# over the cap is REJECTED with a clear error, never silently truncated —
# same contract as the §5.4 text-page rule.
MAX_TEXT_MB = float(os.environ.get("MAX_TEXT_MB", "50"))


def check_text_size(path: str) -> None:
    size = os.path.getsize(path)
    cap = MAX_TEXT_MB * 1024 * 1024
    if size > cap:
        raise ValueError(
            f"{os.path.basename(path)} is {size / 1e6:.0f} MB. The limit for text files is "
            f"MAX_TEXT_MB={MAX_TEXT_MB:.0f} MB. Split the file, or increase MAX_TEXT_MB.")


def extract_txt(path: str) -> str:
    check_text_size(path)
    return Path(path).read_text(encoding="utf-8", errors="replace")


def extract_md(path: str) -> str:
    check_text_size(path)
    return Path(path).read_text(encoding="utf-8", errors="replace")


def extract_rtf(path: str, output_dir: str) -> str:
    """Convert RTF to plain text via LibreOffice, then read the result."""
    from .rasterizer import run_libreoffice

    basename = os.path.basename(path)
    logger.info(f"Converting {basename} to text via LibreOffice")

    run_libreoffice("txt", path, output_dir)

    stem = os.path.splitext(basename)[0]
    txt_path = os.path.join(output_dir, f"{stem}.txt")
    if not os.path.exists(txt_path):
        raise RuntimeError(
            f"The LibreOffice conversion gave no text file (expected at {txt_path}). Make sure that the file "
            "opens, then convert it again."
        )
    return Path(txt_path).read_text(encoding="utf-8", errors="replace")


def extract_html(path: str) -> str:
    """Parse HTML, strip scripts/styles, convert to markdown."""
    check_text_size(path)
    return _to_markdown(Path(path).read_text(encoding="utf-8", errors="replace"))


def read_csv(path: str):
    """Read a CSV as one sheet without a name. The first row is the heading."""
    from .spreadsheet_extract import Sheet, cut_grid
    check_text_size(path)
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        rows = [row for row in csv.reader(f) if any(cell.strip() for cell in row)]
    width = max((len(r) for r in rows), default=0)
    kept_rows, kept_cols, cut = cut_grid(list(range(len(rows))), list(range(width)))
    for c in cut:
        logger.warning("a CSV has %d %s; the first %d are kept", c["total"], c["what"], c["kept"])
    return Sheet(None, cut=cut, rows=[rows[r][:len(kept_cols)] + [""] * (len(kept_cols) - len(rows[r])) for r in kept_rows])


def extract_csv(path: str) -> str:
    """Render a CSV as a single GFM markdown table."""
    from .spreadsheet_extract import cut_text, markdown_table
    sheet = read_csv(path)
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
        lines.append(f"**Attachments (content not converted):** {', '.join(attachments)}")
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
    try:
        return part.get_content()
    except LookupError:   # a character set that nobody knows
        return part.get_payload(decode=True).decode("utf-8", "replace")


def _as_markdown(texts: list[tuple[str, bool]]) -> str:
    return "\n\n".join(filter(None, (
        _html_or_text_to_markdown(text) if is_html else text.strip() for text, is_html in texts)))


def _walk_mail(part, depth: int, names: list[str], mails: list[str], others: list[str],
               choices: int = 0) -> list[tuple[str, bool]]:
    """The texts of a part as (text, is it HTML). Adds the attachments to `names`
    and `mails`, and the version of a text that is not taken to `others`.
    `choices` counts the alternatives around this part: each compares all the text
    inside it, so after some of them all versions are kept without a choice."""
    kind, name = part.get_content_type(), part.get_filename()
    if kind == "message/rfc822":
        inner = part.get_payload(0) if part.is_multipart() else None
        if inner is None or depth >= MAX_MAIL_DEPTH:
            title = (inner.get("subject") if inner is not None else None) or name or "mail without a subject"
            mails.append(_mail_not_converted(title))
        else:
            mails.append(_attached_mail(_convert_mail(inner, depth + 1)))
        return []
    if part.is_multipart():
        choice = kind == "multipart/alternative" and choices < MAX_MAIL_DEPTH
        branches = [_walk_mail(p, depth, names, mails, others, choices + choice) for p in part.iter_parts()] if part.get_content_maintype() == "multipart" else []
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


def _convert_mail(msg, depth: int) -> str:
    names: list[str] = []
    mails: list[str] = []
    others: list[str] = []
    texts = _walk_mail(msg, depth, names, mails, others)
    body = _with_other_text(_as_markdown(texts), others)
    preamble = _format_email_preamble(
        msg.get("subject"),
        msg.get("from"),
        msg.get("to"),
        msg.get("cc"),
        msg.get("date"),
        names,
    )
    return _mail_text(preamble, body, mails)


def extract_eml(path: str) -> str:
    """Parse an .eml MIME message into a markdown preamble + body."""
    check_text_size(path)
    from email import policy
    from email.parser import BytesParser

    with open(path, "rb") as f:
        msg = BytesParser(policy=policy.default).parse(f)
    return _convert_mail(msg, 0)


def extract_msg(path: str) -> str:
    """Parse a .msg Outlook message into a markdown preamble + body."""
    check_text_size(path)
    from .msg_extract import read_msg

    return _outlook_text(read_msg(path))


def _outlook_text(fields: dict) -> str:
    recipients_to = fields["to"]
    if not recipients_to and fields["recipients"]:
        recipients_to = ", ".join(
            r["email"] or r["name"] or "" for r in fields["recipients"]
        ).strip(", ")

    # The first form of the body that holds a text: HTML, plain, RTF, HTML as a string.
    rtf = fields["rtf"]
    versions = [text for text in (
        _html_or_text_to_markdown(fields["html"] or ""),
        _html_or_text_to_markdown(fields["body"] or ""),
        _html_or_text_to_markdown(rtf) if fields["rtf_is_html"] else rtf,
        _html_or_text_to_markdown(fields["html_string"] or "")) if text.strip()]
    body = _with_other_text(versions[0], versions[1:]) if versions else ""
    if not body and fields["body_unread"]:
        body = BODY_NOT_CONVERTED
    preamble = _format_email_preamble(
        fields["subject"],
        fields["sender"],
        recipients_to,
        fields["cc"],
        fields["sent_date"],
        fields["attachments"],
    )
    return _mail_text(preamble, body, [
        _mail_not_converted(m) if isinstance(m, str) else _attached_mail(_outlook_text(m)) for m in fields["mails"]])


def extract_text(path: str, file_type: str, output_dir: str) -> str:
    """Dispatch to the right extractor for text/csv inputs.

    `file_type` is accepted for caller compatibility but dispatch is by
    extension so the mapping is uniform.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return extract_csv(path)
    if ext == ".txt":
        return extract_txt(path)
    if ext == ".md":
        return extract_md(path)
    if ext == ".rtf":
        return extract_rtf(path, output_dir)
    if ext in {".html", ".htm"}:
        return extract_html(path)
    if ext == ".eml":
        return extract_eml(path)
    if ext == ".msg":
        return extract_msg(path)
    if ext in {".xlsx", ".xlsm", ".xls", ".ods"}:
        from .spreadsheet_extract import extract_spreadsheet
        return extract_spreadsheet(path, output_dir)
    raise ValueError(f"extract_text: unsupported extension {ext}")
