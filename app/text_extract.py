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

logger = logging.getLogger("shrew.text_extract")

_HTML_MARKERS = re.compile(r"<(html|body|div|p|br|table|a\s|span|h[1-6])", re.IGNORECASE)


def _html_or_text_to_markdown(content: str) -> str:
    """Convert a body string to markdown. If it looks like HTML, parse + convert.
    Otherwise return as-is (already plain text).
    """
    if not content:
        return ""
    if _HTML_MARKERS.search(content):
        from bs4 import BeautifulSoup
        from markdownify import markdownify

        soup = BeautifulSoup(content, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        return markdownify(str(soup), heading_style="ATX").strip()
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
            f"{os.path.basename(path)} is {size / 1e6:.0f} MB — text-family "
            f"inputs are capped at MAX_TEXT_MB={MAX_TEXT_MB:.0f} MB "
            f"(raise the env var if legitimate)")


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
            f"LibreOffice did not produce expected text at {txt_path}"
        )
    return Path(txt_path).read_text(encoding="utf-8", errors="replace")


def extract_html(path: str) -> str:
    """Parse HTML, strip scripts/styles, convert to markdown."""
    check_text_size(path)
    from bs4 import BeautifulSoup
    from markdownify import markdownify

    raw = Path(path).read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return markdownify(str(soup), heading_style="ATX").strip()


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
    return Sheet(None, cut=cut, rows=[(rows[r] + [""] * width)[:len(kept_cols)] for r in kept_rows])


def extract_csv(path: str) -> str:
    """Render a CSV as a single GFM markdown table."""
    from .spreadsheet_extract import cut_text, markdown_table
    sheet = read_csv(path)
    return "\n\n".join([markdown_table(sheet.rows), *cut_text(sheet)]).strip()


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


def extract_eml(path: str) -> str:
    """Parse an .eml MIME message into a markdown preamble + body."""
    check_text_size(path)
    from email import policy
    from email.parser import BytesParser

    with open(path, "rb") as f:
        msg = BytesParser(policy=policy.default).parse(f)

    body_part = msg.get_body(preferencelist=("plain", "html"))
    if body_part is None:
        body_text = ""
    else:
        content = body_part.get_content()
        if body_part.get_content_type() == "text/html":
            body_text = _html_or_text_to_markdown(content)
        else:
            body_text = content.strip()

    attachments = [
        a.get_filename() or "forwarded message" for a in msg.iter_attachments()
        if a.get_filename() or a.get_content_type() == "message/rfc822"
    ]
    preamble = _format_email_preamble(
        msg.get("subject"),
        msg.get("from"),
        msg.get("to"),
        msg.get("cc"),
        msg.get("date"),
        attachments,
    )
    return f"{preamble}\n\n{body_text}".strip() if preamble else body_text


def extract_msg(path: str) -> str:
    """Parse a .msg Outlook message into a markdown preamble + body."""
    check_text_size(path)
    from .msg_extract import read_msg

    fields = read_msg(path)

    recipients_to = fields["to"]
    if not recipients_to and fields["recipients"]:
        recipients_to = ", ".join(
            r["email"] or r["name"] or "" for r in fields["recipients"]
        ).strip(", ")

    body_source = fields["html"] or fields["body"] or ""
    body = _html_or_text_to_markdown(body_source)
    preamble = _format_email_preamble(
        fields["subject"],
        fields["sender"],
        recipients_to,
        fields["cc"],
        fields["sent_date"],
        fields["attachments"],
    )
    return f"{preamble}\n\n{body}".strip() if preamble else body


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
