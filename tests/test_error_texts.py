"""The error texts for people. Callers sort a failed document by words in these
texts, so a new text must keep the class of the old one."""
import ast
import pathlib
import re

import pytest

APP = pathlib.Path(__file__).parents[1] / "app"

# In this order: the first words that match give the class.
CLASSES = [("model_unavailable", ("model_unavailable", "model unavailable")),
           ("out of memory", ("out of memory", "oom", "memoryerror")),
           ("disk full", ("no space left", "disk full")),
           ("timeout", ("timed out", "timeout")),
           ("connection refused", ("connection refused",)),
           ("tls", ("tls", "certificate", "ssl")),
           ("not found", ("no such file", "file does not exist", "not found")),
           ("access denied", ("permission denied", "access denied")),
           ("invalid document", ("unsupported", "corrupt", "invalid document")),
           ("repetition", ("repetition_abort",))]

# The text up to v0.6.2, the file, and the start of the text now.
TEXTS = [
    ("request body {} MB exceeds MAX_UPLOAD_MB={}", "server.py", "The request body is "),
    ("Unsupported file type: {}", "rasterizer.py", "Unsupported file type: "),
    ("File too large (max {} MB; set MAX_UPLOAD_MB to raise)", "server.py", "The file is larger than "),
    ("Server not ready", "server.py", "The server is not ready."),
    ("No model specified. Set VLM_MODEL or pass model field.", "server.py", "No model is set."),
    ("Invalid page range: {}. Use '1-5' or '3'.", "server.py", "The page range "),
    ("VLM server unavailable", "server.py", "There is no answer from the model server at the moment."),
    ("Shrew VLM server unavailable", "server.py", "There is no answer from the Doc Processing model server at the moment."),
    ("conversion cancelled", "server.py", "The conversion was stopped."),
    ("model backend unreachable: {} consecutive transport errors and the socket probe failed", "server.py",
     "There is no answer from the model server: "),
    ("consecutive empty completions — restart the model server", "server.py", "All answers of the model server"),
    ("rasterization timed out after {}s (worker killed; document skipped, server unaffected)", "rasterizer.py",
     "Rasterization timed out after "),
    ("rasterization worker crashed (exit code {}) — likely a malformed PDF or a PDFium fault; the server is unaffected",
     "rasterizer.py", "Rasterization crashed "),
    ("rasterization failed in worker:\n{}", "rasterizer.py", "Rasterization failed."),
    ("LibreOffice conversion timed out after {}s for {}", "rasterizer.py", "LibreOffice conversion timed out"),
    ("LibreOffice conversion failed for {}: {}", "rasterizer.py", "LibreOffice conversion failed."),
    ("LibreOffice did not produce expected PDF at {}", "rasterizer.py", "The LibreOffice conversion gave no PDF"),
    ("LibreOffice did not produce expected xlsx at {}", "spreadsheet_extract.py", "The LibreOffice conversion gave no"),
    ("LibreOffice did not produce expected text at {}", "text_extract.py", "The LibreOffice conversion gave no"),
    ("workbook declares {} MB uncompressed (cap {} MB) — rejected as a zip-bomb risk (raise "
     "SPREADSHEET_MAX_UNCOMPRESSED_MB if legitimate)", "spreadsheet_extract.py", "The workbook is "),
    ("a part of the file is larger than {} MB when unpacked", "ooxml.py", "A part of the file is larger than "),
    ("Failed to load workbook {}: {}", "spreadsheet_extract.py", "The workbook was not opened"),
    ("Failed to load workbook {}: no sheet could be read", "spreadsheet_extract.py", "The workbook was not converted: no"),
    ("{} is {} MB — text-family inputs are capped at MAX_TEXT_MB={} MB (raise the env var if legitimate)",
     "text_extract.py", "The file is {} MB. It was not converted. The limit for text files"),
    ("Page range {}-{} is outside document ({} pages)", "pipeline.py", "Page range "),
    ("{}/{} pages failed VLM transcription after all retries (pages: {})", "pipeline.py", "{} of {} pages have no text"),
    ("model backend unreachable: no answer for any of {} text pages", "structured_pipeline.py",
     "There is no answer from the model server for any of"),
    ("model backend unreachable: {} consecutive transport failures (through page {}) — aborting rather than failing "
     "every remaining page", "structured_pipeline.py", "There is no answer from the model server: {}"),
    ("model backend unreachable: no page got an answer", "structured_pipeline.py",
     "There is no answer from the model server for any page"),
    ("the model gave an empty answer for {} of {} pages that have text or a picture; the model server is up",
     "structured_pipeline.py", "{} of {} pages that have text or a picture"),
    ("the answer would be empty, but {} of {} pages have text or a picture (page status: {})", "structured_pipeline.py",
     "The result has no text, but "),
    ("the file has content, and no text was found in it", "structured_pipeline.py", "The file has content, but"),
    ("scratch space full: uploaded documents are held in memory only and the in-memory scratch dir has no room for this "
     "request; retry later or raise the scratch tmpfs size", "scratch.py", "scratch space full"),
]


# The document is the cause, and not the server.
DOCUMENT = ("malformed pdf", "invalid zip", "unidentifiedimage")


def sort(text: str) -> tuple[str, bool]:
    text = text.lower()
    return (next((name for name, words in CLASSES if any(w in text for w in words)), ""),
            any(w in text for w in DOCUMENT))


def texts_in(file: str) -> list[str]:
    """All texts of the file; {} is a value that is filled in."""
    out = []
    for node in ast.walk(ast.parse((APP / file).read_text(encoding="utf-8"))):
        if isinstance(node, ast.JoinedStr):
            out.append("".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.append(node.value)
    return out


@pytest.mark.parametrize("old, file, start", TEXTS, ids=[t[2] for t in TEXTS])
def test_a_new_text_keeps_the_class_of_the_old_one(old, file, start):
    new = [t for t in texts_in(file) if t.startswith(start)]
    assert new, f"no text in {file} starts with {start!r}"
    # A whole sentence, and not the first part of an f-string (ast gives both).
    assert any(re.search(r"[.}]$", t) for t in new), new
    assert {sort(t) for t in new if re.search(r"[.}]$", t)} == {sort(old)}


def test_the_classes_that_callers_need():
    assert [sort(t)[0] for t in ("Rasterization timed out after 5s.", "Unsupported file type: .xyz.",
                              "scratch space full: there is no room")] == ["timeout", "invalid document", "out of memory"]
