"""Named losses in processing_log.content_cut, with made-up documents."""

import json
import time
from email.message import EmailMessage

import pytest
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference

import app.cell_pages as cell_pages
import app.msg_extract as msg_extract
import app.pipeline as old_pipeline
import app.rasterizer as rasterizer
import app.server as server_module
import app.spreadsheet_extract as se
import app.structured_pipeline as sp
import app.text_extract as tx
import app.word_text as word_text
from app.models import PipelineConfig
from tests.test_missing_text import _pdf, _reply  # noqa: F401
from tests.test_server_structured import api_client  # noqa: F401


CHART_UNREADABLE = "### Chart\n\nThis chart was not read. Open the file to see it."
CHART_GOOD = "### Chart (bar): Q7\n\n| A |\n| --- |\n| 1 |"
CHART_LARGE = ("### Chart (bar): Q7\n\nThe data of this chart is too large to repeat. "
               "It is in the source of the chart.")
CHART_TEXTS = [CHART_UNREADABLE, CHART_GOOD, CHART_LARGE]


def _chart_book(path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Sheet Q"
    ws.append(["A"])
    ws.append([1])
    chart = BarChart()
    chart.add_data(Reference(ws, min_col=1, min_row=1, max_row=2), titles_from_data=True)
    ws.add_chart(chart, "C2")
    wb.save(path)


def _chart_cuts(sheet):
    return [
        {"sheet": sheet.name, "what": "charts", "kept": 2, "total": 3},
        {"sheet": sheet.name, "what": "chart_data", "kept": 2, "total": 3},
    ]


def test_chart_losses_are_counted_without_new_sentences(tmp_path, monkeypatch):
    path = tmp_path / "charts.xlsx"
    _chart_book(path)
    monkeypatch.setattr(se, "_render_charts", lambda *args: list(CHART_TEXTS))

    sheet = se.read_workbook(str(path), str(tmp_path))[0]
    expected = _chart_cuts(sheet)
    assert cell_pages.content_cut([sheet]) == expected
    assert se.cut_text(sheet) == []

    (tmp_path / "raw").mkdir()
    raw = sp._raw_deterministic(
        str(path), str(tmp_path / "raw"), PipelineConfig(vlm_url="http://unused", vlm_model="m"),
        "spreadsheet", time.time(), None,
    )
    assert raw.processing_log["content_cut"] == expected
    assert raw.processing_log["page_notes"] == []
    assert raw.processing_log["failed_page_numbers"] == []
    assert CHART_UNREADABLE in raw.clean_markdown
    assert "The data of this chart is too large to repeat." in raw.clean_markdown


def test_chart_cut_entries_alone_make_no_cut_text():
    sheet = se.Sheet("Q", cut=[
        {"what": "charts", "kept": 1, "total": 2},
        {"what": "chart_data", "kept": 1, "total": 2},
    ])
    assert se.cut_text(sheet) == []


def _mail_fields(*, subject="Outer", body="Readable body", unread=False, mails=()):
    return {
        "subject": subject, "sender": None, "to": None, "cc": None, "sent_date": None,
        "body": None if unread else body, "html": None, "html_string": None,
        "rtf": "", "rtf_is_html": False,
        "body_unread": unread, "recipients": [], "attachments": [], "mails": list(mails),
    }


def _msg_with_fields(tmp_path, monkeypatch, fields):
    path = tmp_path / "mail.msg"
    path.write_bytes(b"made-up mail")
    monkeypatch.setattr(msg_extract, "read_msg", lambda _path: fields)
    cuts = []
    text = tx.extract_msg(str(path), cuts=cuts)
    return text, cuts


def test_unreadable_nested_mail_body_and_unconverted_attachment(tmp_path, monkeypatch):
    inner = _mail_fields(subject="Inner", unread=True)
    text, cuts = _msg_with_fields(
        tmp_path, monkeypatch, _mail_fields(body="Outer body", mails=[inner, "Lost mail"]),
    )
    assert tx.BODY_NOT_CONVERTED in text
    assert cuts == [
        {"sheet": None, "what": "mail_body", "kept": 0, "total": 1},
        {"sheet": None, "what": "attached_mails", "kept": 1, "total": 2, "names": ["Lost mail"]},
    ]


def test_attached_mails_have_no_entry_when_every_one_is_converted(tmp_path, monkeypatch):
    _text, cuts = _msg_with_fields(
        tmp_path, monkeypatch, _mail_fields(mails=[_mail_fields(subject="Inner", body="Inner body")]),
    )
    assert cuts == []


def _deep_eml():
    inner = EmailMessage()
    inner["Subject"] = "Level 0"
    inner.set_content("level zero")
    for level in range(1, msg_extract.MAX_MAIL_DEPTH + 2):
        outer = EmailMessage()
        outer["Subject"] = f"Level {level}"
        outer.set_content(f"level {level}")
        outer.add_attachment(inner)
        inner = outer
    return inner


def test_eml_counts_attached_mails_at_every_level(tmp_path):
    path = tmp_path / "deep.eml"
    path.write_bytes(_deep_eml().as_bytes())
    cuts = []
    text = tx.extract_eml(str(path), cuts=cuts)
    assert "**Attached mail (content not converted):**" in text
    assert cuts == [{
        "sheet": None, "what": "attached_mails",
        "kept": msg_extract.MAX_MAIL_DEPTH, "total": msg_extract.MAX_MAIL_DEPTH + 1, "names": ["Level 0"],
    }]


@pytest.mark.parametrize("accepted,kept", [(True, 0), (False, 1)])
def test_tracked_changes_record_what_stays_side_by_side(tmp_path, monkeypatch, accepted, kept):
    path = tmp_path / "changes.docx"
    path.write_bytes(b"made-up word file")
    monkeypatch.setattr(rasterizer, "word_file", lambda *_args: str(path))
    monkeypatch.setattr(sp, "check_workbook_zip_size", lambda *_args: None)
    monkeypatch.setattr(word_text, "has_changes", lambda _path: True)
    monkeypatch.setattr(word_text, "comments", lambda _path: [])
    monkeypatch.setattr(rasterizer, "changes_were_accepted", lambda _out: accepted)

    chunks, cuts = sp._changes_and_comments(str(path), str(tmp_path), [{"page": 1}])
    assert chunks[0]["title"] == "Tracked changes"
    assert cuts == [{"sheet": None, "what": "tracked_changes", "kept": kept, "total": 1}]


def test_raw_csv_keeps_the_existing_row_cut_and_empty_page_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(se, "SPREADSHEET_MAX_ROWS", 1)
    path = tmp_path / "rows.csv"
    path.write_text("A,B\n1,2\n3,4\n")
    (tmp_path / "raw").mkdir()
    result = sp._raw_deterministic(
        str(path), str(tmp_path / "raw"), PipelineConfig(vlm_url="http://unused", vlm_model="m"),
        "csv", time.time(), None,
    )
    assert result.processing_log["content_cut"] == [
        {"sheet": None, "what": "rows", "kept": 1, "total": 3},
    ]
    assert result.processing_log["page_notes"] == []
    assert result.processing_log["failed_page_numbers"] == []


def test_old_text_pipeline_uses_the_same_mail_losses(tmp_path):
    path = tmp_path / "deep.eml"
    path.write_bytes(_deep_eml().as_bytes())
    result = old_pipeline.run_pipeline(
        str(path), str(tmp_path / "old"),
        old_pipeline.PipelineConfig(vlm_url="http://unused", vlm_model="m", skip_stage3=True),
    )
    assert result.processing_log["content_cut"] == [{
        "sheet": None, "what": "attached_mails",
        "kept": msg_extract.MAX_MAIL_DEPTH, "total": msg_extract.MAX_MAIL_DEPTH + 1, "names": ["Level 0"],
    }]
    assert result.processing_log["page_notes"] == []
    assert result.processing_log["failed_page_numbers"] == []


def test_a_chart_that_only_quotes_our_sentence_is_not_a_loss(tmp_path, monkeypatch):
    path = tmp_path / "charts.xlsx"
    _chart_book(path)
    quoted = [f"### Chart (bar): {said}\n\n| A |\n| --- |\n| 1 |" for said in (se._CHART_NOT_READ, se._CHART_DATA_TOO_LARGE)]
    monkeypatch.setattr(se, "_render_charts", lambda *args: quoted)
    assert se.read_workbook(str(path), str(tmp_path))[0].cut == []


def test_the_list_in_place_of_a_summary_has_no_words_about_our_reading():
    sheet = se.Sheet(None, rows=[["A", "B"], ["1", "2"]])
    assert cell_pages.sheet_list([sheet]) == cell_pages._overview(sheet)


class _LossModel:
    model = "shrew-test"
    base_url = "http://unused"

    def __init__(self, fail_page=None):
        self.fail_page = fail_page
        self.page_calls = 0

    def is_ready(self):
        return True

    def readiness_snapshot(self):
        return {"ready": True, "age_s": 0, "ever_ok": True}

    def chat_completion(self, messages, **_kwargs):
        if "image_url" in str(messages):
            self.page_calls += 1
            if self.page_calls == self.fail_page:
                raise ConnectionError("made-up page loss")
        return {"choices": [{"finish_reason": "stop", "message": {"content": _reply(["Readable text"])}}]}


def _stream_answer(reply):
    events = [json.loads(line[5:]) for line in reply.text.splitlines() if line.startswith("data:")]
    complete = [event for event in events if "result" in event]
    assert complete, reply.text
    return complete[-1]["result"]


@pytest.mark.parametrize("mode", ["structured", "raw"])
@pytest.mark.parametrize("kind", ["mail", "pdf"])
def test_stream_final_result_has_the_same_loss_fields(api_client, monkeypatch, tmp_path, mode, kind):
    monkeypatch.setenv("SHREW_MISSING_TEXT", "0")
    monkeypatch.setenv("SHREW_DOC_SUMMARY_MODE", "off")
    monkeypatch.setattr(server_module._config, "vlm_concurrency", 1)
    if kind == "mail":
        upload = _deep_eml().as_bytes()
        filename = "deep.eml"
        expected_cut = [{
            "sheet": None, "what": "attached_mails",
            "kept": msg_extract.MAX_MAIL_DEPTH, "total": msg_extract.MAX_MAIL_DEPTH + 1, "names": ["Level 0"],
        }]
        expected_failed = []
    else:
        upload = _pdf(tmp_path / "lost.pdf", [[], [], []], footer=False).read_bytes()
        filename = "lost.pdf"
        expected_cut = []
        expected_failed = [2]

    answers = []
    for route in ("/v1/convert", "/v1/convert/stream"):
        model = _LossModel(fail_page=2 if kind == "pdf" else None)
        monkeypatch.setattr(server_module, "VLMClient", lambda *a, _model=model, **k: _model)
        monkeypatch.setattr(sp, "VLMClient", lambda *a, _model=model, **k: _model)
        reply = api_client.post(
            route, data={"pipeline_mode": mode}, files={"file": (filename, upload)},
        )
        assert reply.status_code == 200, reply.text
        answers.append(reply.json() if route == "/v1/convert" else _stream_answer(reply))

    whole, streamed = answers
    for key in ("failed_page_numbers", "page_notes", "content_cut"):
        assert key in streamed["processing_log"]
        assert streamed["processing_log"][key] == whole["processing_log"].get(key)
    assert whole["processing_log"]["failed_page_numbers"] == expected_failed
    assert whole["processing_log"]["page_notes"] == []
    assert whole["processing_log"]["content_cut"] == expected_cut
