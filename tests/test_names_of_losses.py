"""Names of lost mail and hidden slides. All documents and texts are made up."""

from email.message import EmailMessage
from pathlib import Path

import pytest

import app.msg_extract as msg_extract
import app.server as server_module
import app.structured_pipeline as sp
import app.text_extract as tx
from tests.test_cell_pages import _convert as _convert_with_page_range
from tests.test_missing_text import BODY, Client, _convert, _reply, production_contract  # noqa: F401
from tests.test_named_losses import _deep_eml, _LossModel, _mail_fields, _msg_with_fields, _stream_answer
from tests.test_server_structured import api_client  # noqa: F401
from tests.test_slide_notes import _slides, office  # noqa: F401
from tests.test_text_outside_the_page import BESIDE, SEEN, cropped


def test_deep_eml_names_the_mail_that_was_not_converted(tmp_path):
    path = tmp_path / "deep.eml"
    path.write_bytes(_deep_eml().as_bytes())
    cuts = []
    text = tx.extract_eml(str(path), cuts=cuts)
    cut = next(cut for cut in cuts if cut["what"] == "attached_mails")
    assert cut["names"] == ["Level 0"]
    assert cut["kept"] == msg_extract.MAX_MAIL_DEPTH
    assert cut["total"] == msg_extract.MAX_MAIL_DEPTH + 1
    assert "**Attached mail (content not converted):** Level 0" in text


def test_many_unconverted_mail_names_are_capped_without_capping_the_count(tmp_path):
    deep = _deep_eml()
    at_limit = deep
    for _ in range(msg_extract.MAX_MAIL_DEPTH):
        attached = next(part for part in at_limit.get_payload()
                        if part.get_content_type() == "message/rfc822")
        at_limit = attached.get_payload(0)
    # Plain attached mails at the depth limit are not converted. The old Level 0
    # attachment is lost as well, so 501 new ones make 502 losses in total.
    for n in range(501):
        inner = EmailMessage()
        inner["Subject"] = f"Lost {n}"
        inner.set_content("not converted")
        at_limit.add_attachment(inner)
    path = tmp_path / "many.eml"
    path.write_bytes(deep.as_bytes())
    cuts = []
    tx.extract_eml(str(path), cuts=cuts)
    cut = next(cut for cut in cuts if cut["what"] == "attached_mails")
    assert len(cut["names"]) == 500
    expected_names = {"Level 0"} | {f"Lost {n}" for n in range(501)}
    assert len(set(cut["names"])) == 500
    assert set(cut["names"]) <= expected_names
    assert cut["kept"] == msg_extract.MAX_MAIL_DEPTH
    assert cut["total"] - cut["kept"] == 502


def test_an_unreadable_outlook_attached_mail_is_named(tmp_path, monkeypatch):
    inner = _mail_fields(subject="Inner", unread=True)
    text, cuts = _msg_with_fields(
        tmp_path, monkeypatch, _mail_fields(body="Outer body", mails=[inner, "Lost mail"]),
    )
    cut = next(cut for cut in cuts if cut["what"] == "attached_mails")
    assert cut["names"] == ["Lost mail"]
    assert cut["kept"] == 1
    assert cut["total"] == 2
    assert "**Attached mail (content not converted):** Lost mail" in text


def test_no_lost_attached_mail_means_no_attached_mail_cut(tmp_path, monkeypatch):
    """Passes today: no attached mail is lost, so no such entry exists."""
    _text, cuts = _msg_with_fields(
        tmp_path, monkeypatch,
        _mail_fields(mails=[_mail_fields(subject="Inner", body="Inner body")]),
    )
    assert not any(cut["what"] == "attached_mails" for cut in cuts)


def test_hidden_slides_are_named_without_losing_their_sentence(tmp_path, office):
    path = _slides(tmp_path / "hidden.pptx", [([], False), ([], True), ([], True)])
    answer = _convert(path, tmp_path, Client(_reply(BODY)))
    log = answer["processing_log"]
    assert log["hidden_slides"] == [2, 3]
    assert log["hidden_slides_count"] == 2
    assert "This slide is hidden in the presentation." in answer["markdown"]


def test_hidden_slide_keys_are_absent_outside_the_selection_and_without_hidden_slides(tmp_path, office):
    """Passes today: these two cases already have neither key."""
    hidden = _slides(tmp_path / "hidden.pptx", [([], False), ([], True), ([], True)])
    range_dir = tmp_path / "range"
    range_dir.mkdir()
    answer = _convert_with_page_range(hidden, range_dir, Client(_reply(BODY)), page_range=(1, 1))
    log = answer["processing_log"]
    assert "hidden_slides" not in log
    assert "hidden_slides_count" not in log

    plain = _slides(tmp_path / "plain.pptx", [([], False)] * 3)
    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    answer = _convert(plain, plain_dir, Client(_reply(BODY)))
    log = answer["processing_log"]
    assert "hidden_slides" not in log
    assert "hidden_slides_count" not in log


@pytest.mark.parametrize("kind", ["pdf", "mail", "slides"])
def test_both_routes_carry_the_new_loss_fields(api_client, monkeypatch, tmp_path, office, kind):
    monkeypatch.setenv("SHREW_MISSING_TEXT", "add" if kind == "pdf" else "0")      # without the check there is no outside_page_text
    monkeypatch.setenv("SHREW_DOC_SUMMARY_MODE", "off")
    monkeypatch.setattr(server_module._config, "vlm_concurrency", 1)
    if kind == "mail":
        upload = _deep_eml().as_bytes()
        filename = "deep.eml"
        expected_cut = [{
            "sheet": None, "what": "attached_mails",
            "kept": msg_extract.MAX_MAIL_DEPTH, "total": msg_extract.MAX_MAIL_DEPTH + 1,
            "names": ["Level 0"],
        }]
    elif kind == "slides":
        upload = Path(_slides(tmp_path / "hidden.pptx", [([], False), ([], True), ([], True)])).read_bytes()
        filename = "hidden.pptx"
        expected_cut = []
    else:
        path = cropped(tmp_path, SEEN + BESIDE)
        upload = Path(path).read_bytes()
        filename = "cropped.pdf"
        expected_cut = []

    answers = []
    for route in ("/v1/convert", "/v1/convert/stream"):
        model = _LossModel()
        monkeypatch.setattr(server_module, "VLMClient", lambda *a, _model=model, **k: _model)
        monkeypatch.setattr(sp, "VLMClient", lambda *a, _model=model, **k: _model)
        reply = api_client.post(
            route, data={"pipeline_mode": "structured"}, files={"file": (filename, upload)},
        )
        assert reply.status_code == 200, reply.text
        answers.append(reply.json() if route == "/v1/convert" else _stream_answer(reply))

    whole, streamed = answers
    whole_log, streamed_log = whole["processing_log"], streamed["processing_log"]
    if kind == "pdf":
        assert whole_log["outside_page_text_lines"] == 2
        assert {(entry["page"], entry["text"]) for entry in whole_log["outside_page_text"]} == {
            (1, item[2]) for item in BESIDE}
    if kind == "slides":
        assert whole_log["hidden_slides"] == [2, 3] and whole_log["hidden_slides_count"] == 2
    assert whole_log["content_cut"] == expected_cut
    for key in ("outside_page_text", "outside_page_text_lines", "hidden_slides", "hidden_slides_count", "content_cut"):
        assert streamed_log.get(key) == whole_log.get(key)
