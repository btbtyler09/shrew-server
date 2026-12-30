"""Form-field values outside the visible PDF page. All texts are made up."""

from tests.form_files import choice, text_field
from tests.test_missing_text import Client, _convert, _reply, production_contract  # noqa: F401
from tests.test_text_outside_the_page import SEEN, cropped


def test_an_outside_text_field_is_named_only_by_its_value(tmp_path):
    fields = [
        text_field("on", "73.25", (100, 500, 180, 514)),
        text_field("off", "99.75", (400, 300, 480, 314)),
    ]
    path = cropped(tmp_path, SEEN, fields)
    answer = _convert(path, tmp_path, Client(_reply([item[2] for item in SEEN] + ["73.25"])))
    log = answer["processing_log"]
    assert log["outside_page_text_lines"] == 1
    assert log["outside_page_text"] == [{"page": 1, "text": "99.75"}]
    assert "99.75" not in answer["markdown"]


def test_an_outside_choice_names_only_the_chosen_value(tmp_path):
    options = ["First option", "Chosen value", "Last option"]
    fields = [choice("list", "Chosen value", options, (400, 300, 480, 314))]
    path = cropped(tmp_path, SEEN, fields)
    answer = _convert(path, tmp_path, Client(_reply([item[2] for item in SEEN])))
    log = answer["processing_log"]
    assert log["outside_page_text_lines"] == 1
    assert log["outside_page_text"] == [{"page": 1, "text": "Chosen value"}]
    assert all(option not in answer["markdown"] for option in options)


def test_a_text_line_and_an_outside_field_are_both_named(tmp_path):
    fields = [text_field("off", "99.75", (400, 200, 480, 214))]
    path = cropped(tmp_path, [*SEEN, (330, 300, "Outside remark 4711")], fields)
    answer = _convert(path, tmp_path, Client(_reply([item[2] for item in SEEN])))
    log = answer["processing_log"]
    assert log["outside_page_text_lines"] == 2
    assert len(log["outside_page_text"]) == 2
    assert {(entry["page"], entry["text"]) for entry in log["outside_page_text"]} == {
        (1, "Outside remark 4711"), (1, "99.75")}


def test_password_and_hidden_fields_outside_the_page_are_not_named(tmp_path):
    """Passes today: both outside-page keys are already absent."""
    fields = [
        text_field("password", "Secret password", (400, 300, 480, 314), flags=8192),
        {**text_field("hidden", "Secret hidden", (400, 200, 480, 214)), "f": 2},
    ]
    path = cropped(tmp_path, SEEN, fields)
    answer = _convert(path, tmp_path, Client(_reply([item[2] for item in SEEN])))
    log = answer["processing_log"]
    assert "outside_page_text" not in log
    assert "outside_page_text_lines" not in log


def test_a_long_outside_line_is_shortened_but_its_length_is_kept(tmp_path):
    long = ("madeup " * 500)[:3000]
    short = "Short outside line"
    assert len(long) == 3000
    path = cropped(tmp_path, [*SEEN, (330, 300, long), (330, 200, short)])
    answer = _convert(path, tmp_path, Client(_reply([item[2] for item in SEEN])))
    entries = answer["processing_log"]["outside_page_text"]
    long_entry = next(entry for entry in entries if entry["text"] == long[:1000])
    short_entry = next(entry for entry in entries if entry["text"] == short)
    assert long_entry["page"] == 1
    assert long_entry["characters"] == 3000
    assert "characters" not in short_entry
