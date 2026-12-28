"""CSV delimiter detection and recovery from unclosed quotes."""
import time

import pytest


@pytest.mark.parametrize("delimiter", [";", "\t"])
def test_an_open_quote_on_the_first_line_does_not_hide_the_sign(delimiter):
    from app import text_extract

    text = (f'"4 in pipe{delimiter}10{delimiter}20\n'
            f'Alpha{delimiter}Beta{delimiter}Gamma\n'
            f'Delta{delimiter}Epsilon{delimiter}Zeta\n')
    assert text_extract._csv_sign(text)[0] == delimiter
    assert text_extract._csv_rows(text) == [
        ['"4 in pipe', '10', '20'],
        ['Alpha', 'Beta', 'Gamma'],
        ['Delta', 'Epsilon', 'Zeta'],
    ]


def test_more_than_fifty_open_quotes_do_not_swallow_the_following_rows():
    from app import text_extract

    broken = ['"4 in pipe', '2']
    text = "Part,Size\n" + '"4 in pipe,2\n' * 55 + "Bolt,3\nNut,4\nPlate,5\nValve,6\n"
    assert text_extract._csv_rows(text) == (
        [["Part", "Size"]] + [broken] * 55 + [["Bolt", "3"], ["Nut", "4"], ["Plate", "5"], ["Valve", "6"]]
    )


def test_many_open_quotes_and_normal_rows_are_linear_and_not_lost():
    from app import text_extract

    text = "Part,Size\n" + '"4 in pipe,2\n' * 2000 + "Bolt,3\n" * 20000
    started = time.monotonic()
    rows = text_extract._csv_rows(text)
    elapsed = time.monotonic() - started
    broken = ['"4 in pipe', "2"]
    assert rows == [["Part", "Size"]] + [broken] * 2000 + [["Bolt", "3"]] * 20000
    assert elapsed < 5


def test_an_unquoted_comma_in_a_name_does_not_change_a_semicolon_file():
    from app import text_extract

    text = "Name;City;Price\n" + "".join(
        f"Person{n},Family;Town{n};{n},50\n" for n in range(20)
    )
    rows = text_extract._csv_rows(text)
    assert rows[0] == ["Name", "City", "Price"]
    assert rows[1] == ["Person0,Family", "Town0", "0,50"]
    assert rows[-1] == ["Person19,Family", "Town19", "19,50"]


def test_a_comma_file_with_a_semicolon_in_text_stays_unchanged():
    from app import text_extract

    text = "Id,Range;Unit\n" + "".join(f"{n},5;bar\n" for n in range(20))
    rows = text_extract._csv_rows(text)
    assert rows[0] == ["Id", "Range;Unit"]
    assert rows[-1] == ["19", "5;bar"]


def test_a_quoted_cell_with_a_line_break_stays_one_cell():
    from app import text_extract

    text = 'Key;Note\nAlpha;"first\nsecond"\nBeta;plain\n'
    assert text_extract._csv_rows(text) == [
        ["Key", "Note"], ["Alpha", "first\nsecond"], ["Beta", "plain"]
    ]


@pytest.mark.parametrize("text,first,last", [
    ("Name;City\n" + "Smith,John;Berlin\n" * 9, ["Name", "City"], ["Smith,John", "Berlin"]),
    ("Name;Note\n" + "Bolt;small,round,new\n" * 9, ["Name", "Note"], ["Bolt", "small,round,new"]),
    ("Name,Note\n" + "Bolt,small;round\n" * 9, ["Name", "Note"], ["Bolt", "small;round"]),
    ("Id,Range;Unit\n" + "1,0;bar\n" * 9, ["Id", "Range;Unit"], ["1", "0;bar"])])
def test_a_heading_without_a_comma_is_not_that_of_a_comma_file(text, first, last):
    from app import text_extract
    rows = text_extract._csv_rows(text)
    assert rows[0] == first and rows[-1] == last


def test_an_open_quote_in_the_last_line_keeps_its_cells():
    from app import text_extract
    assert text_extract._csv_rows('Part;Size;Length\nBolt;3;4\n"4 in pipe;10;20')[-1] == ['"4 in pipe', "10", "20"]


def test_quotes_that_stay_open_over_many_lines_take_no_long_time():
    from app import text_extract
    started = time.monotonic()
    assert len(text_extract._csv_rows("Part,Size\n" + '"a","b\n' * 30000)) == 30001
    assert time.monotonic() - started < 10


def test_a_quote_that_opens_again_in_each_line_takes_no_long_time():
    from app import text_extract
    started = time.monotonic()
    assert len(text_extract._csv_rows("Part,Size\n" + 'a","\n' * 30000 + 'x"y\n')) == 30002      # the last line breaks all of them
    assert time.monotonic() - started < 10


def test_a_blank_line_in_a_cell_stays_in_it():
    from app import text_extract
    assert text_extract._csv_rows('Key;Note\nAlpha;"first\n\nsecond"\nBeta;plain\n') == [
        ["Key", "Note"], ["Alpha", "first\n\nsecond"], ["Beta", "plain"]]
