"""Text files, CSV files and mails that are not UTF-8 or not in the usual form."""
import pytest

from app import text_extract as tx

TEXT = "Bolt 5 ±0.2 µm at 20 °C – „ok“ €\nsecond line"


@pytest.mark.parametrize("codec", ["utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "utf-32", "cp1252"])
@pytest.mark.parametrize("name", ["a.txt", "a.md"])
def test_the_character_set_of_a_text_file_is_found(tmp_path, codec, name):
    path = tmp_path / name
    path.write_bytes(TEXT.encode(codec))
    assert tx.extract_text(str(path), "text", str(tmp_path)) == TEXT


def test_one_broken_byte_in_utf8_does_not_change_the_rest(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes("20 °C, 5 µm, ".encode() + b"\xff" + " 3 Ω".encode())
    assert tx.extract_txt(str(path)) == "20 °C, 5 µm, \ufffd 3 Ω"


def test_bytes_that_windows_1252_does_not_have(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"20 \xb0C \x81 end")
    assert tx.extract_txt(str(path)).startswith("20 °C ") and tx.extract_txt(str(path)).endswith(" end")


def test_the_character_set_that_an_html_file_names(tmp_path):
    path = tmp_path / "a.html"
    path.write_bytes('<html><head><meta charset="windows-1251"></head><body><p>Насос 5 бар</p></body></html>'.encode("cp1251"))
    assert "Насос 5 бар" in tx.extract_html(str(path))
    path.write_bytes('<meta http-equiv="Content-Type" content="text/html; charset=no-such-set"><p>5 °C</p>'.encode("cp1252"))
    assert "5 °C" in tx.extract_html(str(path))
    path.write_bytes('<meta charset="iso-8859-1"><p>5 °C, 3 Ω</p>'.encode())      # says it wrongly: the bytes are UTF-8
    assert "5 °C, 3 Ω" in tx.extract_html(str(path))


def _rows(tmp_path, data):
    path = tmp_path / "a.csv"
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    return tx.read_csv(str(path)).rows


def test_a_csv_from_excel_in_windows_1252(tmp_path):
    assert _rows(tmp_path, "Part,Size\nBolt,5 ±0.2 µm\n".encode("cp1252")) == [["Part", "Size"], ["Bolt", "5 ±0.2 µm"]]


@pytest.mark.parametrize("data,rows", [
    ("Teil;Maß;Menge\nBolt;3,5;12,0\nNut;1,5;2,0\n", [["Teil", "Maß", "Menge"], ["Bolt", "3,5", "12,0"], ["Nut", "1,5", "2,0"]]),
    ("Bolt;3,5;12,0\nNut;1,5;2,0\n", [["Bolt", "3,5", "12,0"], ["Nut", "1,5", "2,0"]]),
    ("Part\tSize\nBolt, long\t5\n", [["Part", "Size"], ["Bolt, long", "5"]]),
    ("sep=;\nPart;Size\nBolt, long;5\n", [["Part", "Size"], ["Bolt, long", "5"]]),
    ("Part,Note\nBolt,long; thin\nNut,a; b\n", [["Part", "Note"], ["Bolt", "long; thin"], ["Nut", "a; b"]]),
    ('Part,Note\nBolt,"1,5; 2"\n', [["Part", "Note"], ["Bolt", "1,5; 2"]]),
    ("Only one column\nwith text; and more\n", [["Only one column"], ["with text; and more"]]),
    ('a;"b;c"\nd;"e\nf"\n', [["a", "b;c"], ["d", "e\nf"]]),
])
def test_the_sign_between_the_columns_is_found(tmp_path, data, rows):
    assert _rows(tmp_path, data) == rows


def test_a_quote_that_is_not_closed_does_not_take_the_next_rows(tmp_path):
    lines = ["Part,Size", '"4 in pipe,2', "Bolt,3", 'Nut,"a, b"', 'Plate,"two\nlines"']
    assert _rows(tmp_path, "\n".join(lines) + "\n") == [
        ["Part", "Size"], ['"4 in pipe', "2"], ["Bolt", "3"], ["Nut", "a, b"], ["Plate", "two\nlines"]]
    many = "Part,Size\n" + '"4 in pipe,2\n' + "Bolt,3\n" * 40000
    assert len(_rows(tmp_path, many)) == tx.read_csv(str(tmp_path / "a.csv")).cut[0]["kept"] or len(_rows(tmp_path, many)) == 40002


def test_a_cell_of_200000_characters_is_read(tmp_path):
    assert _rows(tmp_path, "a,b\n" + "x" * 200000 + ",1\n")[1][1] == "1"


def _mail(tmp_path, data):
    path = tmp_path / "a.eml"
    path.write_bytes(data)
    return tx.extract_eml(str(path))


@pytest.mark.parametrize("kind", ["Content-Type: text/plain\n", "Content-Type: text/plain; charset=us-ascii\n", ""])
@pytest.mark.parametrize("codec", ["utf-8", "cp1252"])
def test_a_mail_that_does_not_say_its_character_set(tmp_path, kind, codec):
    head = f"Subject: t\n{kind}Content-Transfer-Encoding: 8bit\n\n".encode()
    assert "Limit 40 °C" in _mail(tmp_path, head + "Limit 40 °C\n".encode(codec))


def test_the_status_part_of_a_mail_that_came_back(tmp_path):
    text = _mail(tmp_path, b"""Subject: Undelivered
MIME-Version: 1.0
Content-Type: multipart/report; report-type=delivery-status; boundary="b"

--b
Content-Type: text/plain

Your mail was not delivered.
--b
Content-Type: message/delivery-status

Reporting-MTA: dns; mail.example.com

Final-Recipient: rfc822; sam@example.com
Status: 5.1.1
--b--
""")
    assert "Your mail was not delivered." in text
    assert "sam@example.com" in text and "Status: 5.1.1" in text and "Reporting-MTA" in text
