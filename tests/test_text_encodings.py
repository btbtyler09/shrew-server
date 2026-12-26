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


WORDS = "Plant report, 20 \u00b0C"


def _html(tmp_path, name, data):
    path = tmp_path / "a.html"
    path.write_bytes(b'<html><head><meta charset="' + name.encode() + b'"></head><body><p>' + data + b"</p></body></html>")
    return tx.extract_html(str(path)).strip()


@pytest.mark.parametrize("name", ["utf-16", "UTF-16LE", "utf-16be", "utf-32", "utf-8", "unicode", "utf-7", "unicode_escape", "raw_unicode_escape",
                                  "punycode", "idna", "rot13", "hex", "base64", "zlib", "cp037", "mbcs", "undefined", "utf_8_sig", "no-such-set"])
def test_a_wrong_set_in_an_html_file_does_not_change_the_text(tmp_path, name):
    assert _html(tmp_path, name, WORDS.encode("cp1252")) == WORDS
    assert _html(tmp_path, name, WORDS.encode()) == WORDS
    text = _html(tmp_path, name, rb"C:\new\table +ADw-script+AD4- " + "\u00b0".encode("cp1252"))
    assert "+ADw-script+AD4-" in text and "\n" not in text and "\t" not in text and "table" in text and text.endswith("\u00b0")


@pytest.mark.parametrize("name", ["iso-8859-1", "ISO_8859-1", "latin1", "latin-1", "l1", "cp819", "us-ascii", "ascii", "windows-1252", "x-cp1252"])
def test_latin_1_means_windows_1252(tmp_path, name):
    said = "He said \u201cyes\u201d \u2013 5 \u20ac"
    assert _html(tmp_path, name, said.encode("cp1252")) == said
    head = f"Subject: t\nContent-Type: text/plain; charset={name}\nContent-Transfer-Encoding: 8bit\n\n".encode()
    assert said in _mail(tmp_path, head + said.encode("cp1252") + b"\n")


@pytest.mark.parametrize("name, codec, text", [
    ("windows-1251", "cp1251", "\u041d\u0430\u0441\u043e\u0441 5 \u0431\u0430\u0440"), ("koi8-r", "koi8-r", "\u041d\u0430\u0441\u043e\u0441"),
    ("iso-8859-2", "iso8859-2", "Zesp\u00f3\u0142 pomp"), ("iso-8859-9", "cp1254", "Bas\u0131n\u00e7 \u201c5\u201d"), ("windows-874", "cp874", "\u0e1b\u0e31\u0e4a\u0e21"),
    ("shift_jis", "cp932", "\u30dd\u30f3\u30d7 \u2460"), ("x-sjis", "cp932", "\u30dd\u30f3\u30d7"), ("euc-jp", "euc_jp", "\u30dd\u30f3\u30d7"),
    ("iso-2022-jp", "iso2022_jp", "\u30dd\u30f3\u30d7"), ("gb2312", "gb18030", "\u6c34\u6cf5 \u9555"), ("big5", "big5", "\u6c34\u6cf5"),
    ("ks_c_5601-1987", "cp949", "\ud38c\ud504 \ub620"), ("euc-kr", "cp949", "\ud38c\ud504"), ("macintosh", "mac_roman", "20 \u00b0C \u201cok\u201d")])
def test_the_sets_that_a_browser_knows(tmp_path, name, codec, text):
    assert _html(tmp_path, name, text.encode(codec)) == text
    head = f"Subject: t\nContent-Type: text/plain; charset={name}\nContent-Transfer-Encoding: 8bit\n\n".encode()
    assert text in _mail(tmp_path, head + text.encode(codec) + b"\n")


@pytest.mark.parametrize("name, data, text", [
    ("unicode_escape", rb"C:\new\table", r"C:\new\table"), ("punycode", b"plant-report", "plant-report"), ("utf-16", b"plant report", "plant report"),
    ("utf-16", "Limit 40 \u00b0C".encode("utf-16"), "Limit 40 \u00b0C"), ("utf-7", b"Limit 40 +ALA-C", "Limit 40 \u00b0C"),
    ("utf-16le", "\u6c34\u6cf5\u538b\u529b 5".encode("utf-16-le"), "\u6c34\u6cf5\u538b\u529b 5"),
    ("no-such-set", "Limit 40 \u00b0C".encode("cp1252"), "Limit 40 \u00b0C"), ("utf-8", "Limit 40 \u00b0C".encode("cp1252"), "Limit 40 \u00b0C")])
def test_the_set_that_a_mail_names(tmp_path, name, data, text):
    import base64
    head = f"Subject: t\nMIME-Version: 1.0\nContent-Type: text/plain; charset={name}\nContent-Transfer-Encoding: base64\n\n".encode()
    assert _mail(tmp_path, head + base64.b64encode(data) + b"\n").rstrip().endswith(text)


@pytest.mark.parametrize("name, python", [
    ("gb_2312-80", "gb18030"), ("csGB2312", "gb18030"), ("windows-31j", "cp932"), ("cn-big5", "cp950"), ("x-x-big5", "cp950"), ("ksc_5601", "cp949"),
    ("ks_c_5601-1989", "cp949"), ("koi8-ru", "koi8-u"), ("koi8", "koi8-r"), ("mac", "mac-roman"), ("x-mac-ukrainian", "mac-cyrillic"),
    ("iso88591", "cp1252"), ("iso88599", "cp1254"), ("iso88592", "iso8859-2"), ("iso885915", "iso8859-15"), ("csISOLatin9", "iso8859-15"),
    ("iso885911", "cp874"), ("logical", "iso8859-8"), ("visual", "iso8859-8"), ("iso-8859-8-i", "iso8859-8"), ("iso-8859-6-i", "iso8859-6"),
    ("sun_eu_greek", "iso8859-7"), ("unicode", None), ("ucs-2", None), ("x-user-defined", None), ("windows-9999", None), ("", None)])
def test_the_names_of_the_standard_that_python_does_not_know(name, python):
    assert tx._named_set(name) == python


@pytest.mark.parametrize("name, text", [
    ("iso-2022-kr", "\ud38c\ud504 5"), ("hz-gb-2312", "\u6c34\u6cf5 5"), ("iso-2022-jp-2", "\u30dd\u30f3\u30d7"), ("cp850", "20 \u00b0C \u00fc"),
    ("ibm437", "20 \u00b0C \u00fc"), ("cp852", "Zesp\u00f3\u0142"), ("x-mac-ce", "20 C"), ("johab", "\ud38c\ud504")])
def test_old_sets_that_only_mails_use(tmp_path, name, text):
    codec = {"hz-gb-2312": "hz", "x-mac-ce": "mac_latin2"}.get(name, name)
    head = f"Subject: t\nContent-Type: text/plain; charset={name}\nContent-Transfer-Encoding: 8bit\n\n".encode()
    assert text in _mail(tmp_path, head + text.encode(codec) + b"\n")
