"""Each text that a mail holds stands in the answer, or a line says that it does not. All mails here are made up."""

import struct
from email.message import EmailMessage
from unittest.mock import patch

import pytest

from app import msg_extract
from app.text_extract import extract_eml, extract_msg
from tests._fake_ole import FakeOle, make_properties_stream, make_substg_name

# The two examples of the specification of compressed RTF (MS-OXRTFCP 3.1 and 3.2).
EXAMPLE_1 = bytes.fromhex("2d0000002b0000004c5a4675f1c5c7a703000a007263706731323542320af32068656c090020627705b06c647d0a800fa0")
EXAMPLE_2 = bytes.fromhex("1a0000001c0000004c5a4675e2d44b51410004205758595a0d6e7d010eb0")


def stored(rtf: bytes) -> bytes:
    """RTF as a mail holds it without compression."""
    return struct.pack("<II4sI", len(rtf) + 12, len(rtf), b"MELA", 0) + rtf


def message(scope=(), header=32, codepage=None, text=None, binary=None):
    kind = 0x001E if codepage else 0x001F
    streams = {(*scope, "__properties_version1.0"): make_properties_stream(header, {0x3FDE: codepage} if codepage else {})}
    for prop, value in (text or {}).items():
        streams[(*scope, make_substg_name(prop, kind))] = value.encode(f"cp{codepage}" if codepage else "utf-16-le")
    for prop, value in (binary or {}).items():
        streams[(*scope, make_substg_name(prop, 0x0102))] = value
    return streams


def recipient(number, kind, name, address):
    scope = (f"__recip_version1.0_#{number:08X}",)
    return {(*scope, "__properties_version1.0"): make_properties_stream(8, {0x0C15: kind}),
            (*scope, make_substg_name(0x3001, 0x001F)): name.encode("utf-16-le"),
            (*scope, make_substg_name(0x39FE, 0x001F)): address.encode("utf-16-le")}


def convert_msg(tmp_path, streams):
    path = tmp_path / "a.msg"
    path.write_bytes(b"x")
    with patch.object(msg_extract.olefile, "OleFileIO", lambda _path: FakeOle(streams)):
        return extract_msg(str(path))


def convert_eml(tmp_path, mail):
    path = tmp_path / "a.eml"
    path.write_bytes(mail.as_bytes() if isinstance(mail, EmailMessage) else mail)
    return extract_eml(str(path))


# --- Outlook: the body is only there as RTF ---------------------------------------------------------------------

@pytest.mark.parametrize("raw, right", [
    (EXAMPLE_1, b"{\\rtf1\\ansi\\ansicpg1252\\pard hello world}\r\n"),
    (EXAMPLE_2, b"{\\rtf1 WXYZWXYZWXYZWXYZWXYZ}"),
    (stored(b"{\\rtf1 a}"), b"{\\rtf1 a}"),
])
def test_compressed_rtf_is_unpacked(raw, right):
    from app.rtf_body import unpack
    assert unpack(raw) == right


@pytest.mark.parametrize("rtf, right", [
    (rb"{\rtf1\ansi one\par two\line three\tab four}", "one\ntwo\nthree\tfour"),
    (rb"{\rtf1\ansi a \{b\} c\\d\~e}", "a {b} c\\d\u00a0e"),
    (rb"{\rtf1\ansi\ansicpg1252 5 \u8804? 6 \'b0C, 8.50 \u8364\'80.}", "5 \u2264 6 \u00b0C, 8.50 \u20ac."),
    (rb"{\rtf1\ansi\uc2 a\u937\'83\'b6b\uc0\u937 c}", "a\u03a9b\u03a9c"),
    (rb"{\rtf1\ansi \u-10179?\u-8704?}", "\U0001f600"),
    (rb"{\rtf1\ansi{\fonttbl{\f0 Arial;}{\f1\fcharset204 Arial;}}{\colortbl;\red1;}\f1\'cd\'e0\'f1\'ee\'f1\f0  B8}", "\u041d\u0430\u0441\u043e\u0441 B8"),
    (rb"{\rtf1\ansi{\fonttbl{\f0\fcharset128 Gothic;}}\f0\'83\'7c\'83\'93\'83v}", "\u30dd\u30f3\u30d7"),
    (rb"{\rtf1\ansi{\info{\title no}}{\*\generator no;}{\pict\bin4 {}{}}yes{\stylesheet{\s0 no;}}}", "yes"),
    (rb"{\rtf1\ansi set to {\deleted 45}{\revised 54} bar}", "set to 54 bar"),
    (rb"{\rtf1\ansi\trowd Valve\cell Rate\cell\row P-1\cell 0.110\cell\row}", "Valve | Rate\nP-1 | 0.110"),
])
def test_rtf_gives_its_text(rtf, right):
    from app.rtf_body import read
    assert read(rtf) == (right, False)


def test_a_mail_with_rtf_only_keeps_its_body(tmp_path):
    rtf = rb"{\rtf1\ansi\ansicpg1252 Pump QB-0880 ran for 15.5 hours.\par The seal costs 8.50 \u8364?.\par}"
    out = convert_msg(tmp_path, message(text={0x0037: "Protocol"}, binary={0x1009: stored(rtf)}))
    assert "Pump QB-0880 ran for 15.5 hours." in out and "The seal costs 8.50 \u20ac." in out


def test_a_mail_with_html_inside_rtf_keeps_its_body(tmp_path):
    rtf = (rb"{\rtf1\ansi\ansicpg1252\fromhtml1 \deff0{\fonttbl{\f0\fswiss Arial;}}{\*\htmltag18 <html>}{\*\htmltag64 <p>}"
           rb"\htmlrtf {\htmlrtf0 Ring O8-0B5 at 5 {\*\htmltag84 &lt;} 6 bar.{\*\htmltag72 </p>}\htmlrtf \par}\htmlrtf0 "
           rb"{\*\mhtmltag64 <p>no}{\*\htmltag64 <table><tr><td>}P-1{\*\htmltag64 </td><td>}0.110{\*\htmltag64 </td></tr></table>}}")
    out = convert_msg(tmp_path, message(text={0x0037: "Protocol"}, binary={0x1009: stored(rtf)}))
    assert "Ring O8-0B5 at 5 < 6 bar." in out and "| P-1 | 0.110 |" in out and "no" not in out.split("Ring")[1]


def test_the_plain_body_stays_the_first_choice_over_rtf(tmp_path):
    out = convert_msg(tmp_path, message(text={0x1000: "the plain body"}, binary={0x1009: stored(rb"{\rtf1 the RTF body}")}))
    assert out == f"the plain body\n\n{OTHER}\n\nthe RTF body"


# --- a mail with bodies that do not say the same ----------------------------------------------------------------

OTHER = "**Only in another version of this mail's text:**"
_HTML = b"<html><body><p>Close valve V-17 today.</p><p>The new seal is in store 4.</p></body></html>"


def test_an_outlook_mail_with_three_different_bodies_keeps_all(tmp_path):
    out = convert_msg(tmp_path, message(text={0x1000: "Close valve V-17 today.\nCall the site lead first."}, binary={
        0x1013: _HTML, 0x1009: stored(rb"{\rtf1 Close valve V-17 today.\par The pump P-880 stays on.\par}")}))
    body, other = out.split(OTHER)
    assert "valve V-17" in body and "store 4" in body and "valve" not in other
    assert "Call the site lead first." in other and "The pump P-880 stays on." in other


def test_a_mail_whose_two_parts_differ_keeps_both(tmp_path):
    out = convert_eml(tmp_path, mail("Close valve V-17 today.\nThe order number is 5088.\n", _HTML.decode()))
    body, other = out.split(OTHER)
    assert "store 4" in body and "The order number is 5088." in other and "valve" not in other


@pytest.mark.parametrize("plain", [
    "Close valve V-17 today.\n\nThe new seal is in\nstore 4.\n",                       # other line breaks
    "Close valve V-17 today. <https://example.org/a?id=991>\n\nThe new seal is in store 4.\n",   # the address of a link
    "* Close valve V-17 today.\n[cid:image001.png@01D9]\nThe new seal is in store 4.\n",
])
def test_the_same_text_in_another_form_is_not_repeated(tmp_path, plain):
    assert OTHER not in convert_eml(tmp_path, mail(plain, _HTML.decode()))
    assert OTHER not in convert_msg(tmp_path, message(text={0x1000: plain}, binary={0x1013: _HTML}))


@pytest.mark.parametrize("html", [b"", b"<html><body> </body></html>"])
def test_an_empty_html_body_does_not_hide_the_other_body(tmp_path, html):
    assert "the plain body" in convert_msg(tmp_path, message(text={0x1000: "the plain body"}, binary={0x1013: html}))


@pytest.mark.parametrize("raw", [b"\x01\x02", struct.pack("<II4sI", 30, 90, b"????", 0) + b"abc", EXAMPLE_1[:20]])
def test_a_body_that_cannot_be_read_is_named(tmp_path, raw):
    out = convert_msg(tmp_path, message(text={0x0037: "Protocol"}, binary={0x1009: raw}))
    assert "**Subject:** Protocol" in out and "**Body not converted:**" in out


def test_an_empty_mail_has_no_warning(tmp_path):
    out = convert_msg(tmp_path, message(text={0x0037: "Empty"}, binary={0x1009: stored(rb"{\rtf1\ansi\par }")}))
    assert out == "**Subject:** Empty"


# --- Outlook: attachments, names, addresses ---------------------------------------------------------------------

def test_an_attachment_name_uses_the_code_page_of_the_mail(tmp_path):
    scope = ("__attach_version1.0_#00000000",)
    att = message(scope, 8, text=None)
    att[(*scope, make_substg_name(0x3707, 0x001E))] = "Отчёт 08.txt".encode("cp1251")
    out = convert_msg(tmp_path, {**message(codepage=1251, text={0x0037: "Насос"}), **att})
    assert "Насос" in out and "Отчёт 08.txt" in out


def attached(inner, name="Inner message"):
    scope = ("__attach_version1.0_#00000000",)
    out = message(scope, 8, text={0x3001: name})
    out.update({(*scope, "__substg1.0_3701000D", *path): raw for path, raw in inner.items()})
    return out


def test_an_attached_outlook_mail_is_converted(tmp_path):
    scope = ("__attach_version1.0_#00000000",)
    inner = {**message(header=24, text={0x0037: "Inner message 0851", 0x0C1A: "Carla Test", 0x1000: "Use the ring 08-OB."}),
             **message(scope, 8, text={0x3707: "inner-I1.csv"})}
    out = convert_msg(tmp_path, {**message(text={0x0037: "FW", 0x1000: "See the attached mail."}), **attached(inner)})
    assert out.index("See the attached mail.") < out.index("## Attached mail") < out.index("Inner message 0851")
    for text in ("Carla Test", "Use the ring 08-OB.", "inner-I1.csv"):
        assert text in out


def test_an_attachment_without_a_file_name_is_named(tmp_path):
    out = convert_msg(tmp_path, {**message(text={0x1000: "a"}), **message(("__attach_version1.0_#00000000",), 8, text={0x3001: "Drawing 7"}),
                                 **message(("__attach_version1.0_#00000001",), 8)})
    assert "**Attachments (content not converted):** Drawing 7, attachment without a name" in out


def test_mail_addresses_stand_beside_the_names(tmp_path):
    out = convert_msg(tmp_path, {
        **message(text={0x0C1A: "Anna Example", 0x0C1F: "/O=EXAMPLE/CN=ANNA", 0x5D01: "anna@example.com", 0x0E04: "Ben Sample", 0x0E03: "Carla Test"}),
        **recipient(0, 1, "Ben Sample", "ben@example.org"), **recipient(1, 2, "Carla Test", "carla@example.net"),
        **recipient(2, 3, "Hidden Copy", "hidden@example.net")})
    assert "**From:** Anna Example <anna@example.com>" in out
    assert "**To:** Ben Sample <ben@example.org>" in out and "**Cc:** Carla Test <carla@example.net>" in out


def test_a_name_without_a_recipient_entry_is_kept(tmp_path):
    out = convert_msg(tmp_path, {**message(text={0x0E04: "Ben Sample; Dora Third"}), **recipient(0, 1, "Ben Sample", "ben@example.org")})
    assert "Ben Sample" in out and "Dora Third" in out


# --- Internet mail (.eml) ---------------------------------------------------------------------------------------

def mail(text=None, html=None, subject="Test"):
    m = EmailMessage()
    m["Subject"] = subject
    if text is not None:
        m.set_content(text)
    if html is not None:
        m.add_alternative(html, subtype="html") if text is not None else m.set_content(html, subtype="html")
    return m


@pytest.mark.parametrize("plain", [
    "Your mail program does not show HTML.\n",
    "The values of today:\nP-1\n",            # the plain part has lost the numbers of the table
    "\n",
])
def test_the_html_part_is_taken_when_the_plain_part_holds_less(tmp_path, plain):
    out = convert_eml(tmp_path, mail(plain, "<html><body><p>The values of today:</p><table><tr><td>P-1</td><td>0.110</td></tr></table></body></html>"))
    assert "The values of today:" in out and "| P-1 | 0.110 |" in out


def test_the_plain_part_is_taken_when_it_holds_the_same(tmp_path):
    out = convert_eml(tmp_path, mail("Set pump P-1 to 0.110 bar.\n", "<html><head><style>.x9{color:#555}</style></head><body><p>Set <b>pump</b> P-1 to 0.110&nbsp;bar.</p></body></html>"))
    assert out.endswith("Set pump P-1 to 0.110 bar.") and "**pump**" not in out


def test_an_attached_mail_is_converted(tmp_path):
    inner = mail("Use the ring O8-0B.\n", subject="Inner mail 0815")
    inner.add_attachment(b"1", maintype="text", subtype="csv", filename="inner-1l.csv")
    outer = mail("See the attached mail.\n")
    outer.add_attachment(inner)
    out = convert_eml(tmp_path, outer)
    assert out.index("See the attached mail.") < out.index("## Attached mail") < out.index("Inner mail 0815")
    assert "Use the ring O8-0B." in out and "inner-1l.csv" in out


def test_mails_in_mails_have_an_end(tmp_path):
    m = mail("level 0\n", subject="Mail 0")
    for level in range(1, 12):
        outer = mail(f"level {level}\n", subject=f"Mail {level}")
        outer.add_attachment(m)
        m = outer
    out = convert_eml(tmp_path, m)
    assert "level 11" in out and "level 7" in out and "**Attached mail (content not converted):** Mail" in out


PARTS = (b"Subject: Parts\nMIME-Version: 1.0\nContent-Type: multipart/mixed; boundary=B\n\n"
         b"--B\nContent-Type: text/plain\n\nfirst part 1\n--B\nContent-Type: application/pdf; name=a.pdf\n\nx\n"
         b"--B\nContent-Type: text/plain\n\nsecond part 2\n--B\nContent-Type: text/html\n\n<p>third part 3</p>\n"
         b"--B\nContent-Type: application/pgp-encrypted\n\nx\n--B--\n")


def test_each_text_part_of_a_mail_is_kept(tmp_path):
    out = convert_eml(tmp_path, PARTS)
    assert out.index("first part 1") < out.index("second part 2") < out.index("third part 3")
    assert "**Attachments (content not converted):** a.pdf, attachment without a name (application/pgp-encrypted)" in out


def test_an_attachment_inside_the_part_that_is_not_taken_is_named(tmp_path):
    raw = (b"Subject: Apple\nMIME-Version: 1.0\nContent-Type: multipart/alternative; boundary=A\n\n--A\nContent-Type: text/plain\n\nsee the file\n"
           b"--A\nContent-Type: multipart/mixed; boundary=M\n\n--M\nContent-Type: text/html\n\n<p>see the file</p>\n"
           b"--M\nContent-Type: application/pdf; name=drawing.pdf\n\nx\n--M--\n--A--\n")
    out = convert_eml(tmp_path, raw)
    assert out.count("see the file") == 1 and "drawing.pdf" in out


def test_an_unknown_character_set_does_not_stop_the_mail(tmp_path):
    raw = b"Subject: Charset\nMIME-Version: 1.0\nContent-Type: text/plain; charset=x-nothing\nContent-Transfer-Encoding: 8bit\n\npump P-1\n"
    assert "pump P-1" in convert_eml(tmp_path, raw)


def test_html_that_is_stored_as_a_string_is_only_used_without_a_plain_body(tmp_path):
    assert "Ring 08" in convert_msg(tmp_path, message(text={0x1013: "<p>Ring 08</p>"}))
    out = convert_msg(tmp_path, message(text={0x1000: "Search word 5", 0x1013: "<p>Ring 08</p>"}))
    assert out == f"Search word 5\n\n{OTHER}\n\nRing 08"


def test_a_name_that_is_not_in_the_declared_utf_8_is_read_as_windows_text(tmp_path):
    streams = message(codepage=1252)
    streams[("__properties_version1.0",)] = make_properties_stream(32, {0x3FDE: 65001})
    streams[(make_substg_name(0x0037, 0x001E),)] = "Prüfung öäü".encode("cp1252")
    assert "**Subject:** Prüfung öäü" in convert_msg(tmp_path, streams)
