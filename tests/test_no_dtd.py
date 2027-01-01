"""The XML inside Office files has no list of declarations (DTD). A part that has one is not read; the loss is named."""
import zipfile

import pytest

from app import ooxml, word_text
from tests.test_empty_answers import BODY, Client, _convert, _reply
from tests.test_word_changes import CHANGED, COMMENTED, COMMENTS, W, docx, office  # noqa: F401

DTD = "<!DOCTYPE document []>"


def _zip(path, name, data):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(name, data)
    return zipfile.ZipFile(path)


@pytest.mark.parametrize("head", ["", '<?xml version="1.0"?>', '<?xml version="1.0"?><!-- a note <b> -->\n'])
@pytest.mark.parametrize("coding", ["utf-8", "utf-16"])
def test_a_part_with_an_empty_list_of_declarations_is_not_read(tmp_path, head, coding):
    with pytest.raises(Exception, match="DTD"), _zip(tmp_path / "a.zip", "a.xml", f"{head}{DTD}<document/>".encode(coding)) as z:
        ooxml.read_part(z, "a.xml")
    with _zip(tmp_path / "b.zip", "a.xml", f"{head}<document>&lt;!DOCTYPE&gt; <!-- {DTD} --></document>".encode(coding)) as z:
        assert ooxml.read_part(z, "a.xml").text.startswith("<!DOCTYPE>")


def test_tracked_changes_with_a_dtd_are_not_accepted():
    xml = f'<w:document xmlns:w="{W}"><w:body>{CHANGED}</w:body></w:document>'
    assert b"45" not in word_text._accepted(xml.encode())
    with pytest.raises(Exception, match="DTD"):
        word_text._accepted((DTD + xml).encode())


def test_the_pages_stay_and_the_loss_is_named(tmp_path, office):  # noqa: F811
    path = docx(tmp_path / "a.docx", CHANGED + COMMENTED, COMMENTS)
    with zipfile.ZipFile(path) as z:
        parts = {n: z.read(n).decode() for n in z.namelist()}
    with zipfile.ZipFile(path, "w") as z:
        for name, text in parts.items():
            z.writestr(name, text.replace("?>", "?>" + DTD, 1))
    answer = _convert(path, tmp_path, Client(_reply(BODY)))
    assert BODY[0] in answer["markdown"]
    assert answer["processing_log"]["content_cut"] == [{"sheet": None, "what": "changes_and_comments", "kept": 0, "total": 1}]
