"""A workbook whose list of cell formats would fill the memory."""
import zipfile

import pytest

from app import spreadsheet_extract as se


def _workbook(tmp_path, styles_mb, name="xl/styles.xml"):
    path = tmp_path / "book.xlsx"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("xl/workbook.xml", "<workbook/>")
        z.writestr(name, b" " * int(styles_mb * 1024 * 1024))
    return str(path)


def test_a_styles_part_that_would_fill_the_memory_is_refused(tmp_path):
    with pytest.raises(ValueError) as error:
        se.check_workbook_zip_size(_workbook(tmp_path, 41))
    text = str(error.value)
    assert "cell formats" in text and "was not converted" in text and "40 MB" in text


def test_the_largest_real_styles_part_is_read(tmp_path):
    se.check_workbook_zip_size(_workbook(tmp_path, 35))   # 65,490 formats and as many named styles
    se.check_workbook_zip_size(_workbook(tmp_path, 60, "xl/worksheets/sheet1.xml"))
