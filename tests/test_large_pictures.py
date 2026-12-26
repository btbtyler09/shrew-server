"""Large scans and photos as loose pictures."""
import hashlib

import pytest
from PIL import Image

from app import rasterizer as ra


def _picture(tmp_path, size, mode="1", name="scan.tif", **save):
    path = tmp_path / name
    Image.new(mode, size, 1 if mode == "1" else None).save(path, **(save or {"compression": "group4"}))
    return str(path)


def test_a_scan_of_36_by_48_inches_is_read(tmp_path):
    """400 dots per inch: 276 million points, more than Pillow lets in by itself."""
    path = _picture(tmp_path, (14400, 19200), dpi=(400, 400), compression="group4")
    pages, total, sizes = ra.prepare_image_pages(path, str(tmp_path / "out"))
    assert total == 1
    with Image.open(pages[1][1]) as page:
        assert page.mode == "RGB" and page.size == (7200, 9600)


def test_the_limit_of_pillow_stays_for_the_rest_of_the_server(tmp_path):
    before = Image.MAX_IMAGE_PIXELS
    ra._image_worker(_picture(tmp_path, (300, 200)), str(tmp_path), 100, 200)
    with pytest.raises(ValueError):
        ra._image_worker(_picture(tmp_path, (50000, 50000)), str(tmp_path), 100, 200)
    assert before and Image.MAX_IMAGE_PIXELS == before


def test_a_picture_above_the_limit_gets_a_sentence_with_its_size(tmp_path):
    path = _picture(tmp_path, (50000, 50000))
    with pytest.raises(ValueError) as error:
        ra.prepare_image_pages(path, str(tmp_path / "out"))
    text = str(error.value)
    assert "50000 x 50000" in text and "was not converted" in text and "lower resolution" in text
    assert "file opens" not in text and "Traceback" not in text


def test_the_limit_counts_the_memory_of_the_colours():
    side = 16000                                        # 256 million points
    assert ra.picture_memory_mb("1", side, side) < ra.picture_memory_mb("RGB", side, side) <= ra.IMAGE_MAX_MB
    assert ra.picture_memory_mb("RGBA", side, side) > ra.IMAGE_MAX_MB


def test_a_format_that_needs_several_copies_keeps_the_limit_of_pillow():
    ra.check_picture_size("RGB", 13000, 13000, "WEBP")
    with pytest.raises(ValueError):
        ra.check_picture_size("RGB", 16383, 16383, "WEBP")


def test_a_picture_that_was_read_before_is_never_refused():
    ra.check_picture_size("CMYK", 13000, 13000)         # 169 million points, under the limit of Pillow
    with pytest.raises(ValueError):
        ra.check_picture_size("CMYK", 16000, 16000)


@pytest.mark.parametrize("mode", ["1", "L", "P", "RGB", "RGBA", "CMYK"])
@pytest.mark.parametrize("size", [(300, 200), (12000, 90)])
def test_the_page_picture_is_the_same_as_before(tmp_path, mode, size):
    """Less memory, but the same points: compared with the old steps."""
    source = Image.effect_noise(size, 90)
    source = source.convert("RGB").convert(mode) if mode != "L" else source
    path = str(tmp_path / "p.tif")
    source.save(path)
    pages, _, _ = ra._image_worker(path, str(tmp_path), 100, 200)
    with Image.open(path) as image:
        old = image.convert("RGB")
    if max(size) > ra.MAX_IMAGE_DIM:
        scale = ra.MAX_IMAGE_DIM / max(size)
        old = old.resize((int(size[0] * scale), int(size[1] * scale)), Image.LANCZOS)
    small = old.resize((int(old.width * 0.5), int(old.height * 0.5)), Image.LANCZOS)
    for new, want in zip(pages[1], (small, old)):
        with Image.open(new) as image:
            assert (image.mode, image.size) == ("RGB", want.size)
            assert hashlib.sha256(image.tobytes()).digest() == hashlib.sha256(want.tobytes()).digest()
