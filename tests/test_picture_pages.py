"""Pictures as a viewer shows them: turned photos, transparent pictures, pictures with several frames."""
import pytest
from PIL import Image, ImageDraw

from app import rasterizer as ra
from app import structured_pipeline as sp


def _page(tmp_path, path, n=1):
    pages, total, dims = ra._image_worker(str(path), str(tmp_path), 100, 200)
    return Image.open(pages[n][1]), total, dims[n], pages


@pytest.mark.parametrize("name,options", [("a.jpg", {"quality": 95}), ("a.png", {}), ("a.tif", {}), ("a.webp", {"lossless": True})])
@pytest.mark.parametrize("orientation,corner", [(1, (0, 0)), (3, (1, 1)), (6, (1, 0)), (8, (0, 1))])
def test_a_photo_stands_as_the_viewer_shows_it(tmp_path, name, options, orientation, corner):
    image = Image.new("RGB", (400, 200), "white")
    ImageDraw.Draw(image).rectangle((0, 0, 60, 60), fill="black")       # top left in the file
    exif = Image.Exif()
    exif[0x0112] = orientation
    image.save(tmp_path / name, exif=exif, **options)
    page, _, dims, _ = _page(tmp_path, tmp_path / name)
    turned = orientation in (6, 8)
    assert page.size == ((200, 400) if turned else (400, 200))
    assert (dims[1] > dims[0]) == turned
    at = [30 if c == 0 else side - 30 for c, side in zip(corner, page.size)]
    assert max(page.getpixel(tuple(at))) < 60
    assert min(page.getpixel((page.width - at[0], page.height - at[1]))) > 200


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P"])
def test_dark_text_on_a_transparent_background_stays_readable(tmp_path, mode):
    image = Image.new("RGBA", (300, 200), (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle((100, 80, 200, 120), fill=(0, 0, 0, 255))
    if mode == "P":
        image = image.quantize(16)
    image.convert(mode).save(tmp_path / "a.png")
    page, *_ = _page(tmp_path, tmp_path / "a.png")
    assert page.getpixel((10, 10)) == (255, 255, 255) and max(page.getpixel((150, 100))) < 10


def test_white_text_on_a_transparent_background_stays_readable(tmp_path):
    image = Image.new("RGBA", (300, 200), (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle((100, 80, 200, 120), fill=(255, 255, 255, 255))
    image.save(tmp_path / "a.png")
    page, *_ = _page(tmp_path, tmp_path / "a.png")
    assert max(page.getpixel((10, 10))) < 10 and page.getpixel((150, 100)) == (255, 255, 255)


@pytest.mark.parametrize("name", ["a.webp", "a.gif", "a.png", "a.jpg"])
def test_only_a_tiff_has_pages(tmp_path, name):
    """The other formats have several pictures for an animation or a preview."""
    frames = [Image.new("RGB", (100, 80), (i * 60, 0, 0)) for i in range(3)]
    more = {"format": "MPO"} if name == "a.jpg" else {}
    frames[0].save(tmp_path / name, save_all=True, append_images=frames[1:], **more)
    with Image.open(tmp_path / name) as image:
        assert image.n_frames == 3
    assert _page(tmp_path, tmp_path / name)[1] == 1


def test_the_answer_names_the_pages_that_a_long_tiff_loses(tmp_path, monkeypatch):
    monkeypatch.setattr(ra, "IMAGE_MAX_FRAMES", 2)
    frames = [Image.new("RGB", (100, 80), (i * 20, 0, 0)) for i in range(5)]
    frames[0].save(tmp_path / "a.tiff", save_all=True, append_images=frames[1:])
    _, total, _, pages = _page(tmp_path, tmp_path / "a.tiff")
    assert (total, sorted(pages)) == (5, [1, 2])
    assert sp.cut_pages(pages, total) == [{"sheet": None, "what": "pages", "kept": 2, "total": 5}]
    assert sp.cut_pages(pages, 2) == []


@pytest.mark.parametrize("size", [(1, 9000), (9000, 1), (3, 30000)])
def test_a_picture_that_is_only_a_line_is_read(tmp_path, size):
    Image.new("RGB", size, "black").save(tmp_path / "line.png")
    pages, total, _ = ra.prepare_pages(str(tmp_path / "line.png"), str(tmp_path / "out"))
    assert total == len(pages) == 1
    for path in pages[1]:
        assert min(Image.open(path).size) >= 1


@pytest.mark.parametrize("size", [(1, 9000), (9000, 1), (1, 1)])
def test_a_line_goes_through_the_steps_before_the_model(size):
    from app import contract, preprocess
    from app.structured_page import page_ink
    line = Image.new("RGB", size, "black")
    preprocess.prepare_image_bucketed(line)
    page_ink(line)
    assert contract._select_best_resolution(size[1], size[0], contract.V05_PINPOINTS)
