import numpy as np
from PIL import Image
from app.preprocess import pick_bucket, prepare_image, enhance_v2


def test_prepare_image_downscales_and_returns_rgb():
    img = Image.new("RGB", (1700, 2200), "white")  # 8.5x11in at 200 DPI
    out = prepare_image(img, target_dpi=100, src_dpi=200)
    assert out.mode == "RGB"
    assert out.size == (850, 1100)


def test_enhance_v2_preserves_shape_and_dtype():
    g = (np.random.default_rng(0).random((200, 300)) * 255).astype(np.uint8)
    out = enhance_v2(g)
    assert out.shape == (200, 300) and out.dtype == np.uint8


def test_square_crops_route_to_b0_and_pages_never_do():
    """B0 is for square-like inputs (a table crop). A full page there loses about a
    quarter of its resolution to the empty margin."""
    for size in [(1000, 1000), (1100, 1050), (900, 1000)]:      # aspect 0.9 to 1.15
        assert pick_bucket(size, 6.0)[0] == "B0", size
    for size in [(1700, 2200), (1216, 1700), (2550, 3300)]:     # portrait pages
        assert pick_bucket(size, 14.0)[0] != "B0", size


def test_unmeasurable_page_defaults_to_the_middle_bucket():
    """A blank page or a page of pictures gives no letter height."""
    assert pick_bucket((1700, 2200), None)[0] == "B2"
