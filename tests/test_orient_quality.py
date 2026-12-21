import numpy as np
from PIL import Image, ImageDraw

from darpan.orient import rotate_cw, upright
from darpan.quality import PATCH, heuristic_quality, patches


def marked_page() -> Image.Image:
    """A 40 x 20 page with one red pixel at its top-left corner."""
    img = Image.new("RGB", (40, 20), "white")
    img.putpixel((0, 0), (255, 0, 0))
    return img


def test_rotate_cw_moves_the_top_left_corner_clockwise() -> None:
    page = marked_page()
    assert rotate_cw(page, 1).size == (20, 40)
    assert rotate_cw(page, 1).getpixel((19, 0)) == (255, 0, 0)  # top-left -> top-right
    assert rotate_cw(page, 2).getpixel((39, 19)) == (255, 0, 0)  # -> bottom-right
    assert rotate_cw(page, 3).getpixel((0, 39)) == (255, 0, 0)  # -> bottom-left


def test_upright_undoes_every_rotation() -> None:
    page = marked_page()
    for k in range(4):
        restored = upright(rotate_cw(page, k), k)
        assert restored.size == page.size
        assert np.array_equal(np.asarray(restored), np.asarray(page))
    assert rotate_cw(page, 4) is page  # a full turn is the identity


def _text_page(blur: bool) -> Image.Image:
    img = Image.new("RGB", (600, 800), "white")
    draw = ImageDraw.Draw(img)
    for row in range(40):
        draw.text((20, 10 + row * 19), "The quick brown fox jumps over 12345", fill="black")
    if blur:
        from PIL import ImageFilter

        img = img.filter(ImageFilter.GaussianBlur(4))
    return img


def test_heuristic_quality_ranks_sharp_above_blurred() -> None:
    sharp, blurred = heuristic_quality(_text_page(False)), heuristic_quality(_text_page(True))
    assert sharp.score is not None
    assert blurred.score is not None
    assert sharp.score > blurred.score
    assert sharp.blur is not None
    assert blurred.blur is not None
    assert sharp.blur > blurred.blur


def test_blank_page_has_zero_contrast() -> None:
    q = heuristic_quality(Image.new("RGB", (300, 300), "white"))
    assert q.contrast == 0.0


def test_patches_are_native_size_crops() -> None:
    crops = patches(_text_page(False))
    assert len(crops) == 5
    assert {c.size for c in crops} == {(PATCH, PATCH)}
    tiny = patches(Image.new("RGB", (50, 30), "white"))  # smaller than a patch: still valid
    assert {c.size for c in tiny} == {(PATCH, PATCH)}
