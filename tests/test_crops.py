"""Patch geometry and RGB input scales for single- and multi-tile images."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from harmonic.histology import _crop_square_rgb, load_global_he_image, stitch_global_he_grid, validate_rgb
from harmonic.models import build_cell_he_patches


class CropTest(unittest.TestCase):
    def test_reflection_matches_numpy_without_padding_the_slide(self):
        for height, width in [(5, 8), (1, 4), (3, 1)]:
            image = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)
            for size in (3, 4, 21):
                padded = np.pad(image, ((size, size), (size, size), (0, 0)), mode="reflect")
                for x, y in [(0, 0), (width - 1, height - 1), (width / 2, height / 2)]:
                    left = round(x) + size - size // 2
                    top = round(y) + size - size // 2
                    reference = padded[top : top + size, left : left + size]
                    with patch("numpy.pad", side_effect=AssertionError("Full slide padded")):
                        crop = _crop_square_rgb(image, x, y, size)
                    np.testing.assert_array_equal(crop, reference)

    def test_masked_cell_uses_zero_background_beyond_tile(self):
        image = np.ones((5, 7, 3), dtype=np.float32)
        mask = np.full((5, 7), 4, dtype=np.int32)
        crops = build_cell_he_patches(image, mask, [[0, 0]], [4], 4, "masked_cell")
        expected = np.zeros((1, 4, 4, 3), dtype=np.uint8)
        expected[:, 2:, 2:] = 255
        np.testing.assert_array_equal(crops, expected)

    def test_rgb_scale(self):
        for dtype in (np.uint8, np.float32):
            image = np.ones((6, 8, 3), dtype=dtype)
            self.assertIs(validate_rgb(image, "test"), image)
        for image in (
            np.ones((2, 2)),
            np.ones((2, 2, 3), dtype=np.uint16),
            *(np.full((2, 2, 3), v) for v in (np.nan, np.inf, -1.0, 255.0)),
        ):
            with self.assertRaisesRegex(ValueError, "bad.npy"):
                validate_rgb(image, "bad.npy")

    def test_mosaic_refuses_incompatible_tiles(self):
        with TemporaryDirectory() as tmp:
            center, neighbor = Path(tmp) / "0_0", Path(tmp) / "1_0"
            center.mkdir()
            neighbor.mkdir()
            np.save(center / "HE.npy", np.ones((6, 8, 3), dtype=np.uint8))
            np.save(neighbor / "HE.npy", np.ones((6, 8, 3), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "RGB scale"):
                stitch_global_he_grid(center, radius_tiles=1)
            mosaic = Path(tmp) / "HE_global.npz"
            np.savez(mosaic, he=np.full((6, 8, 3), 255.0))
            with self.assertRaisesRegex(ValueError, "HE_global"):
                load_global_he_image(mosaic)
