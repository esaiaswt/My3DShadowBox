"""Unit tests for the slicing engine module."""

import numpy as np
import pytest

from modules.slicing_engine import slice_layers


class TestSliceLayers:
    """Tests for slice_layers function."""

    def test_returns_exactly_n_masks(self):
        """slice_layers returns exactly num_layers masks."""
        lum = np.zeros((100, 100), dtype=np.uint8)
        for n in range(3, 9):
            masks = slice_layers(lum, n, False)
            assert len(masks) == n

    def test_mask_dimensions_match_input(self):
        """Each mask has the same dimensions as the input luminance map."""
        lum = np.zeros((80, 120), dtype=np.uint8)
        masks = slice_layers(lum, 5, False)
        for i, mask in enumerate(masks):
            assert mask.shape == (80, 120)

    def test_masks_are_binary_uint8(self):
        """Masks contain only 0 and 255 values as uint8."""
        lum = np.random.randint(0, 256, (50, 50), dtype=np.uint8)
        masks = slice_layers(lum, 5, False)
        for mask in masks:
            assert mask.dtype == np.uint8
            assert set(np.unique(mask)).issubset({0, 255})

    def test_last_mask_is_solid_backplate(self):
        """The last mask is always a solid white backplate."""
        lum = np.random.randint(0, 256, (60, 60), dtype=np.uint8)
        for n in range(3, 9):
            masks = slice_layers(lum, n, False)
            assert np.all(masks[-1] == 255)

    def test_exclusive_masks_no_overlap(self):
        """Non-backplate masks do not overlap."""
        lum = np.random.randint(0, 256, (50, 50), dtype=np.uint8)
        masks = slice_layers(lum, 5, False)
        for i in range(len(masks) - 1):
            for j in range(i + 1, len(masks) - 1):
                overlap = (masks[i] == 255) & (masks[j] == 255)
                assert not np.any(overlap)

    def test_all_pixels_covered(self):
        """Every pixel appears in exactly one non-backplate band."""
        lum = np.random.randint(0, 256, (50, 50), dtype=np.uint8)
        masks = slice_layers(lum, 5, False)
        combined = np.zeros((50, 50), dtype=np.int32)
        for mask in masks[:-1]:
            combined += (mask == 255).astype(np.int32)
        assert np.all(combined == 1)

    def test_all_pixels_covered_invert(self):
        """Every pixel covered in Light=Foreground mode."""
        lum = np.random.randint(0, 256, (50, 50), dtype=np.uint8)
        masks = slice_layers(lum, 5, True)
        combined = np.zeros((50, 50), dtype=np.int32)
        for mask in masks[:-1]:
            combined += (mask == 255).astype(np.int32)
        assert np.all(combined == 1)

    def test_dark_foreground_band_assignment(self):
        """Pixel value 100 with 5 layers goes in correct band."""
        # 5 layers -> 4 bands, band_width = 64
        lum = np.full((10, 10), 100, dtype=np.uint8)
        masks = slice_layers(lum, 5, invert=False)
        # band index = floor(100/64) = 1
        assert np.all(masks[0] == 0)
        assert np.all(masks[1] == 255)
        assert np.all(masks[2] == 0)
        assert np.all(masks[3] == 0)

    def test_light_foreground_band_assignment(self):
        """Brightest pixels appear in first layer for Light=Foreground."""
        # 5 layers -> 4 bands, band_width=64
        # Band 0 (brightest): 191 < L <= 255
        lum = np.full((10, 10), 200, dtype=np.uint8)
        masks = slice_layers(lum, 5, invert=True)
        assert np.all(masks[0] == 255)
        assert np.all(masks[1] == 0)

    def test_all_black_image(self):
        """All-black: pixels in first band."""
        lum = np.zeros((20, 20), dtype=np.uint8)
        masks = slice_layers(lum, 5, invert=False)
        assert np.all(masks[0] == 255)
        assert np.all(masks[1] == 0)

    def test_all_white_image(self):
        """All-white: pixels in last non-backplate band."""
        lum = np.full((20, 20), 255, dtype=np.uint8)
        masks = slice_layers(lum, 5, invert=False)
        # 4 bands, band_width=64. Last band (i=3): 192 <= L < 256
        # 255 is in band 3
        assert np.all(masks[0] == 0)
        assert np.all(masks[1] == 0)
        assert np.all(masks[2] == 0)
        assert np.all(masks[3] == 255)

    def test_gradient_separates_bands(self):
        """Gradient image has different regions in different bands."""
        lum = np.tile(np.arange(256, dtype=np.uint8), (10, 1))
        masks = slice_layers(lum, 5, invert=False)
        # 4 bands, band_width=64: [0,64), [64,128), [128,192), [192,256)
        assert masks[0][0, 32] == 255   # value 32 in band 0
        assert masks[1][0, 32] == 0
        assert masks[1][0, 100] == 255  # value 100 in band 1
        assert masks[0][0, 100] == 0
        assert masks[2][0, 150] == 255  # value 150 in band 2
        assert masks[3][0, 200] == 255  # value 200 in band 3

    def test_minimum_layers(self):
        """Minimum layer count (3) works."""
        lum = np.random.randint(0, 256, (30, 30), dtype=np.uint8)
        masks = slice_layers(lum, 3, False)
        assert len(masks) == 3
        assert np.all(masks[-1] == 255)

    def test_maximum_layers(self):
        """Maximum layer count (8) works."""
        lum = np.random.randint(0, 256, (30, 30), dtype=np.uint8)
        masks = slice_layers(lum, 8, False)
        assert len(masks) == 8
        assert np.all(masks[-1] == 255)
