"""Unit tests for the slicing engine module (k-means posterized input)."""

import numpy as np
import pytest

from modules.slicing_engine import slice_layers


class TestSliceLayers:
    """Tests for slice_layers function with posterized images."""

    def test_returns_exactly_n_masks(self):
        """slice_layers returns exactly num_layers masks."""
        # Create a posterized image with exactly N-1 unique values
        lum = np.zeros((100, 100), dtype=np.uint8)
        for n in range(3, 9):
            # Create image with exactly n-1 unique values
            bands = n - 1
            values = np.linspace(0, 255, bands, dtype=np.uint8)
            posterized = np.zeros((100, 100), dtype=np.uint8)
            for i, v in enumerate(values):
                posterized[i * (100 // bands):(i + 1) * (100 // bands), :] = v
            masks = slice_layers(posterized, n, False)
            assert len(masks) == n

    def test_mask_dimensions_match_input(self):
        """Each mask has the same dimensions as the input luminance map."""
        # 4 unique values for 5 layers
        lum = np.zeros((80, 120), dtype=np.uint8)
        lum[:20, :] = 50
        lum[20:40, :] = 100
        lum[40:60, :] = 150
        lum[60:80, :] = 200
        masks = slice_layers(lum, 5, False)
        for mask in masks:
            assert mask.shape == (80, 120)

    def test_masks_are_binary_uint8(self):
        """Masks contain only 0 and 255 values as uint8."""
        lum = np.zeros((50, 50), dtype=np.uint8)
        lum[:25, :] = 80
        lum[25:, :] = 200
        masks = slice_layers(lum, 3, False)
        for mask in masks:
            assert mask.dtype == np.uint8
            assert set(np.unique(mask)).issubset({0, 255})

    def test_last_mask_is_solid_backplate(self):
        """The last mask is always a solid white backplate."""
        lum = np.zeros((60, 60), dtype=np.uint8)
        lum[:20, :] = 50
        lum[20:40, :] = 150
        lum[40:, :] = 250
        for n in range(3, 9):
            masks = slice_layers(lum, n, False)
            assert np.all(masks[-1] == 255)

    def test_exclusive_masks_no_overlap(self):
        """Non-backplate masks do not overlap (each pixel in exactly one mask)."""
        # 4 unique values for 5 layers
        lum = np.zeros((50, 50), dtype=np.uint8)
        lum[:12, :] = 30
        lum[12:25, :] = 90
        lum[25:37, :] = 160
        lum[37:, :] = 220
        masks = slice_layers(lum, 5, False)
        for i in range(len(masks) - 1):
            for j in range(i + 1, len(masks) - 1):
                overlap = (masks[i] == 255) & (masks[j] == 255)
                assert not np.any(overlap)

    def test_all_pixels_covered(self):
        """Every pixel appears in exactly one non-backplate band."""
        # 4 unique values for 5 layers
        lum = np.zeros((50, 50), dtype=np.uint8)
        lum[:12, :] = 30
        lum[12:25, :] = 90
        lum[25:37, :] = 160
        lum[37:, :] = 220
        masks = slice_layers(lum, 5, False)
        combined = np.zeros((50, 50), dtype=np.int32)
        for mask in masks[:-1]:
            combined += (mask == 255).astype(np.int32)
        assert np.all(combined == 1)

    def test_all_pixels_covered_invert(self):
        """Every pixel covered in Light=Foreground mode."""
        # 4 unique values for 5 layers
        lum = np.zeros((50, 50), dtype=np.uint8)
        lum[:12, :] = 30
        lum[12:25, :] = 90
        lum[25:37, :] = 160
        lum[37:, :] = 220
        masks = slice_layers(lum, 5, True)
        combined = np.zeros((50, 50), dtype=np.int32)
        for mask in masks[:-1]:
            combined += (mask == 255).astype(np.int32)
        assert np.all(combined == 1)

    def test_dark_foreground_assigns_darkest_first(self):
        """Dark=Foreground mode: darkest pixels go in first layer."""
        lum = np.zeros((20, 20), dtype=np.uint8)
        lum[:10, :] = 30   # dark
        lum[10:, :] = 200  # bright
        masks = slice_layers(lum, 3, invert=False)
        # Layer 0 should have value 30 (darkest first)
        assert np.all(masks[0][:10, :] == 255)
        assert np.all(masks[0][10:, :] == 0)
        # Layer 1 should have value 200
        assert np.all(masks[1][:10, :] == 0)
        assert np.all(masks[1][10:, :] == 255)

    def test_light_foreground_assigns_brightest_first(self):
        """Light=Foreground mode: brightest pixels go in first layer."""
        lum = np.zeros((20, 20), dtype=np.uint8)
        lum[:10, :] = 30   # dark
        lum[10:, :] = 200  # bright
        masks = slice_layers(lum, 3, invert=True)
        # Layer 0 should have value 200 (brightest first)
        assert np.all(masks[0][:10, :] == 0)
        assert np.all(masks[0][10:, :] == 255)
        # Layer 1 should have value 30
        assert np.all(masks[1][:10, :] == 255)
        assert np.all(masks[1][10:, :] == 0)

    def test_uniform_image_single_value(self):
        """Uniform image: single unique value goes in first layer, rest empty."""
        lum = np.full((20, 20), 128, dtype=np.uint8)
        masks = slice_layers(lum, 5, invert=False)
        # Only 1 unique value, so layer 0 gets it, layers 1-3 are empty
        assert np.all(masks[0] == 255)
        assert np.all(masks[1] == 0)
        assert np.all(masks[2] == 0)
        assert np.all(masks[3] == 0)
        assert np.all(masks[4] == 255)  # backplate

    def test_posterized_values_correctly_detected(self):
        """Posterized image with k-means cluster centers maps correctly."""
        # Simulate k-means output with non-evenly-spaced values
        lum = np.zeros((30, 30), dtype=np.uint8)
        lum[:10, :] = 20    # cluster center 1
        lum[10:20, :] = 85  # cluster center 2
        lum[20:, :] = 230   # cluster center 3
        masks = slice_layers(lum, 4, invert=False)
        # 3 bands + backplate
        # Dark=Foreground: sorted [20, 85, 230]
        assert np.all(masks[0][:10, :] == 255)   # value 20
        assert np.all(masks[0][10:, :] == 0)
        assert np.all(masks[1][10:20, :] == 255)  # value 85
        assert np.all(masks[1][:10, :] == 0)
        assert np.all(masks[2][20:, :] == 255)    # value 230
        assert np.all(masks[2][:20, :] == 0)

    def test_more_unique_values_than_bands(self):
        """Excess unique values are truncated to num_bands."""
        # 6 unique values but only 4 bands requested (5 layers)
        lum = np.zeros((60, 10), dtype=np.uint8)
        lum[:10, :] = 10
        lum[10:20, :] = 50
        lum[20:30, :] = 100
        lum[30:40, :] = 150
        lum[40:50, :] = 200
        lum[50:, :] = 250
        masks = slice_layers(lum, 5, invert=False)
        # Should still return 5 masks (4 bands + backplate)
        assert len(masks) == 5
        assert np.all(masks[-1] == 255)

    def test_fewer_unique_values_than_bands(self):
        """Fewer unique values than bands: empty masks fill the gap."""
        # Only 2 unique values but 4 bands requested (5 layers)
        lum = np.zeros((20, 20), dtype=np.uint8)
        lum[:10, :] = 50
        lum[10:, :] = 200
        masks = slice_layers(lum, 5, invert=False)
        assert len(masks) == 5
        # First 2 masks have content, next 2 are empty, last is backplate
        assert np.any(masks[0] == 255)
        assert np.any(masks[1] == 255)
        assert np.all(masks[2] == 0)
        assert np.all(masks[3] == 0)
        assert np.all(masks[4] == 255)

    def test_minimum_layers(self):
        """Minimum layer count (3) works."""
        lum = np.zeros((30, 30), dtype=np.uint8)
        lum[:15, :] = 80
        lum[15:, :] = 180
        masks = slice_layers(lum, 3, False)
        assert len(masks) == 3
        assert np.all(masks[-1] == 255)

    def test_maximum_layers(self):
        """Maximum layer count (8) works."""
        # 7 unique values for 8 layers
        lum = np.zeros((70, 10), dtype=np.uint8)
        for i in range(7):
            lum[i * 10:(i + 1) * 10, :] = i * 36  # 0, 36, 72, ...
        masks = slice_layers(lum, 8, False)
        assert len(masks) == 8
        assert np.all(masks[-1] == 255)
