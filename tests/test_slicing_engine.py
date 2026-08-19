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
            assert len(masks) == n, f"Expected {n} masks, got {len(masks)}"

    def test_mask_dimensions_match_input(self):
        """Each mask has the same dimensions as the input luminance map."""
        lum = np.zeros((80, 120), dtype=np.uint8)
        masks = slice_layers(lum, 5, False)
        for i, mask in enumerate(masks):
            assert mask.shape == (80, 120), f"Mask {i} shape mismatch"

    def test_masks_are_binary_uint8(self):
        """Masks contain only 0 and 255 values as uint8."""
        lum = np.random.randint(0, 256, (50, 50), dtype=np.uint8)
        masks = slice_layers(lum, 5, False)
        for i, mask in enumerate(masks):
            assert mask.dtype == np.uint8, f"Mask {i} dtype is {mask.dtype}"
            unique_vals = set(np.unique(mask))
            assert unique_vals.issubset({0, 255}), (
                f"Mask {i} contains values other than 0 and 255: {unique_vals}"
            )

    def test_last_mask_is_solid_backplate(self):
        """The last mask (Layer N) is always a solid white backplate."""
        lum = np.random.randint(0, 256, (60, 60), dtype=np.uint8)
        for n in range(3, 9):
            masks = slice_layers(lum, n, False)
            backplate = masks[-1]
            assert np.all(backplate == 255), (
                f"Backplate for {n} layers is not solid"
            )

    def test_last_mask_solid_for_invert_mode(self):
        """Backplate is solid regardless of inversion mode."""
        lum = np.random.randint(0, 256, (60, 60), dtype=np.uint8)
        masks = slice_layers(lum, 5, True)
        assert np.all(masks[-1] == 255)

    def test_dark_foreground_darker_pixels_in_earlier_layers(self):
        """Dark=Foreground mode: darker pixels appear in earlier layers."""
        # Create a gradient from 0 (left) to 255 (right)
        lum = np.tile(np.arange(256, dtype=np.uint8), (10, 1))  # 10x256

        masks = slice_layers(lum, 4, invert=False)

        # Layer 1 should only include the darkest pixels (< 64)
        # Layer 2 should include pixels < 128 (superset of layer 1)
        # Layer 3 should include pixels < 192 (superset of layer 2)
        # Layer 4 is solid backplate

        # Verify earlier layers are subsets of later layers
        for i in range(len(masks) - 2):
            included_current = masks[i] == 255
            included_next = masks[i + 1] == 255
            assert np.all(included_current <= included_next), (
                f"Layer {i+1} is not a subset of layer {i+2}"
            )

    def test_light_foreground_brighter_pixels_in_earlier_layers(self):
        """Light=Foreground mode: brighter pixels appear in earlier layers."""
        # Create a gradient from 0 (left) to 255 (right)
        lum = np.tile(np.arange(256, dtype=np.uint8), (10, 1))  # 10x256

        masks = slice_layers(lum, 4, invert=True)

        # Layer 1 should only include brightest pixels (> 192)
        # Layer 2 should include pixels > 128 (superset of layer 1)
        # Layer 3 should include pixels > 64 (superset of layer 2)
        # Layer 4 is solid backplate

        # Verify earlier layers are subsets of later layers (cumulative)
        for i in range(len(masks) - 2):
            included_current = masks[i] == 255
            included_next = masks[i + 1] == 255
            assert np.all(included_current <= included_next), (
                f"Layer {i+1} is not a subset of layer {i+2}"
            )

    def test_cumulative_masks(self):
        """Each layer includes all regions from previous layers."""
        lum = np.random.randint(0, 256, (50, 50), dtype=np.uint8)
        masks = slice_layers(lum, 6, False)

        for i in range(len(masks) - 1):
            current = masks[i] == 255
            next_layer = masks[i + 1] == 255
            assert np.all(current <= next_layer), (
                f"Layer {i+1} regions not included in layer {i+2}"
            )

    def test_cumulative_masks_invert(self):
        """Cumulative property holds in Light=Foreground mode too."""
        lum = np.random.randint(0, 256, (50, 50), dtype=np.uint8)
        masks = slice_layers(lum, 6, True)

        for i in range(len(masks) - 1):
            current = masks[i] == 255
            next_layer = masks[i + 1] == 255
            assert np.all(current <= next_layer), (
                f"Layer {i+1} regions not included in layer {i+2} (invert)"
            )

    def test_dark_foreground_thresholds(self):
        """Verify specific threshold values for Dark=Foreground mode."""
        # Uniform image with value 100
        lum = np.full((10, 10), 100, dtype=np.uint8)

        # With 4 layers: thresholds at 64, 128, 192
        masks = slice_layers(lum, 4, invert=False)

        # Pixel value 100 < 64? No -> mask 0 should be all black
        assert np.all(masks[0] == 0)
        # Pixel value 100 < 128? Yes -> mask 1 should be all white
        assert np.all(masks[1] == 255)
        # Pixel value 100 < 192? Yes -> mask 2 should be all white
        assert np.all(masks[2] == 255)
        # Mask 3 is backplate
        assert np.all(masks[3] == 255)

    def test_light_foreground_thresholds(self):
        """Verify specific threshold values for Light=Foreground mode."""
        # Uniform image with value 200
        lum = np.full((10, 10), 200, dtype=np.uint8)

        # With 4 layers: thresholds at 255-64=191, 255-128=127, 255-192=63
        masks = slice_layers(lum, 4, invert=True)

        # Pixel value 200 > 191? Yes -> mask 0 should be all white
        assert np.all(masks[0] == 255)
        # Pixel value 200 > 127? Yes -> mask 1 should be all white
        assert np.all(masks[1] == 255)
        # Pixel value 200 > 63? Yes -> mask 2 should be all white
        assert np.all(masks[2] == 255)
        # Mask 3 is backplate
        assert np.all(masks[3] == 255)

    def test_all_black_image(self):
        """All-black image: all pixels should be included from layer 1."""
        lum = np.zeros((20, 20), dtype=np.uint8)
        masks = slice_layers(lum, 5, invert=False)

        # Pixel value 0 < (1 * 51.2) = True -> first mask is all white
        assert np.all(masks[0] == 255)

    def test_all_white_image(self):
        """All-white image with Dark=Foreground: first mask should be black."""
        lum = np.full((20, 20), 255, dtype=np.uint8)
        masks = slice_layers(lum, 5, invert=False)

        # Pixel value 255 < 51.2? No
        assert np.all(masks[0] == 0)
        # Pixel value 255 < 102.4? No
        assert np.all(masks[1] == 0)
        # Pixel value 255 < 153.6? No
        assert np.all(masks[2] == 0)
        # Pixel value 255 < 204.8? No
        assert np.all(masks[3] == 0)
        # Backplate is always solid
        assert np.all(masks[4] == 255)

    def test_minimum_layers(self):
        """Minimum layer count (3) works correctly."""
        lum = np.random.randint(0, 256, (30, 30), dtype=np.uint8)
        masks = slice_layers(lum, 3, False)
        assert len(masks) == 3
        assert np.all(masks[-1] == 255)

    def test_maximum_layers(self):
        """Maximum layer count (8) works correctly."""
        lum = np.random.randint(0, 256, (30, 30), dtype=np.uint8)
        masks = slice_layers(lum, 8, False)
        assert len(masks) == 8
        assert np.all(masks[-1] == 255)
