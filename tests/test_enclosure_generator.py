"""Unit tests for the enclosure generator module."""

import pytest
import numpy as np
import trimesh

from modules.enclosure_generator import (
    generate_enclosure,
    _compute_total_depth,
    _compute_slot_positions,
    _create_box,
    _boolean_difference,
)


class TestComputeTotalDepth:
    """Tests for the depth formula calculation."""

    def test_basic_depth_no_led(self):
        """Total depth without LED channel matches formula."""
        thicknesses = [2.0, 2.0, 2.0]
        slot_tolerance = 0.4
        layer_spacing = 3.0
        front_lip = 1.5
        back_wall = 2.0

        result = _compute_total_depth(
            thicknesses, slot_tolerance, layer_spacing,
            front_lip, back_wall, led_enabled=False, led_channel_depth=10.0
        )

        # front_lip + 3*(2.0+0.4) + 2*3.0 + back_wall
        # = 1.5 + 7.2 + 6.0 + 2.0 = 16.7
        expected = 1.5 + 3 * (2.0 + 0.4) + 2 * 3.0 + 2.0
        assert result == pytest.approx(expected)

    def test_basic_depth_with_led(self):
        """Total depth with LED channel adds led_channel_depth."""
        thicknesses = [2.0, 2.0, 2.0]
        slot_tolerance = 0.4
        layer_spacing = 3.0
        front_lip = 1.5
        back_wall = 2.0
        led_channel_depth = 10.0

        result = _compute_total_depth(
            thicknesses, slot_tolerance, layer_spacing,
            front_lip, back_wall, led_enabled=True, led_channel_depth=led_channel_depth
        )

        expected = 1.5 + 3 * (2.0 + 0.4) + 2 * 3.0 + 2.0 + 10.0
        assert result == pytest.approx(expected)

    def test_varying_thicknesses(self):
        """Varying per-panel thicknesses are summed correctly."""
        thicknesses = [1.0, 2.0, 3.0, 4.0]
        slot_tolerance = 0.3
        layer_spacing = 2.5
        front_lip = 1.0
        back_wall = 1.5

        result = _compute_total_depth(
            thicknesses, slot_tolerance, layer_spacing,
            front_lip, back_wall, led_enabled=False, led_channel_depth=10.0
        )

        # 1.0 + (1.0+0.3 + 2.0+0.3 + 3.0+0.3 + 4.0+0.3) + 3*2.5 + 1.5
        # = 1.0 + 11.2 + 7.5 + 1.5 = 21.2
        expected = 1.0 + (1.3 + 2.3 + 3.3 + 4.3) + 3 * 2.5 + 1.5
        assert result == pytest.approx(expected)

    def test_single_panel(self):
        """Single panel has no inter-panel spacing."""
        thicknesses = [2.0]
        result = _compute_total_depth(
            thicknesses, 0.4, 3.0, 1.5, 2.0,
            led_enabled=False, led_channel_depth=10.0
        )
        # 1.5 + (2.0+0.4) + 0*3.0 + 2.0 = 5.9
        expected = 1.5 + 2.4 + 0 + 2.0
        assert result == pytest.approx(expected)


class TestComputeSlotPositions:
    """Tests for slot position calculations."""

    def test_three_uniform_panels(self):
        """Three panels with uniform thickness produce correct positions."""
        thicknesses = [2.0, 2.0, 2.0]
        slot_tolerance = 0.4
        layer_spacing = 3.0
        front_lip = 1.5

        positions = _compute_slot_positions(
            thicknesses, slot_tolerance, layer_spacing, front_lip
        )

        assert len(positions) == 3

        # Slot 1: starts at front_lip=1.5, width=2.4, center=1.5+1.2=2.7
        assert positions[0][0] == pytest.approx(2.7)
        assert positions[0][1] == pytest.approx(2.4)

        # Slot 2: starts at 1.5+2.4+3.0=6.9, center=6.9+1.2=8.1
        assert positions[1][0] == pytest.approx(8.1)
        assert positions[1][1] == pytest.approx(2.4)

        # Slot 3: starts at 6.9+2.4+3.0=12.3, center=12.3+1.2=13.5
        assert positions[2][0] == pytest.approx(13.5)
        assert positions[2][1] == pytest.approx(2.4)

    def test_varying_thicknesses(self):
        """Varying thicknesses produce correct slot widths."""
        thicknesses = [1.0, 3.0]
        slot_tolerance = 0.5
        layer_spacing = 2.0
        front_lip = 1.0

        positions = _compute_slot_positions(
            thicknesses, slot_tolerance, layer_spacing, front_lip
        )

        assert len(positions) == 2
        # Slot 1: width=1.5, center=1.0+0.75=1.75
        assert positions[0][1] == pytest.approx(1.5)
        assert positions[0][0] == pytest.approx(1.75)
        # Slot 2: starts at 1.0+1.5+2.0=4.5, width=3.5, center=4.5+1.75=6.25
        assert positions[1][1] == pytest.approx(3.5)
        assert positions[1][0] == pytest.approx(6.25)


class TestCreateBox:
    """Tests for box primitive creation."""

    def test_box_dimensions(self):
        """Created box has correct extents."""
        box = _create_box(10.0, 20.0, 30.0)
        extents = box.bounding_box.extents
        assert extents[0] == pytest.approx(10.0)
        assert extents[1] == pytest.approx(20.0)
        assert extents[2] == pytest.approx(30.0)

    def test_box_is_watertight(self):
        """Box primitives are always watertight."""
        box = _create_box(5.0, 5.0, 5.0)
        assert box.is_watertight

    def test_box_with_center(self):
        """Box positioned at center has correct bounds."""
        center = np.array([10.0, 20.0, 30.0])
        box = _create_box(4.0, 6.0, 8.0, center)
        centroid = box.centroid
        assert centroid[0] == pytest.approx(10.0, abs=0.01)
        assert centroid[1] == pytest.approx(20.0, abs=0.01)
        assert centroid[2] == pytest.approx(30.0, abs=0.01)


class TestBooleanDifference:
    """Tests for boolean difference operations."""

    def test_difference_reduces_volume(self):
        """Subtracting a box reduces volume."""
        outer = _create_box(10.0, 10.0, 10.0)
        inner = _create_box(5.0, 5.0, 5.0)
        result = _boolean_difference(outer, inner)
        # Volume should be less than original
        assert result.volume < outer.volume

    def test_non_overlapping_no_change(self):
        """Non-overlapping subtraction leaves mesh unchanged."""
        box_a = _create_box(10.0, 10.0, 10.0)
        box_b = _create_box(5.0, 5.0, 5.0, np.array([100.0, 100.0, 100.0]))
        result = _boolean_difference(box_a, box_b)
        assert result.volume == pytest.approx(box_a.volume, rel=0.01)


class TestGenerateEnclosure:
    """Integration tests for the full enclosure generation."""

    @pytest.fixture
    def default_params(self):
        """Standard test parameters (smaller size for fast boolean ops)."""
        return {
            "panel_width_mm": 50.0,
            "panel_height_mm": 40.0,
            "thicknesses": [2.0, 2.0, 2.0],
            "slot_tolerance": 0.4,
            "layer_spacing": 3.0,
            "wall_thickness": 2.0,
            "front_lip": 1.5,
            "back_wall": 2.0,
            "led_enabled": False,
            "led_channel_depth": 10.0,
        }

    def test_returns_two_meshes(self, default_params):
        """Function returns a tuple of two trimesh objects."""
        housing, lid = generate_enclosure(**default_params)
        assert isinstance(housing, trimesh.Trimesh)
        assert isinstance(lid, trimesh.Trimesh)

    def test_housing_has_faces(self, default_params):
        """Housing mesh has non-zero geometry."""
        housing, _ = generate_enclosure(**default_params)
        assert len(housing.faces) > 0
        assert len(housing.vertices) > 0

    def test_lid_has_faces(self, default_params):
        """Lid mesh has non-zero geometry."""
        _, lid = generate_enclosure(**default_params)
        assert len(lid.faces) > 0
        assert len(lid.vertices) > 0

    def test_housing_outer_dimensions(self, default_params):
        """Housing outer dimensions match panel + 2x wall thickness."""
        housing, _ = generate_enclosure(**default_params)
        extents = housing.bounding_box.extents

        expected_width = 50.0 + 2 * 2.0  # panel_width + 2*wall
        expected_height = 40.0 + 2 * 2.0  # panel_height + 2*wall

        # X dimension (width)
        assert extents[0] == pytest.approx(expected_width, rel=0.05)
        # Y dimension (height)
        assert extents[1] == pytest.approx(expected_height, rel=0.05)

    def test_total_depth_matches_formula(self, default_params):
        """Housing Z extent matches the depth formula."""
        housing, _ = generate_enclosure(**default_params)
        extents = housing.bounding_box.extents

        expected_depth = _compute_total_depth(
            default_params["thicknesses"],
            default_params["slot_tolerance"],
            default_params["layer_spacing"],
            default_params["front_lip"],
            default_params["back_wall"],
            default_params["led_enabled"],
            default_params["led_channel_depth"],
        )
        expected_outer_depth = expected_depth + 2 * default_params["wall_thickness"]

        # Z dimension (depth)
        assert extents[2] == pytest.approx(expected_outer_depth, rel=0.05)

    def test_led_channel_increases_depth(self, default_params):
        """Enabling LED increases housing depth by led_channel_depth."""
        housing_no_led, _ = generate_enclosure(**default_params)

        default_params["led_enabled"] = True
        housing_led, _ = generate_enclosure(**default_params)

        depth_diff = (
            housing_led.bounding_box.extents[2]
            - housing_no_led.bounding_box.extents[2]
        )
        assert depth_diff == pytest.approx(
            default_params["led_channel_depth"], rel=0.05
        )

    def test_led_disabled_no_channel(self, default_params):
        """LED disabled produces smaller depth (no channel)."""
        default_params["led_enabled"] = False
        housing_off, _ = generate_enclosure(**default_params)

        default_params["led_enabled"] = True
        housing_on, _ = generate_enclosure(**default_params)

        assert housing_off.bounding_box.extents[2] < housing_on.bounding_box.extents[2]

    def test_housing_volume_positive(self, default_params):
        """Housing has positive volume."""
        housing, _ = generate_enclosure(**default_params)
        assert housing.volume > 0

    def test_lid_volume_positive(self, default_params):
        """Lid has positive volume."""
        _, lid = generate_enclosure(**default_params)
        assert lid.volume > 0

    def test_slot_width_matches_tolerance(self, default_params):
        """Each slot width should be thickness + tolerance."""
        # This is a formula test via _compute_slot_positions
        positions = _compute_slot_positions(
            default_params["thicknesses"],
            default_params["slot_tolerance"],
            default_params["layer_spacing"],
            default_params["front_lip"],
        )
        for _, width in positions:
            assert width == pytest.approx(2.0 + 0.4)

    def test_different_panel_counts(self):
        """Different panel counts produce different depth."""
        params_3 = {
            "panel_width_mm": 50.0,
            "panel_height_mm": 40.0,
            "thicknesses": [2.0, 2.0, 2.0],
            "slot_tolerance": 0.4,
            "layer_spacing": 3.0,
            "wall_thickness": 2.0,
            "front_lip": 1.5,
            "back_wall": 2.0,
            "led_enabled": False,
            "led_channel_depth": 10.0,
        }
        params_5 = dict(params_3)
        params_5["thicknesses"] = [2.0] * 5

        housing_3, _ = generate_enclosure(**params_3)
        housing_5, _ = generate_enclosure(**params_5)

        assert housing_5.bounding_box.extents[2] > housing_3.bounding_box.extents[2]
