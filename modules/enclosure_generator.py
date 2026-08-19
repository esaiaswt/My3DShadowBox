"""Parametric enclosure generator for the 3D Shadow Box Maker.

Generates a slotted main housing and slide-in top lid using constructive
box primitives. All geometry uses <=45 degree overhangs for FDM printability.
"""

import logging
from typing import Callable, Optional

import numpy as np
import trimesh

from modules.logger_config import setup_logging

logger = setup_logging()


def _create_box(width: float, height: float, depth: float,
                center: Optional[np.ndarray] = None) -> trimesh.Trimesh:
    """Create a box primitive at the given center (default origin).

    Args:
        width: X dimension in mm.
        height: Y dimension in mm.
        depth: Z dimension in mm.
        center: Optional (3,) array for box center position.

    Returns:
        A watertight box Trimesh.
    """
    box = trimesh.creation.box(extents=[width, height, depth])
    if center is not None:
        box.apply_translation(center)
    return box


def _boolean_difference(mesh_a: trimesh.Trimesh,
                        mesh_b: trimesh.Trimesh) -> trimesh.Trimesh:
    """Perform boolean difference (A - B) using trimesh.

    Falls back to returning mesh_a unchanged if the operation fails.

    Args:
        mesh_a: The base mesh.
        mesh_b: The mesh to subtract.

    Returns:
        Result mesh of A - B.
    """
    try:
        result = mesh_a.difference(mesh_b)
        if result is None or len(result.faces) == 0:
            logger.warning("Boolean difference produced empty result, returning original")
            return mesh_a
        return result
    except Exception as e:
        logger.error(f"Boolean difference failed: {e}")
        return mesh_a


def _compute_total_depth(
    thicknesses: list[float],
    slot_tolerance: float,
    layer_spacing: float,
    front_lip: float,
    back_wall: float,
    led_enabled: bool,
    led_channel_depth: float
) -> float:
    """Compute total enclosure depth using the parametric formula.

    Formula:
        total_depth = front_lip
                    + sum(thickness_i + slot_tolerance for each panel)
                    + (N-1) * layer_spacing
                    + back_wall
                    + (led_channel_depth if led_enabled else 0)

    Args:
        thicknesses: List of panel thickness values in mm.
        slot_tolerance: Additional clearance per slot in mm.
        layer_spacing: Air gap between panels in mm.
        front_lip: Front retaining bezel depth in mm.
        back_wall: Back wall thickness in mm.
        led_enabled: Whether LED channel is included.
        led_channel_depth: Depth of LED channel in mm.

    Returns:
        Total enclosure depth in mm.
    """
    n = len(thicknesses)
    slot_sum = sum(t + slot_tolerance for t in thicknesses)
    spacing_total = (n - 1) * layer_spacing
    led_depth = led_channel_depth if led_enabled else 0.0

    total = front_lip + slot_sum + spacing_total + back_wall + led_depth
    return total


def _compute_slot_positions(
    thicknesses: list[float],
    slot_tolerance: float,
    layer_spacing: float,
    front_lip: float
) -> list[tuple[float, float]]:
    """Compute Z positions and widths for each panel slot.

    Slots are ordered front-to-back along the Z axis, starting after
    the front lip.

    Args:
        thicknesses: List of panel thickness values in mm.
        slot_tolerance: Additional clearance per slot in mm.
        layer_spacing: Air gap between panels in mm.
        front_lip: Front retaining bezel depth in mm.

    Returns:
        List of (z_center, slot_width) tuples for each slot.
    """
    positions = []
    z_cursor = front_lip

    for i, thickness in enumerate(thicknesses):
        slot_width = thickness + slot_tolerance
        z_center = z_cursor + slot_width / 2.0
        positions.append((z_center, slot_width))
        z_cursor += slot_width
        if i < len(thicknesses) - 1:
            z_cursor += layer_spacing

    return positions


def generate_enclosure(
    panel_width_mm: float,
    panel_height_mm: float,
    thicknesses: list[float],
    slot_tolerance: float,
    layer_spacing: float,
    wall_thickness: float,
    front_lip: float,
    back_wall: float,
    led_enabled: bool,
    led_channel_depth: float
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Generate parametric enclosure housing and lid meshes.

    Creates a slotted main housing and slide-in top lid using constructive
    box primitives with no overhang > 45 degrees.

    Args:
        panel_width_mm: Panel width in mm (X dimension).
        panel_height_mm: Panel height in mm (Y dimension).
        thicknesses: List of per-panel thickness values in mm.
        slot_tolerance: Clearance added to each slot width in mm.
        layer_spacing: Air gap between adjacent panels in mm.
        wall_thickness: Housing wall thickness in mm.
        front_lip: Front retaining bezel depth in mm.
        back_wall: Back wall thickness in mm.
        led_enabled: Whether to include LED channel.
        led_channel_depth: LED channel depth in mm (used only when enabled).

    Returns:
        Tuple of (housing_mesh, lid_mesh) as Trimesh objects.
    """
    logger.info("Starting enclosure generation")
    logger.info(
        f"Parameters: panel={panel_width_mm:.1f}x{panel_height_mm:.1f}mm, "
        f"panels={len(thicknesses)}, wall={wall_thickness:.1f}mm, "
        f"tolerance={slot_tolerance:.2f}mm, spacing={layer_spacing:.1f}mm, "
        f"LED={'ON' if led_enabled else 'OFF'}"
    )

    # Compute total depth
    total_depth = _compute_total_depth(
        thicknesses, slot_tolerance, layer_spacing,
        front_lip, back_wall, led_enabled, led_channel_depth
    )

    # Outer dimensions (panels + walls on each side)
    outer_width = panel_width_mm + 2 * wall_thickness
    outer_height = panel_height_mm + 2 * wall_thickness
    outer_depth = total_depth + 2 * wall_thickness

    logger.info(
        f"Enclosure outer dimensions: "
        f"{outer_width:.1f} x {outer_height:.1f} x {outer_depth:.1f} mm"
    )
    logger.info(f"Total internal depth: {total_depth:.1f} mm")

    # Rail channel dimensions
    rail_width = 2.0  # mm - width of rail groove
    rail_depth = 2.0  # mm - depth of rail groove into wall

    # =========================================================
    # HOUSING GENERATION
    # =========================================================

    # Step 1: Create outer shell box centered so front face is at Z=0
    outer_center = np.array([0.0, 0.0, outer_depth / 2.0])
    housing = _create_box(outer_width, outer_height, outer_depth, outer_center)

    # Step 2: Build combined subtraction mesh (cavity + slots + rails + LED)
    # This approach batches all subtractions into one boolean op for performance.
    subtraction_parts = []

    # Main interior cavity - open at top for lid
    cavity_width = panel_width_mm
    cavity_height = panel_height_mm + rail_depth  # extends up through top for lid opening
    cavity_depth = total_depth
    cavity_center = np.array([
        0.0,
        rail_depth / 2.0,  # shift up so top is open for lid
        wall_thickness + total_depth / 2.0
    ])
    subtraction_parts.append(
        _create_box(cavity_width, cavity_height, cavity_depth, cavity_center)
    )

    # Slot grooves in left, right, and bottom walls
    slot_positions = _compute_slot_positions(
        thicknesses, slot_tolerance, layer_spacing, front_lip
    )
    logger.info(f"Slot positions (z_center, width): {slot_positions}")

    slot_groove_depth = wall_thickness * 0.6  # Grooves extend 60% into wall
    slot_groove_height = panel_height_mm  # Full panel height

    for i, (z_center, slot_width) in enumerate(slot_positions):
        z_abs = wall_thickness + z_center  # Offset by front wall

        # Left wall groove (negative X side)
        left_groove_center = np.array([
            -(panel_width_mm / 2.0 + slot_groove_depth / 2.0),
            0.0,
            z_abs
        ])
        subtraction_parts.append(
            _create_box(slot_groove_depth, slot_groove_height, slot_width, left_groove_center)
        )

        # Right wall groove (positive X side)
        right_groove_center = np.array([
            panel_width_mm / 2.0 + slot_groove_depth / 2.0,
            0.0,
            z_abs
        ])
        subtraction_parts.append(
            _create_box(slot_groove_depth, slot_groove_height, slot_width, right_groove_center)
        )

        # Bottom groove for panel support
        bottom_groove_center = np.array([
            0.0,
            -(panel_height_mm / 2.0 + slot_groove_depth / 2.0),
            z_abs
        ])
        subtraction_parts.append(
            _create_box(panel_width_mm, slot_groove_depth, slot_width, bottom_groove_center)
        )

        logger.debug(
            f"Slot {i + 1}: z_center={z_center:.2f}mm, width={slot_width:.2f}mm"
        )

    # Rail channels on top edges for lid (run along Z axis)
    rail_channel_center_y = outer_height / 2.0 - rail_depth / 2.0

    # Left rail channel
    left_rail_center = np.array([
        -(cavity_width / 2.0 - rail_width / 2.0),
        rail_channel_center_y,
        outer_depth / 2.0
    ])
    subtraction_parts.append(
        _create_box(rail_width, rail_depth, outer_depth + 0.1, left_rail_center)
    )

    # Right rail channel
    right_rail_center = np.array([
        cavity_width / 2.0 - rail_width / 2.0,
        rail_channel_center_y,
        outer_depth / 2.0
    ])
    subtraction_parts.append(
        _create_box(rail_width, rail_depth, outer_depth + 0.1, right_rail_center)
    )

    # LED channel (if enabled)
    if led_enabled:
        led_width = panel_width_mm - 4.0  # Slightly narrower than panel
        led_height = 10.0  # 10mm strip height
        led_depth_actual = led_channel_depth

        # Position at the rear of the enclosure, centered low
        led_center = np.array([
            0.0,
            -(panel_height_mm / 2.0 - led_height / 2.0 - 2.0),
            outer_depth - wall_thickness - led_depth_actual / 2.0
        ])
        subtraction_parts.append(
            _create_box(led_width, led_height, led_depth_actual, led_center)
        )

        # Cable cutout hole through back wall
        cable_width = 8.0
        cable_height = 6.0
        cable_center = np.array([
            0.0,
            -(panel_height_mm / 2.0 - led_height / 2.0 - 2.0),
            outer_depth - wall_thickness / 2.0
        ])
        subtraction_parts.append(
            _create_box(cable_width, cable_height, wall_thickness + 0.2, cable_center)
        )

        logger.info(
            f"LED channel added: {led_width:.1f}x{led_height:.1f}x{led_depth_actual:.1f}mm "
            f"with cable cutout {cable_width:.1f}x{cable_height:.1f}mm"
        )

    # Perform single combined boolean subtraction
    combined_subtraction = trimesh.util.concatenate(subtraction_parts)
    housing = _boolean_difference(housing, combined_subtraction)

    # Validate housing mesh
    if not housing.is_watertight:
        logger.warning("Housing mesh is not watertight, attempting repair")
        trimesh.repair.fix_normals(housing)
        trimesh.repair.fill_holes(housing)
        if housing.is_watertight:
            logger.info("Housing mesh repaired successfully")
        else:
            logger.error("Housing mesh could not be repaired to watertight state")

    logger.info(
        f"Housing mesh: {len(housing.vertices)} vertices, "
        f"{len(housing.faces)} faces, watertight={housing.is_watertight}"
    )

    # =========================================================
    # LID GENERATION
    # =========================================================

    # Lid is a flat plate with tongue rails on both sides
    lid_thickness = wall_thickness
    lid_width = cavity_width  # Fits inside the housing opening
    lid_depth = outer_depth - 0.5  # Slightly shorter than housing for clearance

    lid_center = np.array([0.0, 0.0, lid_depth / 2.0])
    lid_plate = _create_box(lid_width, lid_thickness, lid_depth, lid_center)

    # Add tongue rails that slide into the housing rail channels
    tongue_width = rail_width - 0.3  # Slightly smaller for clearance
    tongue_depth_dim = rail_depth - 0.3  # Slightly smaller for clearance

    # Left tongue
    left_tongue_center = np.array([
        -(lid_width / 2.0 - tongue_width / 2.0),
        -(lid_thickness / 2.0 + tongue_depth_dim / 2.0),
        lid_depth / 2.0
    ])
    left_tongue = _create_box(tongue_width, tongue_depth_dim, lid_depth, left_tongue_center)

    # Right tongue
    right_tongue_center = np.array([
        lid_width / 2.0 - tongue_width / 2.0,
        -(lid_thickness / 2.0 + tongue_depth_dim / 2.0),
        lid_depth / 2.0
    ])
    right_tongue = _create_box(tongue_width, tongue_depth_dim, lid_depth, right_tongue_center)

    # Combine lid plate with tongues
    lid = trimesh.util.concatenate([lid_plate, left_tongue, right_tongue])

    # Position lid at housing top
    lid.apply_translation(np.array([
        0.0,
        outer_height / 2.0 - lid_thickness / 2.0,
        0.0
    ]))

    # Validate lid mesh
    if not lid.is_watertight:
        logger.warning("Lid mesh is not watertight, attempting repair")
        trimesh.repair.fix_normals(lid)
        trimesh.repair.fill_holes(lid)
        if lid.is_watertight:
            logger.info("Lid mesh repaired successfully")
        else:
            logger.error("Lid mesh could not be repaired to watertight state")

    logger.info(
        f"Lid mesh: {len(lid.vertices)} vertices, "
        f"{len(lid.faces)} faces, watertight={lid.is_watertight}"
    )
    logger.info("Enclosure generation complete")

    return housing, lid
