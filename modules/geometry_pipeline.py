"""Geometry pipeline module for contour extraction, frame bezel, and island management.

Handles conversion of binary masks to Shapely polygons, application of outer
frame bezels, detection of floating islands, and generation of bridge straps.
"""

import logging
from typing import Any, Optional, Union

import cv2
import numpy as np
import streamlit as st
from shapely import ops
from shapely.geometry import (
    GeometryCollection,
    MultiPolygon,
    Polygon,
    box,
)

from config import AppConfig

logger = logging.getLogger("shadowbox")


# ---------------------------------------------------------------------------
# Task 5: Contour Extraction and Polygon Construction
# ---------------------------------------------------------------------------


@st.cache_data
def extract_contours(mask: np.ndarray) -> Union[list, GeometryCollection]:
    """Extract and validate polygons from a binary mask.

    Uses cv2.findContours with RETR_CCOMP to get two-level hierarchy
    (exterior contours with their direct holes). Discards contours with
    area < 4 pixels, converts to Shapely Polygons, applies buffer(0) repair
    on invalid polygons, and discards those still invalid after repair.

    Args:
        mask: Binary mask (uint8, values 0 or 255).

    Returns:
        List of valid Shapely Polygon objects. Returns an empty
        GeometryCollection if no valid contours remain.
    """
    logger.debug(f"extract_contours: input mask shape={mask.shape}, dtype={mask.dtype}")

    # Find contours with two-level hierarchy
    contours, hierarchy = cv2.findContours(
        mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None:
        logger.info("No contours found in mask — returning empty GeometryCollection")
        return GeometryCollection()

    hierarchy = hierarchy[0]  # Shape: (N, 4) — [next, prev, first_child, parent]
    logger.debug(f"Raw contour count: {len(contours)}")

    # Group contours: exteriors (parent == -1) with their holes (parent != -1)
    # RETR_CCOMP gives two levels: top-level contours and their immediate children
    exterior_indices = []
    holes_map: dict[int, list[int]] = {}  # exterior_index -> list of hole indices

    for idx in range(len(contours)):
        parent = hierarchy[idx][3]
        if parent == -1:
            # Top-level exterior contour
            exterior_indices.append(idx)
            holes_map[idx] = []
        else:
            # Hole belonging to its parent exterior
            if parent not in holes_map:
                holes_map[parent] = []
            holes_map[parent].append(idx)

    logger.debug(
        f"Exterior contours: {len(exterior_indices)}, "
        f"total hole contours: {sum(len(h) for h in holes_map.values())}"
    )

    # Convert contours to Shapely Polygons
    valid_polygons: list[Polygon] = []
    discarded_small = 0
    discarded_invalid = 0

    for ext_idx in exterior_indices:
        ext_contour = contours[ext_idx]

        # Check area threshold
        ext_area = cv2.contourArea(ext_contour)
        if ext_area < 4:
            discarded_small += 1
            continue

        # Need at least 3 points for a polygon
        if len(ext_contour) < 3:
            discarded_small += 1
            continue

        # Convert exterior contour to coordinate list
        ext_coords = ext_contour.reshape(-1, 2).tolist()
        # Close the ring if not already closed
        if ext_coords[0] != ext_coords[-1]:
            ext_coords.append(ext_coords[0])

        # Gather hole coordinates
        hole_rings = []
        for hole_idx in holes_map.get(ext_idx, []):
            hole_contour = contours[hole_idx]
            hole_area = cv2.contourArea(hole_contour)
            if hole_area < 4:
                discarded_small += 1
                continue
            if len(hole_contour) < 3:
                continue
            hole_coords = hole_contour.reshape(-1, 2).tolist()
            if hole_coords[0] != hole_coords[-1]:
                hole_coords.append(hole_coords[0])
            hole_rings.append(hole_coords)

        # Create Shapely Polygon
        try:
            poly = Polygon(ext_coords, hole_rings)
        except Exception as e:
            logger.warning(
                f"Failed to create polygon from contour {ext_idx}: {e}"
            )
            discarded_invalid += 1
            continue

        # Validate and repair
        if not poly.is_valid:
            poly = poly.buffer(0)
            # buffer(0) may return MultiPolygon
            if isinstance(poly, MultiPolygon):
                for sub_poly in poly.geoms:
                    if sub_poly.is_valid and not sub_poly.is_empty:
                        valid_polygons.append(sub_poly)
                    else:
                        logger.warning(
                            f"Sub-polygon from contour {ext_idx} still invalid "
                            f"after buffer(0) repair — discarding"
                        )
                        discarded_invalid += 1
                continue
            elif not poly.is_valid or poly.is_empty:
                logger.warning(
                    f"Polygon from contour {ext_idx} still invalid "
                    f"after buffer(0) repair — discarding"
                )
                discarded_invalid += 1
                continue

        if not poly.is_empty:
            valid_polygons.append(poly)

    logger.debug(
        f"Contour filtering: {discarded_small} discarded (area < 4px), "
        f"{discarded_invalid} discarded (invalid after repair), "
        f"{len(valid_polygons)} valid polygons retained"
    )

    if not valid_polygons:
        logger.info("Zero valid contours after filtering — returning empty GeometryCollection")
        return GeometryCollection()

    # Performance guard: limit polygon count per layer for complex images
    config = AppConfig()

    # Filter polygons below minimum area threshold
    before_area_filter = len(valid_polygons)
    valid_polygons = [p for p in valid_polygons if p.area >= config.MIN_POLYGON_AREA_PX]
    area_filtered = before_area_filter - len(valid_polygons)
    if area_filtered > 0:
        logger.debug(f"Area filter: removed {area_filtered} polygons below {config.MIN_POLYGON_AREA_PX}px area")

    # Cap polygon count to prevent extrusion hang on complex images
    if len(valid_polygons) > config.MAX_POLYGONS_PER_LAYER:
        # Keep largest polygons by area
        valid_polygons.sort(key=lambda p: p.area, reverse=True)
        dropped = len(valid_polygons) - config.MAX_POLYGONS_PER_LAYER
        valid_polygons = valid_polygons[:config.MAX_POLYGONS_PER_LAYER]
        logger.warning(
            f"Polygon count capped: kept {config.MAX_POLYGONS_PER_LAYER} largest, "
            f"dropped {dropped} smallest polygons to prevent performance issues"
        )

    if not valid_polygons:
        logger.info("Zero valid contours after filtering — returning empty GeometryCollection")
        return GeometryCollection()

    return valid_polygons


# ---------------------------------------------------------------------------
# Task 6: Outer Frame Bezel and Geometry Finalization
# ---------------------------------------------------------------------------


def compute_panel_dimensions(
    image_width_px: int,
    image_height_px: int,
    panel_width_mm: float,
    border_width_mm: float,
) -> tuple[float, float, float]:
    """Calculate physical panel dimensions from image size and target width.

    Computes pixel_scale from width, auto-calculates height from aspect ratio,
    and adds border to both sides.

    Args:
        image_width_px: Source image width in pixels.
        image_height_px: Source image height in pixels.
        panel_width_mm: Desired art area width in mm.
        border_width_mm: Border width added to each side in mm.

    Returns:
        Tuple of (total_width_mm, total_height_mm, pixel_scale).
        pixel_scale converts pixels to mm: mm = px * pixel_scale.
    """
    # pixel_scale maps image width to art width
    pixel_scale = panel_width_mm / image_width_px

    # Art height from aspect ratio
    art_height_mm = image_height_px * pixel_scale

    # Total dimensions include border on all sides
    total_width_mm = panel_width_mm + 2 * border_width_mm
    total_height_mm = art_height_mm + 2 * border_width_mm

    logger.info(
        f"Panel dimensions: art={panel_width_mm:.1f}x{art_height_mm:.1f} mm, "
        f"total={total_width_mm:.1f}x{total_height_mm:.1f} mm, "
        f"pixel_scale={pixel_scale:.4f} mm/px"
    )

    return total_width_mm, total_height_mm, pixel_scale


def apply_frame_bezel(
    polygons: list[Polygon],
    border_width_mm: float,
    panel_width_mm: float,
    pixel_scale: float,
) -> Polygon:
    """Union art polygons with an outer frame border to produce a panel polygon.

    Creates a consistent outer rectangular frame and unions the art polygons
    with the frame border region. Art geometry extending beyond the inner
    frame edge is clipped.

    Args:
        polygons: List of Shapely Polygon objects (art geometry in pixel coords).
        border_width_mm: Border width in mm (added to each side).
        panel_width_mm: Art area width in mm (used to compute image_width_px).
        pixel_scale: Conversion factor (mm = px * pixel_scale).

    Returns:
        Single Shapely Polygon representing the complete panel with frame.
    """
    if not polygons:
        # No art — return just the frame as a solid rectangle
        image_width_px = panel_width_mm / pixel_scale
        # Infer image height from the empty polygon set — use a default square
        logger.info("No art polygons provided — returning solid frame rectangle")
        border_px = border_width_mm / pixel_scale
        outer_w = image_width_px + 2 * border_px
        outer_h = image_width_px + 2 * border_px  # Square fallback
        outer_frame = box(0, 0, outer_w, outer_h)
        return outer_frame

    # Convert border to pixel space for geometry operations
    border_px = border_width_mm / pixel_scale

    # Compute art bounding box from all polygons
    all_bounds = [p.bounds for p in polygons]
    min_x = min(b[0] for b in all_bounds)
    min_y = min(b[1] for b in all_bounds)
    max_x = max(b[2] for b in all_bounds)
    max_y = max(b[3] for b in all_bounds)

    art_width_px = max_x - min_x
    art_height_px = max_y - min_y

    logger.debug(
        f"Art bounding box: ({min_x:.1f},{min_y:.1f}) to ({max_x:.1f},{max_y:.1f}), "
        f"size={art_width_px:.1f}x{art_height_px:.1f} px"
    )

    # Outer frame dimensions: art bbox + 2× border on each side
    outer_min_x = min_x - border_px
    outer_min_y = min_y - border_px
    outer_max_x = max_x + border_px
    outer_max_y = max_y + border_px

    # Create outer frame rectangle
    outer_frame = box(outer_min_x, outer_min_y, outer_max_x, outer_max_y)

    # Create inner cutout (art region boundary)
    inner_frame = box(min_x, min_y, max_x, max_y)

    # Frame border region (outer minus inner)
    frame_border = outer_frame.difference(inner_frame)

    # Clip art polygons to inner frame edge
    clipped_art = []
    for poly in polygons:
        clipped = poly.intersection(inner_frame)
        if not clipped.is_empty:
            if isinstance(clipped, MultiPolygon):
                for sub in clipped.geoms:
                    if not sub.is_empty and sub.is_valid:
                        clipped_art.append(sub)
            elif isinstance(clipped, Polygon) and clipped.is_valid:
                clipped_art.append(clipped)

    # Union art polygons with frame border
    if clipped_art:
        art_union = ops.unary_union(clipped_art)
        panel_polygon = ops.unary_union([frame_border, art_union])
    else:
        # No art after clipping — just frame border
        panel_polygon = frame_border

    # Ensure result is within outer frame bounds (clip to outer)
    panel_polygon = panel_polygon.intersection(outer_frame)

    # If result is MultiPolygon, try to merge into single polygon
    if isinstance(panel_polygon, MultiPolygon):
        # Use buffer(0) to try to merge touching polygons
        panel_polygon = panel_polygon.buffer(0)
        if isinstance(panel_polygon, MultiPolygon):
            # Still multi — union them
            panel_polygon = ops.unary_union(list(panel_polygon.geoms))

    logger.info(
        f"Frame bezel applied: outer dims "
        f"{outer_max_x - outer_min_x:.1f}x{outer_max_y - outer_min_y:.1f} px, "
        f"border={border_px:.1f} px"
    )

    return panel_polygon


# ---------------------------------------------------------------------------
# Task 7: Floating Island Detection and Bridge Strap Generation
# ---------------------------------------------------------------------------


def detect_floating_islands(
    panel_polygon: Union[Polygon, MultiPolygon],
    frame_polygon: Polygon,
) -> list[dict[str, Any]]:
    """Identify interior polygons with no shared edge/vertex with the outer frame.

    A floating island is a disconnected component that does not touch the
    outer frame boundary. These would result in unsupported mid-air geometry
    during 3D printing.

    Args:
        panel_polygon: The complete panel polygon (may be MultiPolygon).
        frame_polygon: The outer frame polygon boundary.

    Returns:
        List of dicts with keys: 'polygon', 'centroid', 'area' for each island.
    """
    islands: list[dict[str, Any]] = []

    # Get the frame boundary as a line for intersection tests
    frame_boundary = frame_polygon.boundary

    # Decompose panel into individual polygons
    if isinstance(panel_polygon, MultiPolygon):
        components = list(panel_polygon.geoms)
    elif isinstance(panel_polygon, Polygon):
        components = [panel_polygon]
    else:
        # GeometryCollection or similar
        components = [g for g in panel_polygon.geoms if isinstance(g, Polygon)]

    for component in components:
        if component.is_empty:
            continue

        # Check if this component shares any boundary with the frame
        component_boundary = component.boundary
        shared = component_boundary.intersection(frame_boundary)

        if shared.is_empty:
            # No shared edge/vertex — this is a floating island
            centroid = component.centroid
            islands.append({
                "polygon": component,
                "centroid": (centroid.x, centroid.y),
                "area": component.area,
            })

    if islands:
        logger.info(
            f"Detected {len(islands)} floating island(s) in panel geometry"
        )
        for i, island in enumerate(islands):
            logger.debug(
                f"  Island {i}: area={island['area']:.2f}, "
                f"centroid=({island['centroid'][0]:.1f}, {island['centroid'][1]:.1f})"
            )
    else:
        logger.debug("No floating islands detected")

    return islands


def generate_bridge_strap(
    island: Polygon,
    frame: Polygon,
    all_polygons: list[Polygon],
    strap_width_mm: float,
) -> Optional[Polygon]:
    """Generate a bridge strap connecting an island to the nearest frame point.

    Uses the Nearest-N Frame Points algorithm: finds the 4 closest frame
    boundary points to the island, tries each as a connection target. If the
    first (closest) intersects another polygon, tries the next 3.

    Args:
        island: The floating island polygon.
        frame: The outer frame polygon.
        all_polygons: All polygons in the panel (for intersection checking).
        strap_width_mm: Width of the bridge strap in mm (already in geometry units).

    Returns:
        A Polygon representing the bridge strap, or None if all attempts fail.
    """
    frame_boundary = frame.boundary
    island_boundary = island.boundary

    # Find closest point on frame to island
    # Use nearest_points to get the closest pair
    from shapely.ops import nearest_points

    island_pt, frame_pt = nearest_points(island_boundary, frame_boundary)

    # Sample frame boundary points to find N closest to the island
    # We'll sample points along the frame boundary
    frame_length = frame_boundary.length
    num_samples = max(100, int(frame_length / 2))  # Sample every ~2 units

    frame_points = []
    for i in range(num_samples):
        frac = i / num_samples
        pt = frame_boundary.interpolate(frac, normalized=True)
        frame_points.append(pt)

    # Sort frame points by distance to island
    def dist_to_island(pt):
        return island_boundary.distance(pt)

    frame_points.sort(key=dist_to_island)

    # Take the 4 closest frame points (Nearest-N algorithm)
    candidates = frame_points[:4]

    # Build set of polygons to check intersection against
    # Exclude the island itself and the frame (strap must touch both)
    other_polygons = [
        p for p in all_polygons
        if not p.equals(island) and not p.equals(frame)
    ]

    half_width = strap_width_mm / 2.0

    for candidate_pt in candidates:
        # Find closest point on island to this frame point
        island_nearest, _ = nearest_points(island_boundary, candidate_pt)

        # Create rectangular strap geometry between island point and frame point
        strap = _create_strap_rectangle(
            island_nearest.x, island_nearest.y,
            candidate_pt.x, candidate_pt.y,
            half_width
        )

        if strap is None or strap.is_empty:
            continue

        # Check for intersection with other polygons
        intersects_other = False
        for other_poly in other_polygons:
            if strap.intersects(other_poly):
                # Check if it's more than just touching (not a trivial intersection)
                intersection = strap.intersection(other_poly)
                if intersection.area > 0.01:  # Small threshold for numerical noise
                    intersects_other = True
                    break

        if not intersects_other:
            logger.debug(
                f"Bridge strap generated: "
                f"({island_nearest.x:.1f},{island_nearest.y:.1f}) -> "
                f"({candidate_pt.x:.1f},{candidate_pt.y:.1f}), "
                f"width={strap_width_mm:.1f}"
            )
            return strap

    # All 4 candidates failed (first + 3 rerouting attempts)
    logger.warning(
        f"All bridge strap attempts failed for island at "
        f"centroid=({island.centroid.x:.1f},{island.centroid.y:.1f}) — "
        f"flagging for manual review"
    )
    return None


def _create_strap_rectangle(
    x1: float, y1: float, x2: float, y2: float, half_width: float
) -> Optional[Polygon]:
    """Create a rectangular strap polygon between two points.

    The rectangle is oriented along the line connecting (x1,y1) to (x2,y2)
    with the specified half-width perpendicular to that line.

    Args:
        x1, y1: Start point (island side).
        x2, y2: End point (frame side).
        half_width: Half the desired strap width.

    Returns:
        A Shapely Polygon, or None if the points are coincident.
    """
    dx = x2 - x1
    dy = y2 - y1
    length = (dx**2 + dy**2) ** 0.5

    if length < 1e-6:
        return None

    # Perpendicular unit vector
    perp_x = -dy / length * half_width
    perp_y = dx / length * half_width

    # Four corners of the rectangle
    coords = [
        (x1 + perp_x, y1 + perp_y),
        (x1 - perp_x, y1 - perp_y),
        (x2 - perp_x, y2 - perp_y),
        (x2 + perp_x, y2 + perp_y),
        (x1 + perp_x, y1 + perp_y),  # Close ring
    ]

    try:
        poly = Polygon(coords)
        if poly.is_valid:
            return poly
        return poly.buffer(0)
    except Exception:
        return None


def apply_island_decisions(
    panel_polygon: Union[Polygon, MultiPolygon],
    islands: list[dict[str, Any]],
    decisions: dict[int, str],
    strap_width_mm: float,
) -> Union[Polygon, MultiPolygon]:
    """Apply user decisions for each floating island.

    For each island, the user can choose:
    - "bridge": Apply a bridge strap connecting the island to the frame
    - "remove": Remove the island from the panel geometry
    - "manual": Flag for manual review (keep as-is, log warning)

    Args:
        panel_polygon: The current panel polygon (may be MultiPolygon).
        islands: List of island dicts from detect_floating_islands().
        decisions: Dict mapping island index to decision string
                   ("bridge", "remove", "manual").
        strap_width_mm: Bridge strap width in geometry units.

    Returns:
        Modified panel polygon with decisions applied.
    """
    if not islands:
        return panel_polygon

    # Get all component polygons for intersection checking
    if isinstance(panel_polygon, MultiPolygon):
        all_components = list(panel_polygon.geoms)
    else:
        all_components = [panel_polygon]

    # Determine frame polygon (largest component or the outer boundary)
    frame_polygon = max(all_components, key=lambda p: p.area)

    polygons_to_remove = []
    straps_to_add = []

    for idx, island_info in enumerate(islands):
        decision = decisions.get(idx, "bridge")  # Default to bridge
        island_poly = island_info["polygon"]

        if decision == "remove":
            polygons_to_remove.append(island_poly)
            logger.debug(
                f"Island {idx}: removing (area={island_info['area']:.2f})"
            )

        elif decision == "bridge":
            strap = generate_bridge_strap(
                island_poly, frame_polygon, all_components, strap_width_mm
            )
            if strap is not None:
                straps_to_add.append(strap)
                logger.debug(f"Island {idx}: bridge strap applied")
            else:
                logger.warning(
                    f"Island {idx}: bridge strap generation failed — "
                    f"flagging for manual review"
                )

        elif decision == "manual":
            logger.warning(
                f"Island {idx}: flagged for manual review "
                f"(centroid={island_info['centroid']}, area={island_info['area']:.2f})"
            )

    # Apply removals
    result = panel_polygon
    for poly_to_remove in polygons_to_remove:
        result = result.difference(poly_to_remove)

    # Apply bridge straps (union with panel)
    if straps_to_add:
        straps_union = ops.unary_union(straps_to_add)
        result = ops.unary_union([result, straps_union])

    # Clean up result
    if isinstance(result, GeometryCollection):
        # Extract only polygon-type geometries
        polys = [g for g in result.geoms if isinstance(g, (Polygon, MultiPolygon))]
        if polys:
            result = ops.unary_union(polys)
        else:
            result = Polygon()

    return result
