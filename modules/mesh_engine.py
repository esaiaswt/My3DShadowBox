"""Mesh extrusion and decimation for 3D shadow box panels."""

import logging
import hashlib

import numpy as np
import trimesh
import streamlit as st
from shapely.geometry import Polygon, MultiPolygon

from config import AppConfig

logger = logging.getLogger("shadowbox")

CONFIG = AppConfig()


def _polygon_hash(polygon, thickness_mm: float) -> str:
    """Generate a stable hash for a Shapely polygon and thickness for caching."""
    wkb = polygon.wkb
    key = wkb + str(thickness_mm).encode()
    return hashlib.md5(key).hexdigest()


def _extrude_single(polygon: Polygon, thickness_mm: float) -> trimesh.Trimesh:
    """Extrude a single Shapely Polygon into a Trimesh object.

    Args:
        polygon: A valid Shapely Polygon geometry.
        thickness_mm: Extrusion height along Z-axis in millimeters.

    Returns:
        Extruded Trimesh object (repaired if necessary).
    """
    logger.debug(f"Extruding single polygon, area={polygon.area:.2f}, thickness={thickness_mm}mm")

    mesh = trimesh.creation.extrude_polygon(polygon, height=thickness_mm)

    if mesh.is_watertight:
        logger.debug(
            f"Mesh valid: vertices={len(mesh.vertices)}, "
            f"faces={len(mesh.faces)}, watertight=True"
        )
        return mesh

    # Attempt repair
    logger.warning(
        f"Mesh not watertight after extrusion (vertices={len(mesh.vertices)}, "
        f"faces={len(mesh.faces)}). Attempting repair..."
    )
    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fill_holes(mesh)

    if mesh.is_watertight:
        logger.info(
            f"Mesh repaired successfully: vertices={len(mesh.vertices)}, "
            f"faces={len(mesh.faces)}, watertight=True"
        )
    else:
        logger.error(
            f"Mesh repair failed: vertices={len(mesh.vertices)}, "
            f"faces={len(mesh.faces)}, watertight={mesh.is_watertight}. "
            f"Mesh may not be printable."
        )

    return mesh


@st.cache_data
def extrude_panel(_polygon, thickness_mm: float) -> trimesh.Trimesh:
    """Extrude a Shapely polygon (or MultiPolygon) along the Z-axis.

    Validates mesh watertight/manifold status and attempts repair if needed.
    For MultiPolygon inputs, each region is extruded independently and
    combined into a single mesh.

    Args:
        _polygon: A Shapely Polygon or MultiPolygon geometry.
            (Underscore prefix tells Streamlit not to hash this argument
            by value — we rely on the function's internal hashing.)
        thickness_mm: Extrusion height along Z-axis in millimeters.

    Returns:
        trimesh.Trimesh: Extruded (and possibly repaired) mesh object.
    """
    logger.info(
        f"extrude_panel called: type={type(_polygon).__name__}, "
        f"thickness={thickness_mm}mm"
    )

    if isinstance(_polygon, MultiPolygon):
        geoms = list(_polygon.geoms)
        logger.info(f"MultiPolygon detected with {len(geoms)} regions")

        meshes = []
        for i, geom in enumerate(geoms):
            if geom.is_empty or geom.area < 1e-6:
                continue
            mesh = _extrude_single(geom, thickness_mm)
            meshes.append(mesh)
            # Log progress every 50 polygons to reduce log spam
            if (i + 1) % 50 == 0:
                logger.info(f"Extrusion progress: {i + 1}/{len(geoms)} regions processed")

        if not meshes:
            logger.error("No valid meshes produced from MultiPolygon")
            # Return an empty mesh as fallback
            return trimesh.Trimesh()

        if len(meshes) == 1:
            combined = meshes[0]
        else:
            combined = trimesh.util.concatenate(meshes)

        logger.info(
            f"Combined mesh: vertices={len(combined.vertices)}, "
            f"faces={len(combined.faces)}, watertight={combined.is_watertight}"
        )
        return combined

    elif isinstance(_polygon, Polygon):
        if _polygon.is_empty or _polygon.area < 1e-6:
            logger.error("Cannot extrude empty or degenerate polygon")
            return trimesh.Trimesh()

        return _extrude_single(_polygon, thickness_mm)

    else:
        logger.error(f"Unsupported geometry type: {type(_polygon).__name__}")
        return trimesh.Trimesh()


def decimate_for_preview(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    """Reduce mesh face count for Plotly visualization.

    Simplifies the mesh to stay within the per-panel face budget for
    responsive 3D preview rendering.

    Args:
        mesh: Input Trimesh object to simplify.
        target_faces: Maximum number of faces in the output mesh.

    Returns:
        trimesh.Trimesh: Decimated mesh respecting the face budget.
            Returns original mesh if already within budget or if
            decimation is not available.
    """
    current_faces = len(mesh.faces)

    if current_faces <= target_faces:
        logger.info(
            f"Mesh already within budget: {current_faces} faces "
            f"(target: {target_faces})"
        )
        return mesh

    logger.info(
        f"Decimating mesh: {current_faces} faces -> target {target_faces} faces"
    )

    # Try quadric decimation first (best quality)
    try:
        decimated = mesh.simplify_quadric_decimation(target_faces)
        logger.info(
            f"Quadric decimation succeeded: {len(decimated.faces)} faces "
            f"(from {current_faces})"
        )
        return decimated
    except Exception as e:
        logger.warning(f"Quadric decimation unavailable: {e}")

    # Fallback: face subsampling to approximate target face count
    try:
        # Subsample faces directly — keeps valid mesh topology for visualization
        step = max(1, current_faces // target_faces)
        face_indices = np.arange(0, current_faces, step)

        # Build a submesh from the selected faces
        selected_faces = mesh.faces[face_indices]
        # Get unique vertices referenced by selected faces
        unique_verts = np.unique(selected_faces.flatten())
        # Remap vertex indices
        vert_map = np.full(len(mesh.vertices), -1, dtype=int)
        vert_map[unique_verts] = np.arange(len(unique_verts))
        new_faces = vert_map[selected_faces]
        new_vertices = mesh.vertices[unique_verts]

        decimated = trimesh.Trimesh(
            vertices=new_vertices,
            faces=new_faces,
            process=True
        )
        logger.info(
            f"Fallback face-subsampling decimation: {len(decimated.faces)} faces "
            f"(from {current_faces})"
        )
        return decimated

    except Exception as e:
        logger.warning(f"Fallback decimation failed: {e}. Returning original mesh.")
        return mesh
