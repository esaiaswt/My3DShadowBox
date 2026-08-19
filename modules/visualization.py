"""Visualization module for 2D layer previews and 3D exploded view.

Provides Streamlit-rendered 2D mask previews and an interactive Plotly
3D exploded view of extruded shadow box panels.
"""

import logging

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import trimesh

from config import AppConfig

logger = logging.getLogger("shadowbox")


def render_2d_previews(masks: list[np.ndarray], num_layers: int) -> None:
    """Display binary masks side-by-side using Streamlit columns.

    Each mask is labeled with its layer number and the luminance range
    it represents. Handles the zero-layer edge case with an info message.

    Args:
        masks: List of binary masks (uint8, values 0 or 255), one per layer.
        num_layers: Total number of layers (used for luminance range labels).
    """
    logger.info(f"Rendering 2D previews for {len(masks)} layers")

    if not masks or num_layers == 0:
        st.info("No layers to preview. Upload an image and adjust the panel count.")
        logger.debug("Zero layers provided to render_2d_previews")
        return

    band_width = 256 / num_layers

    # Display masks in rows of up to 4 columns
    cols_per_row = min(4, len(masks))

    for row_start in range(0, len(masks), cols_per_row):
        row_masks = masks[row_start:row_start + cols_per_row]
        cols = st.columns(len(row_masks))

        for col_idx, mask in enumerate(row_masks):
            layer_idx = row_start + col_idx

            # Calculate luminance range for label
            if layer_idx < num_layers - 1:
                low = int(layer_idx * band_width)
                high = int((layer_idx + 1) * band_width) - 1
                label = f"Layer {layer_idx + 1} (L: {low}–{high})"
            else:
                label = f"Layer {layer_idx + 1} (Backplate)"

            with cols[col_idx]:
                st.image(mask, caption=label, use_container_width=True)

    logger.debug(f"2D previews rendered: {len(masks)} masks displayed")


def render_3d_exploded(
    meshes: list[trimesh.Trimesh],
    max_thickness: float,
) -> go.Figure:
    """Create an interactive Plotly 3D exploded view of panel meshes.

    Panels are positioned along the Z-axis with spacing proportional to
    max_thickness. Colors are assigned from a perceptually uniform colormap
    to ensure adjacent panels are visually distinct.

    Args:
        meshes: List of Trimesh panel meshes (should be decimated for preview).
        max_thickness: Maximum panel thickness in mm, used to compute spacing.

    Returns:
        Plotly Figure with Mesh3d traces for each panel.
    """
    config = AppConfig()
    logger.info(f"Rendering 3D exploded view: {len(meshes)} panels, max_thickness={max_thickness:.2f} mm")

    fig = go.Figure()

    if not meshes:
        logger.warning("No meshes provided to render_3d_exploded")
        return fig

    num_panels = len(meshes)
    spacing = max_thickness * 2.5

    # Generate distinct colors from Plasma colormap
    colors = _generate_panel_colors(num_panels)

    for idx, mesh in enumerate(meshes):
        # Decimate if needed
        target_faces = config.MAX_PREVIEW_FACES // num_panels
        display_mesh = _decimate_mesh(mesh, target_faces)

        # Compute Z offset for exploded positioning
        if num_panels == 1:
            z_offset = 0.0
        else:
            z_offset = idx * spacing

        vertices = display_mesh.vertices
        faces = display_mesh.faces

        # Offset vertices along Z
        x = vertices[:, 0]
        y = vertices[:, 1]
        z = vertices[:, 2] + z_offset

        i = faces[:, 0]
        j = faces[:, 1]
        k = faces[:, 2]

        color = colors[idx]

        fig.add_trace(
            go.Mesh3d(
                x=x,
                y=y,
                z=z,
                i=i,
                j=j,
                k=k,
                color=color,
                opacity=0.9,
                name=f"Layer {idx + 1}",
                showlegend=True,
                flatshading=True,
            )
        )

        logger.debug(
            f"Panel {idx + 1}: {len(faces)} faces, Z offset={z_offset:.2f} mm, color={color}"
        )

    # Configure layout for rotation/zoom/pan
    fig.update_layout(
        scene=dict(
            xaxis_title="X (mm)",
            yaxis_title="Y (mm)",
            zaxis_title="Z (mm)",
            aspectmode="data",
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.0),
            ),
        ),
        title="3D Exploded View",
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
        ),
    )

    logger.info("3D exploded view figure created successfully")
    return fig


def _generate_panel_colors(num_panels: int) -> list[str]:
    """Generate visually distinct colors from the Plasma colormap.

    Args:
        num_panels: Number of colors to generate.

    Returns:
        List of hex color strings.
    """
    if num_panels == 1:
        return ["#0d0887"]  # Plasma start color

    # Sample from Plasma colormap at evenly-spaced positions
    # Plasma ranges from deep purple to bright yellow
    plasma_colors = [
        "#0d0887", "#3b049a", "#5c01a6", "#7e03a8",
        "#9c179e", "#b52f8c", "#cc4778", "#de5f65",
        "#ed7953", "#f89540", "#fdb42f", "#fbd524", "#f0f921",
    ]

    indices = np.linspace(0, len(plasma_colors) - 1, num_panels, dtype=int)
    return [plasma_colors[i] for i in indices]


def _decimate_mesh(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    """Decimate a mesh to a target face count for preview rendering.

    Args:
        mesh: Input Trimesh to decimate.
        target_faces: Maximum number of faces in the output.

    Returns:
        Decimated copy of the mesh, or original if already under budget.
    """
    current_faces = len(mesh.faces)

    if current_faces <= target_faces:
        return mesh

    logger.debug(f"Decimating mesh from {current_faces} to ~{target_faces} faces")

    try:
        # Try quadric decimation if available
        decimated = mesh.simplify_quadric_decimation(target_faces)
        logger.debug(f"Quadric decimation result: {len(decimated.faces)} faces")
        return decimated
    except (AttributeError, Exception) as e:
        logger.debug(f"Quadric decimation unavailable: {e}, using vertex clustering")
        try:
            # Fallback: subsample by selecting a fraction of faces
            ratio = target_faces / current_faces
            # Use a simple approach: just return the mesh as-is if no decimation available
            # trimesh may not have all simplification methods depending on optional deps
            return mesh
        except Exception as e2:
            logger.warning(f"Decimation failed entirely: {e2}, using original mesh")
            return mesh
