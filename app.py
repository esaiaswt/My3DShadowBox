"""3D Shadow Box Maker — Streamlit Application Entry Point.

Converts 2D images into multi-layer 3D-printable shadow box panels
with a parametric enclosure. Orchestrates the full processing pipeline
from upload through export.
"""

import os
import time

import numpy as np
import streamlit as st
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon

from config import AppConfig
from modules.logger_config import setup_logging
from modules.image_processor import validate_and_load, preprocess, posterize
from modules.slicing_engine import slice_layers
from modules.geometry_pipeline import (
    extract_contours,
    apply_frame_bezel,
    compute_panel_dimensions,
    detect_floating_islands,
    apply_island_decisions,
)
from modules.mesh_engine import extrude_panel
from modules.enclosure_generator import generate_enclosure
from modules.visualization import render_2d_previews, render_3d_exploded
from modules.export_manager import generate_zip
from modules.shutdown import shutdown_app

# ---------------------------------------------------------------------------
# Configuration and Logging
# ---------------------------------------------------------------------------

logger = setup_logging()
CONFIG = AppConfig()

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="3D Shadow Box Maker",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------


def _init_session_state():
    """Initialize all session state keys with defaults if not already set."""
    defaults = {
        "uploaded_image": None,
        "original_filename": "",
        "luminance_map": None,
        "layer_masks": None,
        "panel_geometries": None,
        "panel_meshes": None,
        "enclosure_mesh": None,
        "lid_mesh": None,
        "floating_islands": {},
        # Dimension swap mode
        "dimension_mode": "width",  # "width" or "height"
        "panel_width_mm": CONFIG.DEFAULT_PANEL_WIDTH_MM,
        "panel_height_mm": None,
        # Track last export
        "zip_bytes": None,
        "zip_filename": "",
    }
    for key, default in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default


_init_session_state()

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("3D Shadow Box Maker")

    # --- Image Settings ---
    st.subheader("Image Settings")
    depth_mode = st.radio(
        "Depth Inversion",
        options=["Dark = Foreground", "Light = Foreground"],
        index=0,
        help="Dark=Foreground treats darker pixels as nearer layers (standard silhouette). "
        "Light=Foreground treats brighter pixels as nearer layers (lithophane/glow).",
    )
    invert = depth_mode == "Light = Foreground"

    # --- Slicing ---
    st.subheader("Slicing")
    num_layers = st.slider(
        "Panel Count",
        min_value=CONFIG.MIN_LAYERS,
        max_value=CONFIG.MAX_LAYERS,
        value=CONFIG.DEFAULT_LAYERS,
        step=1,
        help="Number of depth layers (3-8). Last layer is always a solid backplate.",
    )

    # --- Panel Geometry ---
    st.subheader("Panel Geometry")

    advanced_thickness = st.toggle("Advanced Thickness (per-layer)", value=False)

    if advanced_thickness:
        thicknesses = []
        for i in range(num_layers):
            t = st.slider(
                f"Layer {i + 1} Thickness (mm)",
                min_value=CONFIG.MIN_THICKNESS_MM,
                max_value=CONFIG.MAX_THICKNESS_MM,
                value=CONFIG.DEFAULT_THICKNESS_MM,
                step=CONFIG.THICKNESS_STEP_MM,
                key=f"thickness_layer_{i}",
            )
            thicknesses.append(t)
    else:
        uniform_thickness = st.slider(
            "Uniform Thickness (mm)",
            min_value=CONFIG.MIN_THICKNESS_MM,
            max_value=CONFIG.MAX_THICKNESS_MM,
            value=CONFIG.DEFAULT_THICKNESS_MM,
            step=CONFIG.THICKNESS_STEP_MM,
        )
        thicknesses = [uniform_thickness] * num_layers

    border_width_mm = st.slider(
        "Border Width (mm)",
        min_value=CONFIG.MIN_BORDER_MM,
        max_value=CONFIG.MAX_BORDER_MM,
        value=CONFIG.DEFAULT_BORDER_MM,
        step=CONFIG.BORDER_STEP_MM,
    )

    strap_width_mm = st.slider(
        "Bridge Strap Width (mm)",
        min_value=CONFIG.MIN_STRAP_WIDTH_MM,
        max_value=CONFIG.MAX_STRAP_WIDTH_MM,
        value=CONFIG.DEFAULT_STRAP_WIDTH_MM,
        step=0.1,
    )

    # --- Enclosure ---
    st.subheader("Enclosure")

    # Dimension input with swap
    col_dim, col_swap = st.columns([3, 1])
    with col_dim:
        if st.session_state["dimension_mode"] == "width":
            panel_width_input = st.number_input(
                "Panel Width (mm)",
                min_value=CONFIG.MIN_PANEL_DIM_MM,
                max_value=CONFIG.MAX_PANEL_DIM_MM,
                value=st.session_state["panel_width_mm"],
                step=1.0,
            )
            st.session_state["panel_width_mm"] = panel_width_input
            # Display height (read-only) if image is loaded
            if st.session_state["panel_height_mm"] is not None:
                st.text(f"Panel Height: {st.session_state['panel_height_mm']:.1f} mm")
            else:
                st.text("Panel Height: (upload image)")
        else:
            # Height mode
            panel_height_input = st.number_input(
                "Panel Height (mm)",
                min_value=CONFIG.MIN_PANEL_DIM_MM,
                max_value=CONFIG.MAX_PANEL_DIM_MM,
                value=st.session_state.get("panel_height_mm", CONFIG.DEFAULT_PANEL_WIDTH_MM) or CONFIG.DEFAULT_PANEL_WIDTH_MM,
                step=1.0,
            )
            # Compute width from aspect ratio
            if st.session_state["uploaded_image"] is not None:
                img = st.session_state["uploaded_image"]
                aspect = img.shape[1] / img.shape[0]  # width / height
                computed_width = panel_height_input * aspect
                st.session_state["panel_width_mm"] = computed_width
                st.session_state["panel_height_mm"] = panel_height_input
                st.text(f"Panel Width: {computed_width:.1f} mm")
            else:
                st.text("Panel Width: (upload image)")

    with col_swap:
        st.write("")  # Spacer
        st.write("")  # Spacer
        if st.button("Swap", help="Switch between width and height input mode"):
            if st.session_state["dimension_mode"] == "width":
                st.session_state["dimension_mode"] = "height"
            else:
                st.session_state["dimension_mode"] = "width"
            st.rerun()

    layer_spacing = st.slider(
        "Air Gap / Layer Spacing (mm)",
        min_value=CONFIG.MIN_SPACING_MM,
        max_value=CONFIG.MAX_SPACING_MM,
        value=CONFIG.DEFAULT_SPACING_MM,
        step=CONFIG.SPACING_STEP_MM,
    )

    bezel_depth = st.slider(
        "Front Bezel Depth (mm)",
        min_value=CONFIG.MIN_BEZEL_MM,
        max_value=CONFIG.MAX_BEZEL_MM,
        value=CONFIG.DEFAULT_BEZEL_MM,
        step=CONFIG.BEZEL_STEP_MM,
    )

    advanced_tolerance = st.toggle("Advanced Tolerance Range", value=False)
    if advanced_tolerance:
        st.warning("Extreme tolerance values may produce unusable prints.")
        slot_tolerance = st.slider(
            "Slot Tolerance (mm)",
            min_value=CONFIG.MIN_TOLERANCE_ADV_MM,
            max_value=CONFIG.MAX_TOLERANCE_ADV_MM,
            value=CONFIG.DEFAULT_TOLERANCE_MM,
            step=CONFIG.TOLERANCE_STEP_MM,
        )
    else:
        slot_tolerance = st.slider(
            "Slot Tolerance (mm)",
            min_value=CONFIG.MIN_TOLERANCE_STD_MM,
            max_value=CONFIG.MAX_TOLERANCE_STD_MM,
            value=CONFIG.DEFAULT_TOLERANCE_MM,
            step=CONFIG.TOLERANCE_STEP_MM,
        )

    led_enabled = st.checkbox("LED Channel", value=False, help="Include rear 10mm LED channel with cable cutout.")

    # --- Actions ---
    st.subheader("Actions")
    if st.button("Shutdown App", type="secondary"):
        shutdown_app()


# ---------------------------------------------------------------------------
# Main Area
# ---------------------------------------------------------------------------

st.title("3D Shadow Box Maker")

# --- Image Upload ---
uploaded_file = st.file_uploader(
    "Upload an image (PNG, JPG, WEBP, max 20 MB)",
    type=["png", "jpg", "jpeg", "webp"],
    help="Upload a silhouette, illustration, or photo to convert into a 3D shadow box.",
)

# ---------------------------------------------------------------------------
# Pipeline Stage 1: Upload and Validate
# ---------------------------------------------------------------------------

if uploaded_file is not None:
    # Check if this is a new file (different name or different size)
    new_filename = os.path.splitext(uploaded_file.name)[0]
    if (
        st.session_state["original_filename"] != new_filename
        or st.session_state["uploaded_image"] is None
    ):
        logger.info(f"Pipeline: new image upload detected — '{uploaded_file.name}'")
        with st.spinner("Validating image..."):
            image, error_msg = validate_and_load(uploaded_file)

        if error_msg:
            st.error(error_msg)
            logger.error(f"Upload validation failed: {error_msg}")
        else:
            st.session_state["uploaded_image"] = image
            st.session_state["original_filename"] = new_filename
            # Invalidate downstream state
            st.session_state["luminance_map"] = None
            st.session_state["layer_masks"] = None
            st.session_state["panel_geometries"] = None
            st.session_state["panel_meshes"] = None
            st.session_state["enclosure_mesh"] = None
            st.session_state["lid_mesh"] = None
            st.session_state["floating_islands"] = {}
            st.session_state["zip_bytes"] = None
            logger.info(
                f"Image stored in session: shape={image.shape}, "
                f"filename='{new_filename}'"
            )

# ---------------------------------------------------------------------------
# Pipeline Stage 2: Preprocessing
# ---------------------------------------------------------------------------

if st.session_state["uploaded_image"] is not None:
    image = st.session_state["uploaded_image"]

    # Display the uploaded image in a small column
    col_img, col_info = st.columns([1, 2])
    with col_img:
        st.image(image, caption="Uploaded Image", use_container_width=True)
    with col_info:
        st.write(f"**Dimensions:** {image.shape[1]} x {image.shape[0]} px")
        st.write(f"**File:** {st.session_state['original_filename']}")

    # Preprocess if not already done
    if st.session_state["luminance_map"] is None:
        logger.info("Pipeline: preprocessing image (bilateral filter + grayscale)")
        try:
            luminance_map = preprocess(image)
            st.session_state["luminance_map"] = luminance_map
            logger.info(f"Luminance map generated: shape={luminance_map.shape}")
        except Exception as e:
            st.error(f"Preprocessing failed: {e}")
            logger.error(f"Preprocessing error: {e}", exc_info=True)

    # Compute panel dimensions from image aspect ratio
    if st.session_state["luminance_map"] is not None:
        lum = st.session_state["luminance_map"]
        img_h, img_w = lum.shape

        if st.session_state["dimension_mode"] == "width":
            panel_w = st.session_state["panel_width_mm"]
            pixel_scale = panel_w / img_w
            panel_h = img_h * pixel_scale
            st.session_state["panel_height_mm"] = round(panel_h, 1)
        else:
            # Height mode: panel_height_mm is set directly, compute width
            panel_h = st.session_state.get("panel_height_mm") or CONFIG.DEFAULT_PANEL_WIDTH_MM
            pixel_scale = panel_h / img_h
            panel_w = img_w * pixel_scale
            st.session_state["panel_width_mm"] = round(panel_w, 1)

# ---------------------------------------------------------------------------
# Pipeline Stage 3: Slicing
# ---------------------------------------------------------------------------

if st.session_state["luminance_map"] is not None:
    luminance_map = st.session_state["luminance_map"]

    try:
        # Posterize the luminance map to N discrete levels for cleaner geometry
        posterized = posterize(luminance_map, num_layers)
        masks = slice_layers(posterized, num_layers, invert)
        st.session_state["layer_masks"] = masks
        logger.debug(f"Slicing complete: {len(masks)} masks generated")
    except Exception as e:
        st.error(f"Slicing failed: {e}")
        logger.error(f"Slicing error: {e}", exc_info=True)

# ---------------------------------------------------------------------------
# Pipeline Stage 4: 2D Preview
# ---------------------------------------------------------------------------

if st.session_state["layer_masks"] is not None:
    st.subheader("2D Layer Previews")
    render_2d_previews(st.session_state["layer_masks"], num_layers)

# ---------------------------------------------------------------------------
# Pipeline Stage 5: Geometry Construction (Contours + Frame + Islands)
# ---------------------------------------------------------------------------

if st.session_state["layer_masks"] is not None and st.session_state["luminance_map"] is not None:
    masks = st.session_state["layer_masks"]
    lum = st.session_state["luminance_map"]
    img_h, img_w = lum.shape

    # Compute pixel_scale
    if st.session_state["dimension_mode"] == "width":
        panel_w = st.session_state["panel_width_mm"]
        pixel_scale = panel_w / img_w
    else:
        panel_h = st.session_state["panel_height_mm"] or CONFIG.DEFAULT_PANEL_WIDTH_MM
        pixel_scale = panel_h / img_h
        panel_w = img_w * pixel_scale

    # Build geometries with progress bar
    needs_geometry_rebuild = st.session_state["panel_geometries"] is None

    if needs_geometry_rebuild:
        st.subheader("Building Geometry...")
        progress_bar = st.progress(0)
        status_text = st.empty()

        panel_geometries = []
        all_islands = {}

        try:
            for idx, mask in enumerate(masks):
                status_text.text(f"Extracting contours: panel {idx + 1} of {num_layers}")
                progress_bar.progress((idx) / num_layers)

                # Extract contours
                polygons = extract_contours(mask)

                # Handle empty geometry
                if isinstance(polygons, GeometryCollection) and polygons.is_empty:
                    # No art for this layer — solid frame only
                    polygons_list = []
                else:
                    polygons_list = list(polygons) if not isinstance(polygons, list) else polygons

                # Apply frame bezel
                panel_polygon = apply_frame_bezel(
                    polygons_list, border_width_mm, panel_w, pixel_scale
                )

                # Detect floating islands
                # The frame is the outer bounding box
                from shapely.geometry import box as shapely_box

                outer_bounds = panel_polygon.bounds if hasattr(panel_polygon, "bounds") else (0, 0, 1, 1)
                frame_poly = shapely_box(*outer_bounds)

                if isinstance(panel_polygon, (Polygon, MultiPolygon)):
                    islands = detect_floating_islands(panel_polygon, frame_poly)
                else:
                    islands = []

                if islands:
                    all_islands[idx] = islands

                panel_geometries.append(panel_polygon)

                progress_bar.progress((idx + 1) / num_layers)

            status_text.text("Geometry construction complete.")
            time.sleep(0.3)
            progress_bar.empty()
            status_text.empty()

            st.session_state["panel_geometries"] = panel_geometries
            st.session_state["floating_islands"] = all_islands
            logger.info(f"Geometry built for {len(panel_geometries)} panels")

        except Exception as e:
            st.error(f"Geometry construction failed: {e}")
            logger.error(f"Geometry pipeline error: {e}", exc_info=True)
            progress_bar.empty()
            status_text.empty()

# ---------------------------------------------------------------------------
# Pipeline Stage 5b: Floating Island UI
# ---------------------------------------------------------------------------

if st.session_state["floating_islands"]:
    islands_data = st.session_state["floating_islands"]

    st.subheader("Floating Islands Detected")
    st.write(
        "Some layers contain disconnected shapes that need support. "
        "Choose how to handle each island:"
    )

    decisions = {}
    for layer_idx, islands in islands_data.items():
        st.write(f"**Layer {layer_idx + 1}** — {len(islands)} island(s)")
        for i, island_info in enumerate(islands):
            col1, col2 = st.columns([2, 1])
            with col1:
                st.text(
                    f"  Island {i + 1}: area={island_info['area']:.1f} px, "
                    f"centroid=({island_info['centroid'][0]:.0f}, {island_info['centroid'][1]:.0f})"
                )
            with col2:
                choice = st.selectbox(
                    f"Action",
                    options=["Bridge Strap", "Remove", "Manual Review"],
                    index=0,
                    key=f"island_{layer_idx}_{i}",
                    label_visibility="collapsed",
                )
                if layer_idx not in decisions:
                    decisions[layer_idx] = {}
                decisions[layer_idx][i] = choice.lower().replace(" ", "_").replace("bridge_strap", "bridge").replace("manual_review", "manual")

    # Apply island decisions
    if st.button("Apply Island Decisions"):
        panel_geometries = st.session_state["panel_geometries"]
        for layer_idx, island_decisions in decisions.items():
            islands = islands_data[layer_idx]
            # Convert decision strings
            decision_map = {}
            for i, dec in island_decisions.items():
                decision_map[i] = dec

            panel_geometries[layer_idx] = apply_island_decisions(
                panel_geometries[layer_idx],
                islands,
                decision_map,
                strap_width_mm,
            )

        st.session_state["panel_geometries"] = panel_geometries
        st.session_state["floating_islands"] = {}
        # Invalidate downstream
        st.session_state["panel_meshes"] = None
        st.session_state["enclosure_mesh"] = None
        st.session_state["lid_mesh"] = None
        st.session_state["zip_bytes"] = None
        logger.info("Island decisions applied, downstream invalidated")
        st.rerun()

# ---------------------------------------------------------------------------
# Pipeline Stage 6: Mesh Extrusion
# ---------------------------------------------------------------------------

if st.session_state["panel_geometries"] is not None and st.session_state["panel_meshes"] is None:
    panel_geometries = st.session_state["panel_geometries"]

    st.subheader("Extruding Meshes...")
    progress_bar = st.progress(0)
    status_text = st.empty()

    panel_meshes = []
    try:
        for idx, geom in enumerate(panel_geometries):
            status_text.text(f"Extruding mesh: panel {idx + 1} of {num_layers}")
            progress_bar.progress(idx / num_layers)

            thickness = thicknesses[idx] if idx < len(thicknesses) else thicknesses[-1]
            mesh = extrude_panel(geom, thickness)
            panel_meshes.append(mesh)

            progress_bar.progress((idx + 1) / num_layers)

        status_text.text("Mesh extrusion complete.")
        time.sleep(0.3)
        progress_bar.empty()
        status_text.empty()

        st.session_state["panel_meshes"] = panel_meshes
        logger.info(f"Mesh extrusion complete: {len(panel_meshes)} panels")

    except Exception as e:
        st.error(f"Mesh extrusion failed: {e}")
        logger.error(f"Mesh extrusion error: {e}", exc_info=True)
        progress_bar.empty()
        status_text.empty()

# ---------------------------------------------------------------------------
# Pipeline Stage 7: Enclosure Generation
# ---------------------------------------------------------------------------

if st.session_state["panel_meshes"] is not None and st.session_state["enclosure_mesh"] is None:
    # Compute panel dimensions for enclosure
    if st.session_state["luminance_map"] is not None:
        lum = st.session_state["luminance_map"]
        img_h, img_w = lum.shape

        if st.session_state["dimension_mode"] == "width":
            panel_w = st.session_state["panel_width_mm"]
            pixel_scale = panel_w / img_w
            panel_h = img_h * pixel_scale
        else:
            panel_h = st.session_state["panel_height_mm"] or CONFIG.DEFAULT_PANEL_WIDTH_MM
            pixel_scale = panel_h / img_h
            panel_w = img_w * pixel_scale

        total_w, total_h, _ = compute_panel_dimensions(
            img_w, img_h, panel_w, border_width_mm
        )

        try:
            logger.info("Pipeline: generating enclosure")
            housing, lid = generate_enclosure(
                panel_width_mm=total_w,
                panel_height_mm=total_h,
                thicknesses=thicknesses,
                slot_tolerance=slot_tolerance,
                layer_spacing=layer_spacing,
                wall_thickness=CONFIG.WALL_THICKNESS_MM,
                front_lip=bezel_depth,
                back_wall=CONFIG.DEFAULT_BACK_WALL_MM,
                led_enabled=led_enabled,
                led_channel_depth=CONFIG.LED_CHANNEL_DEPTH_MM,
            )
            st.session_state["enclosure_mesh"] = housing
            st.session_state["lid_mesh"] = lid
            logger.info("Enclosure generation complete")
        except Exception as e:
            st.error(f"Enclosure generation failed: {e}")
            logger.error(f"Enclosure generation error: {e}", exc_info=True)

# ---------------------------------------------------------------------------
# Pipeline Stage 8: 3D Visualization
# ---------------------------------------------------------------------------

if st.session_state["panel_meshes"] is not None:
    st.subheader("3D Exploded View")
    try:
        max_thickness = max(thicknesses)
        fig = render_3d_exploded(st.session_state["panel_meshes"], max_thickness)
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"3D visualization failed: {e}")
        logger.error(f"Visualization error: {e}", exc_info=True)

# ---------------------------------------------------------------------------
# Pipeline Stage 9: Export
# ---------------------------------------------------------------------------

if (
    st.session_state["panel_meshes"] is not None
    and st.session_state["enclosure_mesh"] is not None
    and st.session_state["lid_mesh"] is not None
):
    st.subheader("Export")

    if st.button("Generate ZIP Export", type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()

        def export_progress(current, total, message):
            progress_bar.progress(current / total)
            status_text.text(f"Archiving: file {current} of {total} — {message}")

        try:
            logger.info("Pipeline: starting ZIP export")
            zip_bytes, zip_filename = generate_zip(
                panel_meshes=st.session_state["panel_meshes"],
                enclosure_mesh=st.session_state["enclosure_mesh"],
                lid_mesh=st.session_state["lid_mesh"],
                thicknesses=thicknesses,
                original_filename=st.session_state["original_filename"],
                progress_callback=export_progress,
            )
            st.session_state["zip_bytes"] = zip_bytes
            st.session_state["zip_filename"] = zip_filename
            status_text.text("Export complete!")
            time.sleep(0.5)
            progress_bar.empty()
            status_text.empty()
            logger.info(f"ZIP export complete: {zip_filename} ({len(zip_bytes):,} bytes)")
        except Exception as e:
            st.error(f"Export failed: {e}")
            logger.error(f"Export error: {e}", exc_info=True)
            progress_bar.empty()
            status_text.empty()

    # Show download button if ZIP is ready
    if st.session_state["zip_bytes"] is not None:
        st.download_button(
            label="Download Shadow Box ZIP",
            data=st.session_state["zip_bytes"],
            file_name=st.session_state.get("zip_filename", "shadowbox_export.zip"),
            mime="application/zip",
            type="primary",
        )

# ---------------------------------------------------------------------------
# Empty State
# ---------------------------------------------------------------------------

if st.session_state["uploaded_image"] is None:
    st.info(
        "Upload an image to get started. The app will process it through the shadow box "
        "pipeline: slicing, geometry construction, mesh extrusion, and enclosure generation."
    )
