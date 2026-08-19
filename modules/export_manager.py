"""Export manager module for ZIP packaging of shadow box STL files.

Handles serialization of meshes to STL format, generation of print/assembly
instructions, and ZIP packaging with progress reporting.
"""

import io
import logging
import zipfile
from datetime import datetime
from typing import Callable

import trimesh

logger = logging.getLogger("shadowbox")


def generate_zip(
    panel_meshes: list[trimesh.Trimesh],
    enclosure_mesh: trimesh.Trimesh,
    lid_mesh: trimesh.Trimesh,
    thicknesses: list[float],
    original_filename: str,
    progress_callback: Callable[[int, int, str], None],
) -> tuple[bytes, str]:
    """Package all meshes and instructions into a ZIP archive.

    Creates an in-memory ZIP containing STL files for each panel, the
    enclosure housing, the lid, and a README_3DPRINT.txt with print
    settings and assembly instructions.

    Args:
        panel_meshes: List of Trimesh objects for each panel layer.
        enclosure_mesh: Trimesh for the main housing.
        lid_mesh: Trimesh for the slide-in top lid.
        thicknesses: List of thickness values (mm) per panel layer.
        original_filename: Source image filename (without extension).
        progress_callback: Callable(current_step, total_steps, message)
            invoked after each file is added to the ZIP.

    Returns:
        Tuple of (zip_bytes, zip_filename) where zip_bytes is the
        complete ZIP archive and zip_filename is the suggested name.
    """
    num_panels = len(panel_meshes)
    # Total files: panels + enclosure + lid + readme
    total_files = num_panels + 3
    current_step = 0

    logger.info(
        f"Starting ZIP export: {num_panels} panels, "
        f"filename='{original_filename}'"
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_filename = f"shadowbox_{original_filename}_{timestamp}.zip"

    buffer = io.BytesIO()

    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        # Add panel STL files
        for idx, mesh in enumerate(panel_meshes):
            layer_num = idx + 1
            if idx == 0:
                stl_name = f"layer_{layer_num:02d}_front.stl"
            elif idx == num_panels - 1:
                stl_name = f"layer_{layer_num:02d}_back.stl"
            else:
                stl_name = f"layer_{layer_num:02d}.stl"

            stl_bytes = _mesh_to_stl_bytes(mesh)
            zf.writestr(stl_name, stl_bytes)

            current_step += 1
            progress_callback(
                current_step, total_files,
                f"Added {stl_name} ({len(stl_bytes):,} bytes)"
            )
            logger.debug(f"Exported {stl_name}: {len(stl_bytes):,} bytes")

        # Add enclosure STL
        enclosure_name = "shadowbox_enclosure.stl"
        enclosure_bytes = _mesh_to_stl_bytes(enclosure_mesh)
        zf.writestr(enclosure_name, enclosure_bytes)
        current_step += 1
        progress_callback(
            current_step, total_files,
            f"Added {enclosure_name} ({len(enclosure_bytes):,} bytes)"
        )
        logger.debug(f"Exported {enclosure_name}: {len(enclosure_bytes):,} bytes")

        # Add lid STL
        lid_name = "shadowbox_top_lid.stl"
        lid_bytes = _mesh_to_stl_bytes(lid_mesh)
        zf.writestr(lid_name, lid_bytes)
        current_step += 1
        progress_callback(
            current_step, total_files,
            f"Added {lid_name} ({len(lid_bytes):,} bytes)"
        )
        logger.debug(f"Exported {lid_name}: {len(lid_bytes):,} bytes")

        # Add README_3DPRINT.txt
        readme_content = generate_readme_3dprint(thicknesses, original_filename)
        zf.writestr("README_3DPRINT.txt", readme_content)
        current_step += 1
        progress_callback(
            current_step, total_files,
            "Added README_3DPRINT.txt"
        )
        logger.debug("Exported README_3DPRINT.txt")

    zip_bytes = buffer.getvalue()
    logger.info(
        f"ZIP export complete: {zip_filename} "
        f"({len(zip_bytes):,} bytes, {total_files} files)"
    )

    return zip_bytes, zip_filename


def generate_readme_3dprint(
    thicknesses: list[float],
    original_filename: str,
) -> str:
    """Generate a print settings and assembly guide text file.

    Args:
        thicknesses: List of panel thickness values in mm.
        original_filename: Source image filename (without extension).

    Returns:
        Formatted text content for README_3DPRINT.txt.
    """
    logger.debug(f"Generating README_3DPRINT.txt for {len(thicknesses)} panels")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    num_panels = len(thicknesses)

    lines = [
        "3D Shadow Box - Print & Assembly Guide",
        "=" * 39,
        f"Source: {original_filename}",
        f"Generated: {timestamp}",
        f"Panels: {num_panels}",
        "",
        "Recommended Print Settings:",
        "-" * 28,
        "- Layer Height: 0.2 mm",
        "- Nozzle: 0.4 mm",
        "- Infill: 20-30%",
        "- Material: PLA or PETG",
        "",
        "Panel Thicknesses:",
        "-" * 18,
    ]

    for idx, thickness in enumerate(thicknesses):
        layer_num = idx + 1
        if idx == 0:
            label = "(front)"
        elif idx == num_panels - 1:
            label = "(back)"
        else:
            label = ""
        lines.append(f"- Layer {layer_num} {label}: {thickness:.1f} mm".rstrip(": "))

    lines.extend([
        "",
        "Assembly Sequence:",
        "-" * 18,
    ])

    # Assembly goes from back to front
    step = 1
    for idx in range(num_panels - 1, -1, -1):
        layer_num = idx + 1
        if idx == num_panels - 1:
            suffix = "_back"
        elif idx == 0:
            suffix = "_front"
        else:
            suffix = ""
        slot_label = "rearmost slot" if step == 1 else "next slot forward"
        lines.append(
            f"{step}. Insert layer_{layer_num:02d}{suffix} into the {slot_label}"
        )
        step += 1

    lines.append(f"{step}. Slide shadowbox_top_lid onto the rail channels")
    step += 1
    lines.append(f"{step}. (Optional) Mount LED strip in rear channel")
    lines.append("")

    return "\n".join(lines)


def _mesh_to_stl_bytes(mesh: trimesh.Trimesh) -> bytes:
    """Serialize a Trimesh to binary STL format in memory.

    Args:
        mesh: Trimesh object to serialize.

    Returns:
        Binary STL data as bytes.
    """
    stl_buffer = io.BytesIO()
    mesh.export(stl_buffer, file_type="stl")
    return stl_buffer.getvalue()
