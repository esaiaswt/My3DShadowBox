"""Luminance threshold slicing engine for depth layer generation.

Segments a grayscale luminance map into N cumulative binary masks
using equal-width threshold bands, supporting both Dark=Foreground
and Light=Foreground depth inversion modes.
"""

import logging

import numpy as np
import streamlit as st

logger = logging.getLogger("shadowbox")


@st.cache_data
def slice_layers(
    luminance_map: np.ndarray, num_layers: int, invert: bool
) -> list[np.ndarray]:
    """Segment a luminance map into N cumulative binary masks.

    Divides the 0-255 luminance range into N equal-width bands and generates
    cumulative binary masks. The last layer (Layer N) is always a solid
    backplate covering the full panel area.

    Algorithm:
        band_width = 256 / N
        For Dark=Foreground (invert=False):
            mask_i includes all pixels with luminance < (i+1) * band_width
        For Light=Foreground (invert=True):
            mask_i includes all pixels with luminance > 255 - (i+1) * band_width

    Args:
        luminance_map: 8-bit single-channel grayscale array (shape H x W).
        num_layers: Number of depth layers to generate (3-8).
        invert: If False, dark pixels are foreground (standard silhouette).
                If True, bright pixels are foreground (lithophane/glow style).

    Returns:
        List of N binary masks (uint8, values 0 or 255). Each mask has the
        same dimensions as the input luminance map.
    """
    mode_str = "Light=Foreground" if invert else "Dark=Foreground"
    logger.info(
        f"Slicing: {num_layers} layers, mode={mode_str}, "
        f"map size={luminance_map.shape[1]}x{luminance_map.shape[0]} px"
    )

    band_width = 256.0 / num_layers
    logger.debug(f"Band width: {band_width:.2f} luminance units")

    masks: list[np.ndarray] = []

    # Generate N-1 cumulative threshold masks
    for i in range(num_layers - 1):
        if not invert:
            # Dark=Foreground: darker pixels appear in earlier layers
            threshold = (i + 1) * band_width
            mask = (luminance_map < threshold).astype(np.uint8) * 255
            logger.debug(
                f"Layer {i + 1}/{num_layers}: threshold < {threshold:.2f} "
                f"(dark=foreground)"
            )
        else:
            # Light=Foreground: brighter pixels appear in earlier layers
            threshold = 255.0 - (i + 1) * band_width
            mask = (luminance_map > threshold).astype(np.uint8) * 255
            logger.debug(
                f"Layer {i + 1}/{num_layers}: threshold > {threshold:.2f} "
                f"(light=foreground)"
            )

        masks.append(mask)

    # Layer N (last): solid backplate covering full panel area
    backplate = np.full(luminance_map.shape, 255, dtype=np.uint8)
    masks.append(backplate)
    logger.debug(f"Layer {num_layers}/{num_layers}: solid backplate")

    logger.info(
        f"Slicing complete: generated {len(masks)} binary masks"
    )

    return masks
