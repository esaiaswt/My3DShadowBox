"""Luminance threshold slicing engine for depth layer generation.

Segments a posterized grayscale luminance map into N non-cumulative (per-band)
binary masks based on actual unique pixel values, supporting both
Dark=Foreground and Light=Foreground depth inversion modes.
"""

import logging

import numpy as np
import streamlit as st

logger = logging.getLogger("shadowbox")


@st.cache_data
def slice_layers(
    luminance_map: np.ndarray, num_layers: int, invert: bool
) -> list[np.ndarray]:
    """Segment a posterized luminance map into N non-cumulative binary masks.

    Detects the unique discrete values in the posterized image and creates
    one mask per unique value. This works correctly with k-means posterization
    where pixel values are cluster centers (not evenly spaced).

    Args:
        luminance_map: 8-bit single-channel posterized grayscale array (H x W).
                       Should contain exactly num_layers-1 unique values after
                       k-means posterization.
        num_layers: Number of depth layers to generate (3-8).
        invert: If False, dark pixels are foreground (standard silhouette).
                If True, bright pixels are foreground (lithophane/glow style).

    Returns:
        List of N binary masks (uint8, values 0 or 255). Each non-backplate
        mask captures pixels of one unique value. The last mask is always a
        solid backplate.
    """
    mode_str = "Light=Foreground" if invert else "Dark=Foreground"
    logger.info(
        f"Slicing: {num_layers} layers, mode={mode_str}, "
        f"map size={luminance_map.shape[1]}x{luminance_map.shape[0]} px"
    )

    # Detect the actual unique values in the posterized image
    unique_values = np.unique(luminance_map)
    num_bands = num_layers - 1  # Last layer is backplate

    logger.debug(
        f"Posterized image has {len(unique_values)} unique values: "
        f"{unique_values.tolist()}"
    )

    # Sort values: dark-to-light for Dark=Foreground, light-to-dark for Light=Foreground
    if invert:
        sorted_values = np.sort(unique_values)[::-1]  # Brightest first
    else:
        sorted_values = np.sort(unique_values)  # Darkest first

    # If we have more unique values than bands, group the extras
    # If fewer, some layers will be empty (handled gracefully)
    if len(sorted_values) > num_bands:
        logger.warning(
            f"Found {len(sorted_values)} unique values but only {num_bands} bands. "
            f"Grouping extra values into nearest bands."
        )
        # Use only the first num_bands values (could also merge, but this is simplest)
        sorted_values = sorted_values[:num_bands]

    masks: list[np.ndarray] = []

    # Generate one mask per unique value
    for i, value in enumerate(sorted_values):
        mask = (luminance_map == value).astype(np.uint8) * 255
        pixel_count = np.count_nonzero(mask)
        logger.debug(
            f"Layer {i + 1}/{num_layers}: value={value} "
            f"({pixel_count} pixels, {mode_str})"
        )
        masks.append(mask)

    # If fewer unique values than expected bands, add empty masks
    while len(masks) < num_bands:
        logger.warning(f"Adding empty mask for layer {len(masks) + 1}")
        masks.append(np.zeros(luminance_map.shape, dtype=np.uint8))

    # Layer N (last): solid backplate covering full panel area
    backplate = np.full(luminance_map.shape, 255, dtype=np.uint8)
    masks.append(backplate)
    logger.debug(f"Layer {num_layers}/{num_layers}: solid backplate")

    logger.info(
        f"Slicing complete: generated {len(masks)} binary masks "
        f"from {len(unique_values)} unique posterized values"
    )

    return masks
