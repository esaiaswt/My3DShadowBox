"""Luminance threshold slicing engine for depth layer generation.

Segments a grayscale luminance map into N non-cumulative (per-band) binary
masks using equal-width threshold bands, supporting both Dark=Foreground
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
    """Segment a luminance map into N non-cumulative (per-band) binary masks.

    Divides the 0-255 luminance range into (N-1) equal-width exclusive bands
    plus one solid backplate. Each non-backplate layer captures only pixels
    within its specific luminance band.

    Algorithm:
        num_bands = num_layers - 1
        band_width = 256 / num_bands
        For Dark=Foreground (invert=False):
            mask_i includes pixels where i*band_width <= luminance < (i+1)*band_width
            (last band uses <= 255 to capture all remaining pixels)
        For Light=Foreground (invert=True):
            mask_i includes pixels in the i-th brightest band only

    Args:
        luminance_map: 8-bit single-channel grayscale array (shape H x W).
        num_layers: Number of depth layers to generate (3-8).
        invert: If False, dark pixels are foreground (standard silhouette).
                If True, bright pixels are foreground (lithophane/glow style).

    Returns:
        List of N binary masks (uint8, values 0 or 255). Each non-backplate
        mask captures only its exclusive luminance band. The last mask is
        always a solid backplate.
    """
    mode_str = "Light=Foreground" if invert else "Dark=Foreground"
    logger.info(
        f"Slicing: {num_layers} layers, mode={mode_str}, "
        f"map size={luminance_map.shape[1]}x{luminance_map.shape[0]} px"
    )

    num_bands = num_layers - 1  # Last layer is backplate
    band_width = 256.0 / num_bands
    logger.debug(f"Band width: {band_width:.2f} luminance units ({num_bands} bands)")

    masks: list[np.ndarray] = []

    # Generate N-1 non-cumulative (per-band) masks
    for i in range(num_bands):
        if not invert:
            # Dark=Foreground: layer i captures pixels in band i only
            lower = i * band_width
            upper = (i + 1) * band_width if i < num_bands - 1 else 256.0
            mask = ((luminance_map >= lower) & (luminance_map < upper)).astype(np.uint8) * 255
            logger.debug(
                f"Layer {i + 1}/{num_layers}: band {lower:.1f} <= L < {upper:.1f} "
                f"(dark=foreground, exclusive)"
            )
        else:
            # Light=Foreground: layer i captures the brightest exclusive band first
            upper_bound = 255.0 - i * band_width
            lower_bound = 255.0 - (i + 1) * band_width if i < num_bands - 1 else -1.0
            mask = ((luminance_map > lower_bound) & (luminance_map <= upper_bound)).astype(np.uint8) * 255
            logger.debug(
                f"Layer {i + 1}/{num_layers}: band {lower_bound:.1f} < L <= {upper_bound:.1f} "
                f"(light=foreground, exclusive)"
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
