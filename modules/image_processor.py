"""Image upload validation and preprocessing module.

Handles file validation (type, size, dimensions), alpha flattening,
downscaling, bilateral filtering, and grayscale conversion.
"""

import logging
from typing import Optional

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from config import AppConfig

logger = logging.getLogger("shadowbox")

# Accepted image formats (Pillow format strings)
ACCEPTED_FORMATS = {"PNG", "JPEG", "WEBP"}
ACCEPTED_FORMATS_DISPLAY = "PNG, JPG, WEBP"


def validate_and_load(uploaded_file) -> tuple[Optional[np.ndarray], str]:
    """Validate an uploaded file and return an RGB numpy array.

    Performs the following checks in order:
    1. File size <= MAX_FILE_SIZE_MB
    2. Decodable image in an accepted format (PNG, JPG, WEBP)
    3. Minimum dimension >= MIN_DIMENSION_PX
    4. Flattens RGBA alpha over white background
    5. Downscales to MAX_DIMENSION_PX preserving aspect ratio

    Args:
        uploaded_file: A Streamlit UploadedFile object.

    Returns:
        A tuple of (RGB numpy array, error_message).
        On success: (ndarray, "")
        On failure: (None, "descriptive error message")
    """
    config = AppConfig()

    # Step 1: Check file size
    file_size_bytes = uploaded_file.size
    file_size_mb = file_size_bytes / (1024 * 1024)
    logger.debug(f"Upload file size: {file_size_mb:.2f} MB ({file_size_bytes} bytes)")

    if file_size_mb > config.MAX_FILE_SIZE_MB:
        error_msg = (
            f"File size ({file_size_mb:.1f} MB) exceeds the "
            f"{config.MAX_FILE_SIZE_MB} MB limit."
        )
        logger.error(f"Validation failed: {error_msg}")
        return None, error_msg

    # Step 2: Attempt decode with Pillow and check format
    try:
        image = Image.open(uploaded_file)
        image.verify()  # Verify it's a valid image
        # Re-open after verify (verify can leave file in bad state)
        uploaded_file.seek(0)
        image = Image.open(uploaded_file)
    except Exception as e:
        error_msg = (
            f"Unable to decode file as an image. "
            f"Accepted formats: {ACCEPTED_FORMATS_DISPLAY}."
        )
        logger.error(f"Validation failed: {error_msg} (Exception: {e})")
        return None, error_msg

    detected_format = image.format
    logger.debug(f"Detected image format: {detected_format}")

    if detected_format not in ACCEPTED_FORMATS:
        error_msg = (
            f"Unsupported image format '{detected_format}'. "
            f"Accepted formats: {ACCEPTED_FORMATS_DISPLAY}."
        )
        logger.error(f"Validation failed: {error_msg}")
        return None, error_msg

    # Step 3: Check minimum dimensions
    width, height = image.size
    logger.debug(f"Image dimensions: {width}x{height} px")

    if min(width, height) < config.MIN_DIMENSION_PX:
        error_msg = (
            f"Image too small ({width}x{height} px). "
            f"Minimum dimension is {config.MIN_DIMENSION_PX} px."
        )
        logger.error(f"Validation failed: {error_msg}")
        return None, error_msg

    # Step 4: Flatten RGBA alpha over white background
    if image.mode == "RGBA":
        logger.debug("Flattening RGBA alpha channel over white background")
        white_bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(white_bg, image)
        image = image.convert("RGB")
    elif image.mode != "RGB":
        logger.debug(f"Converting image mode '{image.mode}' to RGB")
        image = image.convert("RGB")

    # Step 5: Downscale if max dimension exceeds limit
    width, height = image.size
    max_dim = max(width, height)

    if max_dim > config.MAX_DIMENSION_PX:
        scale_factor = config.MAX_DIMENSION_PX / max_dim
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        logger.debug(
            f"Downscaling from {width}x{height} to {new_width}x{new_height} "
            f"(scale factor: {scale_factor:.3f})"
        )
        image = image.resize((new_width, new_height), Image.LANCZOS)
    else:
        new_width, new_height = width, height

    # Convert to numpy RGB array
    rgb_array = np.array(image, dtype=np.uint8)

    logger.info(
        f"Image accepted: {uploaded_file.name} "
        f"({new_width}x{new_height} px, {file_size_mb:.2f} MB)"
    )

    return rgb_array, ""


@st.cache_data
def preprocess(image: np.ndarray) -> np.ndarray:
    """Apply bilateral filter and convert to 8-bit grayscale luminance map.

    Args:
        image: RGB numpy array (uint8, shape H×W×3).

    Returns:
        8-bit single-channel grayscale luminance map (shape H×W).
    """
    config = AppConfig()

    logger.info("Preprocessing: applying bilateral filter")
    logger.debug(
        f"Bilateral params: d={config.BILATERAL_D}, "
        f"sigmaColor={config.BILATERAL_SIGMA_COLOR}, "
        f"sigmaSpace={config.BILATERAL_SIGMA_SPACE}"
    )

    # Convert RGB to BGR for OpenCV
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Apply bilateral filter
    filtered = cv2.bilateralFilter(
        bgr,
        d=config.BILATERAL_D,
        sigmaColor=config.BILATERAL_SIGMA_COLOR,
        sigmaSpace=config.BILATERAL_SIGMA_SPACE,
    )

    # Convert to grayscale using standard luminance formula
    grayscale = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)

    logger.info(
        f"Preprocessing complete: luminance map {grayscale.shape[1]}x{grayscale.shape[0]} px"
    )
    logger.debug(
        f"Luminance range: min={grayscale.min()}, max={grayscale.max()}"
    )

    return grayscale


@st.cache_data
def posterize(luminance_map: np.ndarray, num_layers: int) -> np.ndarray:
    """Quantize a grayscale luminance map to N discrete levels using k-means clustering.

    Uses k-means to find the N natural color groupings in the image rather
    than equal-width bands. This ensures that pixels of the same visual color
    (e.g., all brown, all dark green) get grouped together into the same level,
    even if their grayscale values aren't evenly distributed across 0-255.

    Args:
        luminance_map: 8-bit single-channel grayscale array (shape H x W).
        num_layers: Number of discrete levels to quantize to.

    Returns:
        Posterized 8-bit grayscale array with pixels assigned to their nearest
        cluster center.
    """
    from scipy.cluster.vq import kmeans2

    logger.info(f"Posterizing luminance map to {num_layers} levels using k-means clustering")

    h, w = luminance_map.shape
    # Flatten pixels for clustering
    pixels = luminance_map.reshape(-1).astype(np.float32)

    # Number of bands = num_layers - 1 (last layer is solid backplate)
    num_bands = num_layers - 1

    # Run k-means to find natural cluster centers
    # Use minit='points' to pick initial centers from actual pixel values
    centers, labels = kmeans2(pixels, num_bands, minit="points", iter=20)

    # Sort centers from dark to light so layer ordering is consistent
    sorted_indices = np.argsort(centers.flatten())
    # Create mapping from old label to new sorted label
    label_map = np.zeros(num_bands, dtype=np.int32)
    for new_idx, old_idx in enumerate(sorted_indices):
        label_map[old_idx] = new_idx
    # Remap labels to sorted order
    sorted_labels = label_map[labels]
    sorted_centers = centers.flatten()[sorted_indices]

    # Assign each pixel to its cluster center value
    result = sorted_centers[sorted_labels].astype(np.uint8).reshape(h, w)

    unique_levels = np.unique(result)
    logger.debug(
        f"K-means posterization complete: {len(unique_levels)} unique levels, "
        f"centers={sorted_centers.astype(int).tolist()}"
    )

    return result
