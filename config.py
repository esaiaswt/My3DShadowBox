"""Application configuration constants and default values."""

from dataclasses import dataclass
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


@dataclass(frozen=True)
class AppConfig:
    """Centralized configuration for the 3D Shadow Box Maker application."""

    # Image
    MAX_FILE_SIZE_MB: int = 20
    MAX_DIMENSION_PX: int = 600
    MIN_DIMENSION_PX: int = 50

    # Slicing
    MIN_LAYERS: int = 3
    MAX_LAYERS: int = 8
    DEFAULT_LAYERS: int = 5

    # Thickness
    MIN_THICKNESS_MM: float = 0.2
    MAX_THICKNESS_MM: float = 10.0
    THICKNESS_STEP_MM: float = 0.2
    DEFAULT_THICKNESS_MM: float = 2.0

    # Frame
    MIN_BORDER_MM: float = 5.0
    MAX_BORDER_MM: float = 8.0
    BORDER_STEP_MM: float = 0.1
    DEFAULT_BORDER_MM: float = 6.0

    # Bridge Strap
    MIN_STRAP_WIDTH_MM: float = 0.5
    MAX_STRAP_WIDTH_MM: float = 3.0
    DEFAULT_STRAP_WIDTH_MM: float = 1.0

    # Enclosure
    MIN_PANEL_DIM_MM: float = 50.0
    MAX_PANEL_DIM_MM: float = 500.0
    DEFAULT_PANEL_WIDTH_MM: float = 150.0
    WALL_THICKNESS_MM: float = 2.0
    DEFAULT_FRONT_LIP_MM: float = 1.5
    DEFAULT_BACK_WALL_MM: float = 2.0
    LED_CHANNEL_DEPTH_MM: float = 10.0

    # Slot Tolerance (standard)
    MIN_TOLERANCE_STD_MM: float = 0.3
    MAX_TOLERANCE_STD_MM: float = 0.5
    TOLERANCE_STEP_MM: float = 0.05
    DEFAULT_TOLERANCE_MM: float = 0.4
    # Slot Tolerance (advanced)
    MIN_TOLERANCE_ADV_MM: float = 0.1
    MAX_TOLERANCE_ADV_MM: float = 1.0

    # Layer Spacing
    MIN_SPACING_MM: float = 2.0
    MAX_SPACING_MM: float = 5.0
    SPACING_STEP_MM: float = 0.5
    DEFAULT_SPACING_MM: float = 3.0

    # Front Bezel
    MIN_BEZEL_MM: float = 1.0
    MAX_BEZEL_MM: float = 5.0
    BEZEL_STEP_MM: float = 0.5
    DEFAULT_BEZEL_MM: float = 2.0

    # Visualization
    MAX_PREVIEW_FACES: int = 50000

    # Geometry Complexity Limits
    MAX_POLYGONS_PER_LAYER: int = 200
    MIN_POLYGON_AREA_PX: float = 10.0  # Minimum area in pixels squared

    # Bilateral Filter
    BILATERAL_D: int = 9
    BILATERAL_SIGMA_COLOR: int = 75
    BILATERAL_SIGMA_SPACE: int = 75
