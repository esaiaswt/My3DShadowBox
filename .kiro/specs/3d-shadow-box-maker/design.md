# Design Document

## Overview

The 3D Shadow Box Maker is a single-page Streamlit application that converts 2D images into multi-layer 3D-printable shadow box panels with a parametric enclosure. The architecture follows a linear pipeline pattern where each stage transforms data and passes results downstream, with caching at expensive computation boundaries.

## Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Streamlit Application                         │
├────────────────────┬────────────────────────────────────────────────┤
│   Sidebar (Controls)│           Main Area (Display)                  │
│                    │                                                  │
│  • Panel Count     │  ┌──────────────┐  ┌────────────────────────┐  │
│  • Thickness       │  │ Image Upload  │  │   2D Layer Previews    │  │
│  • Dimensions      │  └──────┬───────┘  └────────────────────────┘  │
│  • Tolerances      │         │                                       │
│  • Depth Mode      │         ▼                                       │
│  • Border Width    │  ┌──────────────────────────────────────────┐  │
│  • LED Toggle      │  │        3D Exploded View (Plotly)          │  │
│  • Shutdown        │  └──────────────────────────────────────────┘  │
│                    │  ┌──────────────────────────────────────────┐  │
│                    │  │        Export / Download Button            │  │
│                    │  └──────────────────────────────────────────┘  │
└────────────────────┴────────────────────────────────────────────────┘
```

### Pipeline Data Flow

```
┌───────────┐    ┌──────────────┐    ┌───────────────┐    ┌──────────────────┐
│  Upload   │───▶│  Preprocess  │───▶│  Slice Layers │───▶│ Extract Contours │
│  & Valid. │    │  (bilateral  │    │  (N threshold │    │ (cv2.RETR_CCOMP) │
│           │    │   + gray)    │    │    bands)     │    │                  │
└───────────┘    └──────────────┘    └───────────────┘    └────────┬─────────┘
                                                                    │
                                                                    ▼
┌───────────┐    ┌──────────────┐    ┌───────────────┐    ┌──────────────────┐
│  Export   │◀───│  Enclosure   │◀───│ Mesh Extrude  │◀───│ Geometry Build   │
│  ZIP      │    │  Generator   │    │ (Trimesh)     │    │ (Frame + Islands │
│           │    │              │    │               │    │  + Bridge Straps)│
└───────────┘    └──────────────┘    └───────────────┘    └──────────────────┘
```

### Module Structure

```
My3DShadowBox/
├── app.py                      # Streamlit entry point, layout, session state
├── config.py                   # Constants, defaults, range definitions
├── requirements.txt            # Pip dependencies
├── .env                        # API keys / secrets (gitignored)
├── .gitignore
├── README.md
├── logs/
│   └── shadowbox.log           # Persistent log file
└── modules/
    ├── __init__.py
    ├── image_processor.py      # Upload validation, bilateral filter, grayscale
    ├── slicing_engine.py       # Luminance threshold slicing, depth inversion
    ├── geometry_pipeline.py    # Contour extraction, polygon build, frame, islands
    ├── mesh_engine.py          # Trimesh extrusion, validation, repair
    ├── enclosure_generator.py  # Parametric box + lid generation
    ├── visualization.py        # 2D previews, Plotly 3D exploded view
    ├── export_manager.py       # ZIP packaging, README_3DPRINT.txt generation
    ├── shutdown.py             # Graceful termination logic
    └── logger_config.py        # Logging setup (console + file)
```

## Component Design

### 1. app.py — Application Entry Point

**Responsibilities:**
- Define Streamlit page config and layout
- Initialize `st.session_state` with default values
- Render sidebar control groups
- Orchestrate pipeline execution based on state changes
- Display main area content (upload, previews, 3D view, export)

**Session State Keys:**
| Key | Type | Description |
|-----|------|-------------|
| `uploaded_image` | np.ndarray | Validated, resized RGB image |
| `original_filename` | str | Source filename (sans extension) |
| `luminance_map` | np.ndarray | 8-bit grayscale map |
| `layer_masks` | list[np.ndarray] | Binary masks per layer |
| `panel_geometries` | list[Polygon] | Shapely polygons per panel |
| `panel_meshes` | list[Trimesh] | Extruded meshes per panel |
| `enclosure_mesh` | Trimesh | Main housing mesh |
| `lid_mesh` | Trimesh | Top lid mesh |
| `floating_islands` | dict | Per-layer island info and user decisions |

**Sidebar Control Groups:**
1. Image Settings — depth inversion toggle
2. Slicing — panel count slider
3. Panel Geometry — thickness (uniform/advanced), border width, bridge strap width
4. Enclosure — width input, height display, swap button, air gap, bezel depth, slot tolerance (standard/advanced), LED toggle
5. Actions — Shutdown button

### 2. modules/image_processor.py

**Responsibilities:**
- Validate file type (PNG, JPG, WEBP), size (≤20 MB), min dimension (≥50 px)
- Flatten RGBA alpha over white background
- Downscale to max 600px preserving aspect ratio
- Apply bilateral filter (d=9, sigmaColor=75, sigmaSpace=75)
- Convert to 8-bit grayscale luminance map

**Key Functions:**
```python
def validate_and_load(uploaded_file: UploadedFile) -> tuple[np.ndarray, str]:
    """Returns (RGB image array, error_message or empty string)."""

def preprocess(image: np.ndarray) -> np.ndarray:
    """Returns 8-bit grayscale luminance map."""
```

**Caching:** `validate_and_load` is not cached (runs once per upload). `preprocess` is cached via `@st.cache_data` keyed on image hash.

### 3. modules/slicing_engine.py

**Responsibilities:**
- Divide 0–255 luminance range into N equal-width bands
- Apply depth inversion mode
- Generate binary masks per layer
- Assign Layer N as solid backplate

**Key Functions:**
```python
@st.cache_data
def slice_layers(
    luminance_map: np.ndarray,
    num_layers: int,
    invert: bool
) -> list[np.ndarray]:
    """Returns list of N binary masks (uint8, 0 or 255)."""
```

**Algorithm:**
1. Compute band width: `band_width = 256 / N`
2. For each layer i (0 to N-2):
   - If `invert=False` (Dark=Foreground): threshold = `(i+1) * band_width`
     - Mask includes all pixels with luminance < threshold (cumulative from dark)
   - If `invert=True` (Light=Foreground): threshold = `255 - (i+1) * band_width`
     - Mask includes all pixels with luminance > threshold (cumulative from bright)
3. Layer N-1 (backplate): solid white mask (full panel area)

### 4. modules/geometry_pipeline.py

**Responsibilities:**
- Extract contours from binary masks using cv2.RETR_CCOMP
- Convert contours to Shapely Polygons with hole hierarchy
- Apply buffer(0) repair for invalid polygons
- Apply outer frame bezel (union with border rectangle)
- Clip art geometry to frame inner edge
- Detect Floating Islands
- Generate Bridge Straps with Nearest-N rerouting

**Key Functions:**
```python
@st.cache_data
def extract_contours(mask: np.ndarray) -> list[Polygon]:
    """Extract and validate polygons from binary mask."""

def apply_frame_bezel(
    polygons: list[Polygon],
    border_width_mm: float,
    panel_width_mm: float,
    pixel_scale: float
) -> Polygon:
    """Union polygons with outer frame, return single panel polygon."""

def detect_floating_islands(panel_polygon: Polygon, frame_polygon: Polygon) -> list[dict]:
    """Returns list of {polygon, centroid, area} for each island."""

def generate_bridge_strap(
    island: Polygon,
    frame: Polygon,
    all_polygons: list[Polygon],
    strap_width_mm: float
) -> Polygon | None:
    """Generate strap with Nearest-N rerouting. Returns None if all attempts fail."""
```

**Pixel-to-mm Conversion:**
- `pixel_scale = panel_width_mm / image_width_px`
- All geometry operations happen in mm space after scaling

### 5. modules/mesh_engine.py

**Responsibilities:**
- Extrude Shapely polygons into Trimesh objects
- Validate watertight/manifold properties
- Attempt automated repair on failed meshes
- Handle multi-region panels (extrude each, concatenate)
- Generate decimated preview meshes

**Key Functions:**
```python
@st.cache_data
def extrude_panel(polygon: Polygon, thickness_mm: float) -> trimesh.Trimesh:
    """Extrude polygon along Z-axis. Validates and repairs mesh."""

def decimate_for_preview(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    """Reduce face count for Plotly visualization."""
```

**Decimation Strategy:**
- Total face budget: 50,000 across all panels
- Per-panel budget: `50000 / num_panels`
- Use `trimesh.simplify.simplify_quadric_decimation` if available, else vertex clustering

### 6. modules/enclosure_generator.py

**Responsibilities:**
- Compute enclosure dimensions from panel config
- Generate slotted main housing mesh via CSG (box subtraction)
- Generate slide-in top lid mesh
- Add LED channel when enabled
- Ensure ≤45° overhangs, manifold output

**Key Functions:**
```python
def generate_enclosure(
    panel_width_mm: float,
    panel_height_mm: float,
    thicknesses: list[float],
    slot_tolerance: float,
    layer_spacing: float,
    wall_thickness: float,
    front_lip: float,
    back_wall: float,
    led_enabled: bool,
    led_channel_depth: float
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Returns (housing_mesh, lid_mesh)."""
```

**Construction Approach:**
1. Create outer shell box from total dimensions
2. Subtract interior cavity (panels + spacing + tolerances)
3. Create slot grooves by subtracting thin box primitives at each panel position
4. Add rail channels on top edges for lid
5. If LED enabled: subtract rear channel cavity + cable cutout hole
6. Lid: flat plate with rail tongue geometry on edges

**Depth Calculation:**
```
total_depth = front_lip
            + sum(thickness_i + slot_tolerance for each panel)
            + (N-1) * layer_spacing
            + back_wall
            + (led_channel_depth if led_enabled else 0)
```

### 7. modules/visualization.py

**Responsibilities:**
- Render 2D layer mask previews (side-by-side with labels)
- Render interactive 3D Plotly exploded view
- Apply distinct colors per layer
- Handle single-panel edge case

**Key Functions:**
```python
def render_2d_previews(masks: list[np.ndarray], num_layers: int) -> None:
    """Display side-by-side binary mask images in Streamlit columns."""

def render_3d_exploded(
    meshes: list[trimesh.Trimesh],
    max_thickness: float
) -> go.Figure:
    """Return Plotly figure with exploded Mesh3d traces."""
```

**Color Palette:** Use a perceptually uniform colormap (e.g., Plotly's `Viridis` or `Plasma`) sampled at N evenly-spaced positions to guarantee adjacent layers are visually distinct.

**Exploded Spacing:** Each panel is offset along Z by `layer_index * (max_thickness * 2.5)` to ensure clear visual separation.

### 8. modules/export_manager.py

**Responsibilities:**
- Serialize meshes to STL binary format in memory
- Generate README_3DPRINT.txt with assembly instructions
- Package all files into ZIP with correct naming
- Report progress per file

**Key Functions:**
```python
def generate_zip(
    panel_meshes: list[trimesh.Trimesh],
    enclosure_mesh: trimesh.Trimesh,
    lid_mesh: trimesh.Trimesh,
    thicknesses: list[float],
    original_filename: str,
    progress_callback: Callable[[int, int, str], None]
) -> bytes:
    """Returns ZIP file as bytes. Calls progress_callback(current, total, message)."""
```

**README_3DPRINT.txt Content:**
```
3D Shadow Box - Print & Assembly Guide
=======================================
Source: <filename>
Generated: <timestamp>
Panels: <N>

Recommended Print Settings:
- Layer Height: 0.2 mm
- Nozzle: 0.4 mm
- Infill: 20-30%
- Material: PLA or PETG

Panel Thicknesses:
- Layer 1 (front): X.X mm
- Layer 2: X.X mm
...
- Layer N (back): X.X mm

Assembly Sequence:
1. Insert layer_NN_back into the rearmost slot
2. Insert layer_(N-1) into the next slot
...
N. Insert layer_01_front into the front slot
N+1. Slide shadowbox_top_lid onto the rail channels
N+2. (Optional) Mount LED strip in rear channel
```

### 9. modules/shutdown.py

**Responsibilities:**
- Terminate Streamlit process gracefully via psutil
- Force exit as fallback

**Implementation:**
```python
def shutdown_app():
    """Gracefully terminate the Streamlit application."""
    logger.warning("Shutdown requested by user")
    st.warning("Shutting down...")
    time.sleep(0.5)
    try:
        pid = os.getpid()
        logger.info(f"Terminating process PID={pid}")
        p = psutil.Process(pid)
        p.terminate()
    except Exception as e:
        logger.error(f"Shutdown failed, forcing exit: {e}")
        os._exit(0)
```

### 10. modules/logger_config.py

**Responsibilities:**
- Configure root logger with dual handlers (console + file)
- Set format: `%(asctime)s | %(levelname)-8s | %(name)s | %(message)s`
- Create `logs/` directory if missing
- Set console to INFO, file to DEBUG

**Implementation:**
```python
def setup_logging() -> logging.Logger:
    """Configure and return the application logger."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    logger = logging.getLogger("shadowbox")
    logger.setLevel(logging.DEBUG)

    # File handler - DEBUG level
    fh = logging.FileHandler(log_dir / "shadowbox.log")
    fh.setLevel(logging.DEBUG)

    # Console handler - INFO level
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger
```

### 11. config.py

**Responsibilities:**
- Centralize all numeric constants, ranges, and defaults
- Load .env variables via python-dotenv

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class AppConfig:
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

    # Bilateral Filter
    BILATERAL_D: int = 9
    BILATERAL_SIGMA_COLOR: int = 75
    BILATERAL_SIGMA_SPACE: int = 75
```

## Data Flow Detail

### Pipeline Stages and Triggers

| Stage | Input | Output | Triggered By |
|-------|-------|--------|--------------|
| 1. Upload & Validate | UploadedFile | RGB ndarray + filename | File upload widget |
| 2. Preprocess | RGB ndarray | Grayscale luminance map | Automatic after upload |
| 3. Slice | Luminance map + N + invert | N binary masks | Panel count or inversion change |
| 4. Extract Contours | Binary masks | Shapely Polygons | Re-slice or first generation |
| 5. Build Geometry | Polygons + frame params | Framed panel polygons | Contour change or frame param change |
| 6. Island Management | Panel polygons | Final polygons (straps applied) | Geometry build or user island decision |
| 7. Extrude Meshes | Final polygons + thicknesses | Trimesh objects | Geometry finalized or thickness change |
| 8. Generate Enclosure | Meshes + enclosure params | Housing + lid meshes | Mesh change or enclosure param change |
| 9. Visualize | Masks + meshes | Streamlit display | Any upstream change |
| 10. Export | All meshes + metadata | ZIP bytes | User clicks Export |

### Cache Invalidation Rules

- **Image change** → invalidates everything downstream (stages 2–9)
- **Inversion/panel count change** → invalidates stages 3–9
- **Border width change** → invalidates stages 5–9
- **Thickness change** → invalidates stages 7–9
- **Enclosure param change** → invalidates stage 8 only
- **Island decision** → invalidates stages 6–9

## Technology Stack

| Component | Technology | Version | Rationale |
|-----------|-----------|---------|-----------|
| UI Framework | Streamlit | ≥1.28 | Project standard, rapid prototyping |
| Image Processing | opencv-python-headless | ≥4.8 | Headless deployment, bilateral filter, contour extraction |
| Array Operations | NumPy | ≥1.24 | Image/mask manipulation |
| Image I/O | Pillow | ≥10.0 | Format detection, alpha handling |
| 2D Geometry | Shapely | ≥2.0 | Polygon operations, validity checks, boolean ops |
| 3D Meshes | trimesh | ≥4.0 | Extrusion, STL export, validation, repair |
| 3D Visualization | Plotly | ≥5.18 | Browser-side WebGL, no server-side rendering |
| Process Management | psutil | ≥5.9 | Shutdown implementation |
| Environment | python-dotenv | ≥1.0 | .env file loading |
| Python | 3.11 | — | Project standard (Anaconda shadowbox env) |

## Error Handling Strategy

### Error Categories

1. **User Input Errors** — Invalid file type, size, dimensions, out-of-range parameters
   - Display `st.error()` with actionable message
   - Do not proceed to next pipeline stage
   - Preserve previous valid state

2. **Geometry Errors** — Invalid polygons, empty contours, failed repairs
   - Log WARNING/ERROR with context
   - Skip affected geometry, continue with valid portions
   - Display warning to user listing affected layers

3. **Mesh Errors** — Non-watertight extrusion, repair failure
   - Attempt `trimesh.repair` utilities
   - If still invalid: display error identifying the layer, allow export of valid panels

4. **System Errors** — Memory overflow, unexpected exceptions
   - Log CRITICAL with traceback
   - Display `st.error()` with generic message
   - Preserve session state for recovery

### Error Display Pattern
```python
try:
    result = expensive_operation(params)
except SpecificError as e:
    logger.error(f"Stage X failed: {e}", exc_info=True)
    st.error(f"Failed to process: {e}. Try adjusting parameters.")
    return previous_valid_state
```

## Security Considerations

- No API keys required for core functionality (all processing is local)
- `.env` file included for future extensibility (e.g., analytics, cloud storage)
- `.env` added to `.gitignore`
- No outbound network requests during normal operation
- File upload size capped at 20 MB server-side
- No user-supplied code execution (all inputs are images and numeric parameters)

## Deployment Notes

- **No GPU required** — all computation is CPU-based
- **No X11/display required** — opencv-python-headless + Plotly WebGL
- **Memory management** — mesh decimation for previews, garbage collection between stages
- **Single-process** — Streamlit runs as single Python process; no multiprocessing needed for target workload
- **Container startup** — `streamlit run app.py --server.port 8501 --server.headless true`
