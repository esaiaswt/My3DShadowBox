# 3D Shadow Box Maker

A browser-based Streamlit application that converts 2D images into multi-layer 3D-printable shadow box panels with an automatically generated parametric slotted enclosure. The entire pipeline runs locally — no GPU, no X11 display server, and no external API calls required.

## Features

### Image Upload & Validation
- Upload PNG, JPG, or WEBP images (up to 20 MB)
- Automatic RGBA alpha flattening over white background
- Proportional downscaling to max 600px for performance
- Minimum 50px dimension enforcement
- Clear error messages for invalid uploads

### Bilateral Filter Preprocessing
- Configurable bilateral filter (d=9, sigmaColor=75, sigmaSpace=75)
- Smooths noise while preserving edges for clean contour boundaries
- Converts to 8-bit grayscale luminance map

### Depth Layer Slicing
- Configurable layer count (3–8 panels)
- Two depth modes:
  - **Dark = Foreground** — silhouettes (darker pixels appear in front layers)
  - **Light = Foreground** — lithophane/glow (brighter pixels appear in front layers)
- Equal-width cumulative threshold band algorithm
- Solid backplate as the rearmost layer

### Contour Extraction & Geometry
- Contour extraction with cv2.RETR_CCOMP hierarchy (parent/child hole detection)
- Automatic invalid polygon repair via Shapely `buffer(0)`
- Multi-polygon support per layer

### Outer Frame Bezel
- Configurable border width (5.0–8.0 mm)
- Aspect-ratio-locked physical dimensions (width sets height automatically)
- Width/height swap mode for portrait vs. landscape orientation

### Floating Island Management with Bridge Straps
- Automatic detection of disconnected geometry (floating islands)
- Bridge strap generation connecting islands to the frame
- Nearest-N Frame Points rerouting for obstructed strap paths
- Per-island user controls: apply bridge strap or remove island

### 3D Mesh Extrusion with Repair
- Trimesh-based polygon extrusion along Z-axis
- Watertight/manifold validation with automated repair
- Multi-region panel support (disjoint polygons combined per panel)
- Uniform or per-layer thickness control (0.2–10.0 mm)

### Parametric Enclosure Generator
- Automatically generated slotted housing + slide-in top lid
- Configurable slot tolerance (0.3–0.5 mm standard; 0.1–1.0 mm advanced)
- Configurable inter-panel air gap (2.0–5.0 mm)
- Optional LED channel (10 mm rear channel with cable cutout)
- Configurable front retaining bezel depth (1.0–5.0 mm)
- All overhangs ≤ 45° for supportless FDM printing
- Panel width range: 50–500 mm

### 2D & 3D Previews
- 2D binary mask previews for each layer (side-by-side with luminance range labels)
- Interactive 3D exploded view via Plotly WebGL
- Perceptually distinct colors per layer (Plasma colormap)
- Rotate, zoom, and pan via mouse/trackpad
- Decimated preview meshes (capped at ~50k total faces)

### ZIP Export
- One-click ZIP download with all STL files
- Layer naming: `layer_01_front.stl`, `layer_02.stl`, ..., `layer_NN_back.stl`
- Enclosure files: `shadowbox_enclosure.stl`, `shadowbox_top_lid.stl`
- Assembly guide: `README_3DPRINT.txt` with print settings and numbered sequence
- ZIP named: `shadowbox_<filename>_<YYYYMMDD_HHMMSS>.zip`

### Application UX
- All controls in sidebar, previews in main area
- Session state persistence across UI interactions
- `@st.cache_data` on expensive operations (contour extraction, mesh extrusion, slicing)
- Progress bars with step counts for long-running operations
- Comprehensive logging (console + file)
- Graceful shutdown button

## Prerequisites

- [Anaconda](https://www.anaconda.com/download) or Miniconda
- Python 3.11
- No GPU required
- No X11/display server required

## Setup

### 1. Create the Conda Environment

```bash
conda create -n shadowbox python=3.11 -y
conda activate shadowbox
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Environment Variables (Optional)

No API keys are required for core functionality — all processing is local. A `.env` file is included for future extensibility (e.g., analytics, cloud storage).

```bash
# Edit .env if needed (gitignored by default)
```

## Running the Application

```bash
conda activate shadowbox
streamlit run app.py
```

The application opens in your default browser at `http://localhost:8501`.

For headless/container deployment:

```bash
streamlit run app.py --server.port 8501 --server.headless true
```

## Usage Flow

1. **Upload** an image (PNG, JPG, or WEBP) via the main area uploader
2. **Configure** slicing parameters in the sidebar:
   - Set panel count (3–8 layers)
   - Choose depth mode (Dark or Light = Foreground)
   - Adjust panel thickness (uniform or per-layer)
3. **Review** the 2D layer mask previews
4. **Manage** floating islands (apply bridge straps or remove)
5. **Configure** enclosure parameters:
   - Panel width, slot tolerance, air gap
   - LED channel toggle, bezel depth
6. **Preview** the 3D exploded view (rotate/zoom/pan)
7. **Export** the ZIP package with all STL files and assembly guide

## Project Structure

```
My3DShadowBox/
├── app.py                      # Streamlit entry point, layout, session state
├── config.py                   # Constants, defaults, range definitions
├── requirements.txt            # Pip dependencies
├── .env                        # Environment variables (gitignored)
├── .gitignore
├── README.md
├── logs/
│   └── shadowbox.log           # Persistent log file (DEBUG level)
├── modules/
│   ├── __init__.py
│   ├── image_processor.py      # Upload validation, bilateral filter, grayscale
│   ├── slicing_engine.py       # Luminance threshold slicing, depth inversion
│   ├── geometry_pipeline.py    # Contour extraction, frame bezel, island management
│   ├── mesh_engine.py          # Trimesh extrusion, validation, repair
│   ├── enclosure_generator.py  # Parametric slotted housing + lid
│   ├── visualization.py        # 2D previews, Plotly 3D exploded view
│   ├── export_manager.py       # ZIP packaging, README_3DPRINT.txt generation
│   ├── shutdown.py             # Graceful process termination
│   └── logger_config.py        # Dual-handler logging (console INFO + file DEBUG)
└── tests/
    ├── __init__.py
    ├── test_image_processor.py
    ├── test_slicing_engine.py
    └── test_enclosure_generator.py
```

## Configuration

### config.py

All numeric constants, ranges, and defaults are centralized in the `AppConfig` dataclass:

| Category | Parameter | Range | Default |
|----------|-----------|-------|---------|
| Image | Max file size | — | 20 MB |
| Image | Max dimension | — | 600 px |
| Image | Min dimension | — | 50 px |
| Slicing | Layer count | 3–8 | 5 |
| Thickness | Per-panel | 0.2–10.0 mm | 2.0 mm |
| Frame | Border width | 5.0–8.0 mm | 6.0 mm |
| Bridge Strap | Width | 0.5–3.0 mm | 1.0 mm |
| Enclosure | Panel width | 50–500 mm | 150 mm |
| Enclosure | Slot tolerance (std) | 0.3–0.5 mm | 0.4 mm |
| Enclosure | Slot tolerance (adv) | 0.1–1.0 mm | 0.4 mm |
| Enclosure | Layer spacing | 2.0–5.0 mm | 3.0 mm |
| Enclosure | Front bezel | 1.0–5.0 mm | 2.0 mm |
| Enclosure | LED channel depth | — | 10.0 mm |
| Bilateral | d | — | 9 |
| Bilateral | sigmaColor | — | 75 |
| Bilateral | sigmaSpace | — | 75 |

### .env

Store API keys or secrets here. Added to `.gitignore` by default. No keys are required for local operation.

## Logging

Logs are written to both the console (INFO level) and `logs/shadowbox.log` (DEBUG level).

Format: `<timestamp> | <LEVEL> | <module> | <message>`

Key logged events:
- Pipeline stage entry/exit (INFO)
- Image dimensions, file sizes, slice counts (DEBUG)
- Recoverable issues and fallback behavior (WARNING)
- Operation failures with tracebacks (ERROR)
- Unrecoverable application errors (CRITICAL)

## Export Format

The exported ZIP archive contains:

```
shadowbox_<filename>_<YYYYMMDD_HHMMSS>.zip
├── layer_01_front.stl
├── layer_02.stl
├── layer_03.stl
├── ...
├── layer_NN_back.stl
├── shadowbox_enclosure.stl
├── shadowbox_top_lid.stl
└── README_3DPRINT.txt
```

The `README_3DPRINT.txt` includes:
- Source filename and generation timestamp
- Recommended print settings (layer height, nozzle, infill, material)
- Per-panel thickness values
- Numbered assembly sequence (back-to-front insertion order)

## Known Limitations

- **Memory target**: < 2 GB resident for 8-panel worst case at 600×600 input. Achieved via mesh decimation for previews and 600px max input cap.
- **Headless only**: No GPU or X11 display server required. Uses `opencv-python-headless` and Plotly WebGL (browser-side rendering).
- **Single process**: Runs as a single Python process. No multiprocessing for the target workload.
- **600px max input**: Images are downscaled proportionally to keep max dimension at 600px.
- **Response time**: UI updates target ~2 seconds but may exceed this on complex 8-panel configurations with limited CPU.
- **Browser tab**: Shutdown terminates the server process; the browser tab remains open.

## Deployment

The application is designed for minimal container environments (Hugging Face Spaces, Streamlit Community Cloud):

- **CPU**: 1–2 vCPU sufficient
- **RAM**: < 2 GB resident
- **No GPU** or X11 dependencies
- **No native display** libraries required

```bash
streamlit run app.py --server.port 8501 --server.headless true
```

## Running Tests

```bash
conda activate shadowbox
pytest tests/ -v
```

## License

All rights reserved.
