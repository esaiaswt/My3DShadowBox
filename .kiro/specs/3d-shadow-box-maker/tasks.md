# Implementation Tasks

## Task 1: Project Scaffolding and Configuration

**Requirements:** R19, R20, DD-9, DD-10
**Design Reference:** Module Structure, config.py, logger_config.py

### Steps:
1. Create directory structure: `modules/`, `logs/`
2. Create `config.py` with the `AppConfig` dataclass containing all constants, ranges, and defaults
3. Create `modules/__init__.py`
4. Create `modules/logger_config.py` with dual-handler logging setup (console INFO + file DEBUG)
5. Create `.env` file (empty placeholder with comments)
6. Create `.gitignore` with `.env`, `logs/`, `__pycache__/`, `*.pyc`, `.streamlit/`
7. Create `requirements.txt` with all pip dependencies (streamlit, opencv-python-headless, numpy, pillow, shapely, trimesh, plotly, psutil, python-dotenv)
8. Create `README.md` with project overview, setup instructions (Anaconda shadowbox env, Python 3.11), and run command

### Acceptance Criteria:
- [x] Running `pip install -r requirements.txt` in a clean Python 3.11 env succeeds
- [x] Logger writes to both console and `logs/shadowbox.log`
- [x] `.env` is listed in `.gitignore`
- [x] All config constants match values defined in requirements

---

## Task 2: Image Upload and Validation Module

**Requirements:** R1
**Design Reference:** modules/image_processor.py — validate_and_load()

### Steps:
1. Create `modules/image_processor.py`
2. Implement `validate_and_load(uploaded_file)` function:
   - Check file size ≤ 20 MB
   - Attempt decode with Pillow; reject if not PNG/JPG/WEBP
   - Check min dimension ≥ 50 px
   - Flatten RGBA alpha over white background
   - Downscale to max 600px preserving aspect ratio
   - Return RGB numpy array and error string
3. Add logging at INFO (upload accepted) and ERROR (validation failure) levels
4. Add DEBUG logging for image dimensions and file size

### Acceptance Criteria:
- [x] PNG, JPG, WEBP files load successfully
- [x] Files > 20 MB are rejected with descriptive error
- [x] Non-image files are rejected with format listing
- [x] Images < 50px minimum dimension are rejected
- [x] RGBA images are flattened to RGB over white
- [x] Images > 600px max dimension are downscaled proportionally

---

## Task 3: Image Preprocessing Module

**Requirements:** R2
**Design Reference:** modules/image_processor.py — preprocess()

### Steps:
1. Add `preprocess(image: np.ndarray) -> np.ndarray` to `image_processor.py`
2. Apply `cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)`
3. Convert filtered BGR to grayscale using `cv2.cvtColor` with `COLOR_RGB2GRAY`
4. Verify output dimensions match input
5. Decorate with `@st.cache_data`
6. Add INFO logging at entry/exit with image dimensions

### Acceptance Criteria:
- [x] Output is single-channel uint8 (0–255)
- [x] Output dimensions equal input dimensions
- [x] Cached results returned on identical input
- [x] Bilateral filter parameters match spec (d=9, sigmaColor=75, sigmaSpace=75)

---

## Task 4: Slicing Engine Module

**Requirements:** R3, R4
**Design Reference:** modules/slicing_engine.py

### Steps:
1. Create `modules/slicing_engine.py`
2. Implement `slice_layers(luminance_map, num_layers, invert)` with `@st.cache_data`
3. Implement equal-width cumulative threshold band algorithm:
   - band_width = 256 / N
   - For Dark=Foreground (invert=False): mask_i includes pixels < (i+1)*band_width
   - For Light=Foreground (invert=True): mask_i includes pixels > 255-(i+1)*band_width
4. Generate solid backplate (all-white mask) for Layer N
5. Return list of N binary masks (uint8, values 0 or 255)
6. Add INFO logging for slice count and DEBUG for threshold values

### Acceptance Criteria:
- [x] Returns exactly N binary masks
- [x] Last mask is always solid (backplate)
- [x] Dark=Foreground: darker pixels appear in earlier layers
- [x] Light=Foreground: brighter pixels appear in earlier layers
- [x] Masks are cumulative (each layer includes all previous regions)
- [ ] Cached results returned on identical input

---

## Task 5: Contour Extraction and Polygon Construction

**Requirements:** R6
**Design Reference:** modules/geometry_pipeline.py — extract_contours()

### Steps:
1. Create `modules/geometry_pipeline.py`
2. Implement `extract_contours(mask)` with `@st.cache_data`:
   - Use `cv2.findContours` with `RETR_CCOMP` and `CHAIN_APPROX_SIMPLE`
   - Discard contours with area < 4 pixels
   - Convert contours to Shapely Polygons respecting two-level hierarchy (exterior/holes)
   - Apply `buffer(0)` repair on invalid polygons
   - Discard polygons still invalid after repair (log WARNING)
   - Return empty GeometryCollection for layers with zero valid contours (log INFO)
3. Add DEBUG logging for contour counts per layer

### Acceptance Criteria:
- [x] Contours with area < 4px are discarded
- [x] Hierarchy correctly assigns holes to parent polygons
- [x] All returned polygons satisfy `polygon.is_valid == True`
- [x] Invalid polygons after buffer(0) repair are discarded with warning log
- [x] Empty layers produce empty geometry collection with info log

---

## Task 6: Outer Frame Bezel and Geometry Finalization

**Requirements:** R7
**Design Reference:** modules/geometry_pipeline.py — apply_frame_bezel()

### Steps:
1. Implement `apply_frame_bezel(polygons, border_width_mm, panel_width_mm, pixel_scale)`:
   - Compute outer rectangle dimensions (art bbox + 2× border)
   - Create outer frame as Shapely box
   - Create inner cutout (art region)
   - Union art polygons with frame border
   - Clip any art geometry exceeding inner frame edge
   - Return single panel polygon with consistent outer dimensions
2. Implement `compute_panel_dimensions(image_width_px, image_height_px, panel_width_mm, border_width_mm)`:
   - Calculate pixel_scale from width
   - Auto-calculate height from aspect ratio
   - Return (total_width_mm, total_height_mm, pixel_scale)
3. Add INFO logging with resulting panel dimensions

### Acceptance Criteria:
- [x] All panels share identical outer X × Y dimensions
- [x] Art geometry is clipped to inner frame edge
- [x] Border width correctly adds to both sides
- [x] Height auto-calculates from image aspect ratio per DD-2

---

## Task 7: Floating Island Detection and Bridge Strap Generation

**Requirements:** R8, DD-3
**Design Reference:** modules/geometry_pipeline.py — detect_floating_islands(), generate_bridge_strap()

### Steps:
1. Implement `detect_floating_islands(panel_polygon, frame_polygon)`:
   - Identify interior polygons with no shared edge/vertex with outer frame
   - Return list of dicts: {polygon, centroid, area}
2. Implement `generate_bridge_strap(island, frame, all_polygons, strap_width_mm)`:
   - Find closest point on island perimeter to frame
   - Create rectangular strap geometry (configurable width)
   - Check for intersection with other polygons
   - If intersecting: apply Nearest-N Frame Points algorithm (4 closest frame points, skip first, try remaining 3)
   - Return strap polygon or None if all attempts fail
3. Implement `apply_island_decisions(panel_polygon, islands, decisions, strap_width_mm)`:
   - For each island: apply bridge strap, remove, or flag for manual review
   - Return modified panel polygon
4. Add WARNING logging for islands flagged for manual review

### Acceptance Criteria:
- [x] Floating islands correctly identified (no shared boundary with frame)
- [x] Bridge straps connect island to nearest frame point
- [x] Nearest-N rerouting tries 3 alternative frame points on intersection
- [x] Islands flagged for manual review after 3 failed rerouting attempts
- [x] Removed islands are deleted without affecting other geometry

---

## Task 8: Mesh Extrusion Module

**Requirements:** R9
**Design Reference:** modules/mesh_engine.py

### Steps:
1. Create `modules/mesh_engine.py`
2. Implement `extrude_panel(polygon, thickness_mm)` with `@st.cache_data`:
   - Use `trimesh.creation.extrude_polygon(polygon, height=thickness_mm)`
   - Verify `mesh.is_watertight == True`
   - If not watertight: attempt `trimesh.repair.fix_normals()`, `trimesh.repair.fill_holes()`
   - Log ERROR if still not valid after repair
   - Handle MultiPolygon: extrude each, concatenate with `trimesh.util.concatenate`
3. Implement `decimate_for_preview(mesh, target_faces)`:
   - Simplify mesh for Plotly preview
   - Cap at per-panel face budget (50000 / num_panels)
4. Add INFO logging for vertex/face counts and watertight status

### Acceptance Criteria:
- [x] Extruded meshes are watertight and manifold
- [x] Repair is attempted on invalid meshes
- [x] Multi-region panels produce single combined mesh
- [x] Decimated previews respect face budget
- [ ] Cached results returned on identical input

---

## Task 9: Parametric Enclosure Generator

**Requirements:** R10, R11, DD-1, DD-6
**Design Reference:** modules/enclosure_generator.py

### Steps:
1. Create `modules/enclosure_generator.py`
2. Implement `generate_enclosure(...)` returning (housing_mesh, lid_mesh):
   - Compute total depth from formula: front_lip + Σ(thickness_i + slot_tolerance) + (N-1)*spacing + back_wall + (led_depth if enabled)
   - Create outer shell box
   - Subtract interior cavity using trimesh boolean difference
   - Create slot grooves at calculated positions (panel thickness + slot tolerance)
   - Add rail channels on top edges for lid
   - If LED enabled: subtract rear channel + cable cutout
   - Ensure no overhang > 45°
3. Implement lid generation:
   - Flat plate with tongue rails matching housing channels
4. Validate both meshes are watertight/manifold
5. Add INFO logging for enclosure dimensions and slot positions

### Acceptance Criteria:
- [x] Housing internal dimensions match panel size + 2× wall thickness
- [x] Slot widths equal panel thickness + configured tolerance
- [x] Total depth matches formula calculation
- [x] LED channel included only when toggle is ON
- [x] Both meshes are watertight and manifold
- [x] No overhang angles exceed 45° from vertical

---

## Task 10: Visualization Module

**Requirements:** R12, R13, DD-8
**Design Reference:** modules/visualization.py

### Steps:
1. Create `modules/visualization.py`
2. Implement `render_2d_previews(masks, num_layers)`:
   - Display binary masks side-by-side using `st.columns`
   - Label each with layer number and luminance range
   - Handle zero-layer edge case with info message
3. Implement `render_3d_exploded(meshes, max_thickness)`:
   - Create Plotly figure with go.Mesh3d per panel
   - Position panels along Z with spacing = max_thickness × 2.5
   - Assign distinct colors from perceptually uniform colormap
   - Single panel: render at Z=0, no spacing
   - Use decimated meshes (from mesh_engine.decimate_for_preview)
   - Configure Plotly layout for rotation/zoom/pan
4. Return figure for `st.plotly_chart` rendering

### Acceptance Criteria:
- [x] 2D previews show correct binary masks with labels
- [x] 3D view renders without OpenGL/X11 dependencies
- [x] Adjacent panels have visually distinct colors
- [x] User can rotate, zoom, pan the 3D scene
- [x] Single panel rendered at Z=0 without spacing
- [x] Preview meshes are decimated (≤50k total faces)

---

## Task 11: Export Manager Module

**Requirements:** R15, DD-4, DD-5
**Design Reference:** modules/export_manager.py

### Steps:
1. Create `modules/export_manager.py`
2. Implement `generate_zip(panel_meshes, enclosure_mesh, lid_mesh, thicknesses, original_filename, progress_callback)`:
   - Create in-memory ZIP file using `io.BytesIO` + `zipfile.ZipFile`
   - Add panel STLs with naming: `layer_01_front.stl`, `layer_02.stl`, ... `layer_NN_back.stl`
   - Add `shadowbox_enclosure.stl` and `shadowbox_top_lid.stl`
   - Generate and add `README_3DPRINT.txt` with print settings and assembly sequence
   - Call progress_callback for each file added
   - Name ZIP: `shadowbox_<filename>_<YYYYMMDD_HHMMSS>.zip`
3. Implement `generate_readme_3dprint(thicknesses, original_filename)`:
   - Format layer heights, nozzle size, assembly sequence
4. Add INFO logging for export start/completion and file count

### Acceptance Criteria:
- [x] ZIP contains correct number of STL files (N panels + enclosure + lid)
- [x] Layer naming follows DD-4 convention
- [x] ZIP filename follows DD-5 convention
- [x] README_3DPRINT.txt contains assembly sequence and print settings
- [x] Progress callback called once per file
- [x] Failed export displays error identifying failed step

---

## Task 12: Shutdown Module

**Requirements:** R18, DD-9
**Design Reference:** modules/shutdown.py

### Steps:
1. Create `modules/shutdown.py`
2. Implement `shutdown_app()`:
   - Log WARNING for shutdown request
   - Display `st.warning("Shutting down...")`
   - Sleep 0.5s
   - Get PID via `os.getpid()`
   - Terminate via `psutil.Process(pid).terminate()`
   - Catch exception: log ERROR, call `os._exit(0)`
3. No keyboard dependency (per DD-9)

### Acceptance Criteria:
- [x] Shutdown terminates the Streamlit process
- [x] Warning message displayed before termination
- [x] Fallback to os._exit(0) on failure
- [x] No keyboard library dependency

---

## Task 13: Main Application — Sidebar and Layout

**Requirements:** R16, R5, R11, DD-2
**Design Reference:** app.py — Sidebar Control Groups, Session State Keys

### Steps:
1. Create `app.py` with Streamlit page config (`wide` layout, page title)
2. Initialize all `st.session_state` keys with defaults from AppConfig
3. Implement sidebar control groups:
   - **Image Settings**: depth inversion radio button
   - **Slicing**: panel count slider (3–8, default 5)
   - **Panel Geometry**: uniform thickness slider, advanced mode toggle with per-layer sliders, border width slider, bridge strap width slider
   - **Enclosure**: width number_input, height display (read-only), swap button, air gap slider, bezel depth slider, slot tolerance slider (standard range), advanced tolerance toggle (extended range + warning), LED channel checkbox
   - **Actions**: Shutdown button
4. Implement main area layout: upload widget, preview placeholder, 3D view placeholder, export button

### Acceptance Criteria:
- [x] All controls in sidebar, grouped with headers
- [x] Main area contains only upload, previews, 3D view, export
- [x] Session state persists across re-runs
- [x] Height auto-calculates from width and image aspect ratio
- [x] Swap button switches between width/height input mode
- [x] Advanced tolerance shows warning label
- [x] Shutdown button positioned after all controls

---

## Task 14: Main Application — Pipeline Orchestration

**Requirements:** R3, R4, R14, R17, R21, DD-7, DD-10
**Design Reference:** app.py — Pipeline Stages and Triggers, Cache Invalidation Rules

### Steps:
1. Implement pipeline orchestration logic in `app.py`:
   - On image upload: validate → preprocess → store in session_state
   - On slicing param change: re-slice → update masks in session_state
   - On geometry param change: re-extract contours → rebuild geometry → update session_state
   - On thickness change: re-extrude meshes → update session_state
   - On enclosure param change: regenerate enclosure → update session_state
2. Implement progress feedback:
   - Wrap contour extraction in progress bar (per panel)
   - Wrap mesh extrusion in progress bar (per panel)
   - Wrap export in progress bar (per file)
3. Implement Floating Island UI:
   - Display detected islands per layer with centroid/area
   - Per-island toggle: bridge strap / remove / manual review flag
4. Integrate all module calls with error handling pattern
5. Implement export button: generate ZIP, provide `st.download_button`

### Acceptance Criteria:
- [x] Full pipeline executes end-to-end from upload to export
- [x] Parameter changes only recompute affected downstream stages
- [x] Progress bars display during contour extraction, extrusion, and export
- [x] Floating Island UI allows per-island decisions
- [x] Export produces downloadable ZIP via st.download_button
- [x] Errors display in UI and preserve previous state
- [x] Session state persists uploaded image and computed results

---

## Task 15: Integration Testing and README

**Requirements:** R20, R19
**Design Reference:** Deployment Notes, Error Handling Strategy

### Steps:
1. Run full application end-to-end with test images:
   - Small PNG (100×100), large WEBP (1200×800), RGBA PNG, JPG silhouette
   - Verify all pipeline stages complete without error
2. Test edge cases:
   - Minimum layer count (3), maximum layer count (8)
   - Minimum thickness (0.2 mm), maximum thickness (10.0 mm)
   - Image with no contrast (single color) → verify empty layer handling
   - Very small contours (< 4px) → verify filtering
3. Verify memory usage stays under 2 GB for 8-panel, 600×600 image
4. Verify no GPU/X11 imports in dependency chain
5. Test shutdown button terminates process
6. Update `README.md` with:
   - Feature list matching all implemented requirements
   - Screenshots/usage flow description
   - Full setup instructions (conda env, pip install, run command)
   - Known limitations and deployment notes

### Acceptance Criteria:
- [x] Application runs without error on test images
- [x] Edge cases handled gracefully with appropriate messages
- [x] Memory stays under 2 GB for worst case
- [x] No GPU/X11 dependencies in import chain
- [x] README accurately documents all features and setup
