# Requirements Document

## Introduction

A browser-based 3D Shadow Box generation suite deployed on Streamlit that converts uploaded 2D illustrations, silhouettes, or photos into customizable 3D-printable depth panels with an automatically generated parametric slotted enclosure box. The system targets headless container environments (Hugging Face Spaces / Streamlit Community Cloud) with strict memory constraints (1–2 vCPU, 2–4 GB RAM, no GPU/X11).

## Glossary

- **Application**: The Streamlit-based 3D Shadow Box Maker web application
- **Image_Processor**: The subsystem responsible for ingesting, validating, and preprocessing uploaded images
- **Slicing_Engine**: The subsystem that segments luminance maps into discrete depth layers using cumulative threshold slicing
- **Geometry_Pipeline**: The subsystem that converts 2D contour data into 3D-printable Shapely polygons and Trimesh meshes
- **Enclosure_Generator**: The subsystem that programmatically creates parametric slotted housing STL files matching the active panel configuration
- **Visualization_Engine**: The subsystem rendering 2D layer previews and interactive 3D exploded views via Plotly
- **Export_Manager**: The subsystem responsible for packaging all STL files and documentation into a downloadable ZIP archive
- **Panel**: A single extruded 3D layer representing one depth slice of the shadow box artwork
- **Backplate**: The rearmost panel (Layer N) which defaults to a solid diffuser surface
- **Enclosure**: The two-part 3D-printable housing (main slotted body + top lid) that holds all panels in alignment
- **Floating_Island**: An interior shape geometry disconnected from the outer frame border that would result in unsupported mid-air geometry during 3D printing
- **Bridge_Strap**: A thin connecting geometry automatically generated to anchor Floating Islands to the outer frame
- **LED_Channel**: A rear routing channel in the enclosure for mounting a 10 mm LED strip with a power cable cutout
- **Slot_Tolerance**: The additional clearance added to each panel slot width to account for 3D printing dimensional variance (default: +0.4 mm)

## Design Decisions

The following decisions were resolved during requirements analysis and govern implementation:

### DD-1: Slot Tolerance Range

The standard UI exposes a slot tolerance range of **0.3–0.5 mm** (step 0.05 mm, default 0.4 mm). An advanced mode toggle unlocks the extended range of **0.1–1.0 mm** with a warning label indicating that extreme values may produce unusable prints. This reconciles the ranges stated in Requirements 10 and 11.

### DD-2: Image Aspect Ratio to Physical Dimensions

Physical panel dimensions are **locked to the source image aspect ratio**. The user sets the panel **width** (50–500 mm, step 1 mm), and the height auto-calculates from the image's aspect ratio. A "swap" button allows the user to set height instead (useful for portrait images). Both computed dimensions are displayed clearly in the sidebar.

### DD-3: Bridge Strap Rerouting Algorithm

When a direct Bridge Strap path intersects another polygon, the system uses a **Nearest-N Frame Points** algorithm:
1. Compute the 4 closest frame boundary points to the Floating Island (sorted by Euclidean distance).
2. The first candidate (shortest path) is the one that already failed.
3. Try the remaining 3 candidates in distance order.
4. If all 3 rerouting attempts produce intersecting paths, flag the island for manual review.

### DD-4: Layer STL Naming Convention

Exported panel STL files follow this naming:
- First layer: `layer_01_front.stl`
- Intermediate layers: `layer_02.stl`, `layer_03.stl`, etc.
- Last layer: `layer_NN_back.stl`

Only the first and last layers receive descriptive suffixes. NN is zero-padded to two digits.

### DD-5: ZIP Archive Naming

The exported ZIP archive is named: `shadowbox_<original_filename>_<YYYYMMDD_HHMMSS>.zip`
Example: `shadowbox_dragon_20260819_143022.zip`

### DD-6: LED Channel Toggle Default

The LED Channel option defaults to **OFF**. When enabled, a rear 10 mm LED channel with power cable cutout is included in the enclosure.

### DD-7: 2-Second UI Targets

The 2-second UI response targets stated in Requirements 3 and 7 are **aspirational goals**, not hard requirements. The application should be as responsive as possible within container resource limits, but exceeding 2 seconds on complex operations (e.g., 8-panel re-slice on 1 vCPU) is acceptable.

### DD-8: Memory and Preview Mitigations

- The Plotly 3D preview uses **decimated meshes** (capped at ~50k total faces across all panels) to keep HTML payload under 5 MB and memory usage manageable.
- Full-resolution meshes are preserved for STL export.
- Target: total resident memory under 2 GB for 8-panel worst case at 600×600 input.

### DD-9: Shutdown Implementation

The shutdown mechanism uses `psutil.Process.terminate()` and `os._exit(0)` as fallback. The `keyboard.press_and_release("ctrl+w")` call is **omitted** because it requires root privileges on Linux and does not function in headless container environments. The browser tab remains open but the server process terminates.

### DD-10: Session State Persistence

All uploaded images, derived state (luminance maps, layer masks, meshes), and user parameter selections are stored in `st.session_state` to survive Streamlit's re-run behavior. Parameter changes do not cause loss of the loaded image or previously computed results.

## Requirements

### Requirement 1: Image Upload and Validation

**User Story:** As a user, I want to upload 2D images in common formats, so that I can use them as source artwork for shadow box generation.

#### Acceptance Criteria

1. WHEN a user uploads a file, THE Image_Processor SHALL accept PNG, JPG, and WEBP image formats with a maximum file size of 20 MB
2. WHEN an uploaded image contains an RGBA alpha channel, THE Image_Processor SHALL flatten the alpha channel over a solid white background
3. WHEN an uploaded image has a maximum dimension exceeding 600 pixels, THE Image_Processor SHALL downscale the image so that the maximum dimension equals 600 pixels while preserving the aspect ratio
4. IF an uploaded file is not a valid PNG, JPG, or WEBP image or is a corrupted file that cannot be decoded, THEN THE Application SHALL display an error message indicating the detected file type and listing the accepted formats (PNG, JPG, WEBP)
5. IF an uploaded file exceeds 20 MB, THEN THE Application SHALL reject the upload and display an error message indicating the file size and the 20 MB limit
6. IF an uploaded image has a minimum dimension (width or height) below 50 pixels, THEN THE Application SHALL reject the upload and display an error message indicating that the image is too small and stating the 50-pixel minimum dimension requirement

### Requirement 2: Image Preprocessing

**User Story:** As a user, I want my uploaded image to be automatically preprocessed for optimal contour extraction, so that the resulting shadow box panels have clean silhouette boundaries.

#### Acceptance Criteria

1. WHEN an image passes validation, THE Image_Processor SHALL apply cv2.bilateralFilter with parameters d=9, sigmaColor=75, sigmaSpace=75 to the image
2. WHEN bilateral filtering is complete, THE Image_Processor SHALL convert the filtered image into a single-channel 8-bit grayscale luminance map with pixel values in the range 0–255, using the standard luminance formula (weighted sum of RGB channels)
3. WHEN preprocessing is complete, THE Image_Processor SHALL produce an output luminance map with the same width and height (in pixels) as the input image

### Requirement 3: Depth Inversion Mode

**User Story:** As a user, I want to toggle between "Dark = Foreground" and "Light = Foreground" depth modes, so that I can process both standard silhouettes and lithophane/glow-style artwork.

#### Acceptance Criteria

1. THE Application SHALL provide a depth inversion toggle with two modes: "Dark = Foreground" (standard silhouette) and "Light = Foreground" (lithophane/glow style), defaulting to "Dark = Foreground" on application start
2. WHEN the user selects "Dark = Foreground" mode, THE Slicing_Engine SHALL assign layers such that pixels with lower luminance values (closer to 0) are placed on nearer foreground layers and pixels with higher luminance values (closer to 255) are placed on farther background layers
3. WHEN the user selects "Light = Foreground" mode, THE Slicing_Engine SHALL assign layers such that pixels with higher luminance values (closer to 255) are placed on nearer foreground layers and pixels with lower luminance values (closer to 0) are placed on farther background layers
4. WHEN the user changes the depth inversion mode while an image is loaded, THE Application SHALL re-slice the image using the newly selected mode and update the preview (aspirational target: within 2 seconds; acceptable to exceed on complex configurations)
5. THE Application SHALL visually indicate the currently active depth inversion mode in the toggle control at all times

### Requirement 4: Dynamic Layer Slicing

**User Story:** As a user, I want to configure the number of depth layers, so that I can control the complexity and depth resolution of my shadow box.

#### Acceptance Criteria

1. THE Application SHALL provide a panel count selector allowing the user to choose between 3 and 8 layers (inclusive), with a default value of 5 layers on initial load
2. WHEN the user sets a panel count of N, THE Slicing_Engine SHALL segment the luminance map into exactly N depth layers by dividing the 0–255 luminance range into N equal-width cumulative threshold bands
3. WHEN the user sets a panel count of N, THE Slicing_Engine SHALL assign Layer N (the rearmost layer) as a solid Backplate that contains no cutouts and covers the full panel area
4. IF the user changes the panel count and no luminance map has been loaded, THEN THE Application SHALL disable the slicing operation and display a message indicating that an image must be loaded first

### Requirement 5: Panel Thickness Configuration

**User Story:** As a user, I want to control the thickness of my shadow box panels, so that I can optimize for different 3D printing setups and visual effects.

#### Acceptance Criteria

1. THE Application SHALL provide a default uniform thickness slider with a range of 0.2 mm to 10.0 mm, a step increment of 0.2 mm, and an initial default value of 2.0 mm, applying the same thickness value to all panels
2. THE Application SHALL provide an advanced mode enabling individual thickness overrides per layer, each constrained to the same 0.2 mm to 10.0 mm range with a 0.2 mm step increment
3. WHILE in default mode, WHEN the user adjusts the uniform thickness slider, THE Geometry_Pipeline SHALL apply the selected thickness to all N panels and update the enclosure slot widths to match the new thickness within the same interaction cycle
4. WHILE in advanced mode, WHEN the user adjusts a per-layer thickness control, THE Geometry_Pipeline SHALL apply the specified thickness only to the corresponding panel and update its enclosure slot width accordingly
5. WHEN the user switches from advanced mode to default mode, THE Application SHALL reset all per-layer thickness values to the current uniform thickness slider value
6. IF the user attempts to set a thickness value outside the 0.2 mm to 10.0 mm range, THEN THE Application SHALL reject the input and display an error message indicating the permitted range

### Requirement 6: Contour Extraction and Geometry Construction

**User Story:** As a user, I want the system to accurately extract contours from each depth layer, so that my shadow box panels faithfully represent the original artwork.

#### Acceptance Criteria

1. WHEN a depth layer mask is generated, THE Geometry_Pipeline SHALL extract contour hierarchies using cv2.RETR_CCOMP topology mode and discard any contour whose enclosed area is fewer than 4 pixels
2. WHEN contours are extracted from a depth layer mask, THE Geometry_Pipeline SHALL convert each contour with 3 or more coordinate points into a Shapely Polygon geometry where exterior rings and interior hole rings are assigned according to the two-level hierarchy returned by cv2.RETR_CCOMP, and the resulting polygon satisfies `polygon.is_valid == True`
3. THE Geometry_Pipeline SHALL apply a buffer(0) self-intersection repair to every generated polygon whose `is_valid` property is False
4. IF a polygon remains invalid after buffer(0) repair, THEN THE Geometry_Pipeline SHALL discard that polygon and log a warning message indicating the affected depth layer index and contour index
5. IF a depth layer mask yields zero extractable contours after filtering, THEN THE Geometry_Pipeline SHALL produce an empty geometry collection for that layer and log an informational message indicating the layer index

### Requirement 7: Outer Frame Bezel

**User Story:** As a user, I want all panels to share an identical outer frame, so that they fit uniformly into the enclosure slots.

#### Acceptance Criteria

1. THE Geometry_Pipeline SHALL union all interior art geometry with a solid perimeter border to produce an outer rectangular footprint whose X dimension equals the art bounding-box width plus twice the configured border width, and whose Y dimension equals the art bounding-box height plus twice the configured border width, such that every panel in the same project shares identical outer X × Y dimensions
2. THE Application SHALL allow the user to configure the perimeter border width within the range of 5.0 mm to 8.0 mm in increments of 0.1 mm, with a default value of 6.0 mm
3. IF the interior art geometry extends beyond the computed outer footprint boundary, THEN THE Geometry_Pipeline SHALL clip the art geometry to the inner edge of the perimeter border so that the final panel outer dimensions remain unchanged
4. WHEN the user modifies the border width, THE Application SHALL recalculate and display the resulting outer panel dimensions (X × Y) (aspirational target: within 2 seconds; acceptable to exceed on complex configurations)

### Requirement 8: Floating Island Management

**User Story:** As a user, I want disconnected interior shapes to be handled automatically, so that my panels remain printable without unsupported mid-air geometry.

#### Acceptance Criteria

1. WHEN a panel geometry is processed, THE Geometry_Pipeline SHALL identify each interior polygon that shares no edge or vertex with the outer frame boundary and report it as a Floating Island in an itemized list including the island's centroid coordinates and area
2. WHEN Floating Islands are detected, THE Geometry_Pipeline SHALL generate a Bridge_Strap for each island as a rectangular connecting geometry with a configurable width (default 1.0 mm, minimum 0.5 mm, maximum 3.0 mm) linking the closest point on the island perimeter to the closest point on the outer frame perimeter by Euclidean distance
3. WHEN Floating Islands are detected, THE Application SHALL present the list of detected islands and allow the user to select, per island, whether to apply a Bridge_Strap connection or remove the island from the panel geometry
4. IF the user chooses to remove a Floating Island, THEN THE Geometry_Pipeline SHALL delete that island polygon from the panel geometry without modifying the outer frame or any other retained shapes
5. IF a generated Bridge_Strap would intersect another interior polygon, THEN THE Geometry_Pipeline SHALL apply the Nearest-N Frame Points rerouting algorithm: compute the 4 closest frame boundary points to the island (sorted by Euclidean distance), skip the failed first candidate, and attempt connection via the remaining 3 candidates in distance order. If all 3 rerouting attempts produce intersecting paths, flag the island for manual review.

### Requirement 9: Mesh Extrusion

**User Story:** As a user, I want each panel layer to be extruded into a valid 3D mesh, so that I can 3D print the resulting STL files without repair.

#### Acceptance Criteria

1. WHEN panel geometry is finalized (outer frame bezel applied and Floating Island handling complete), THE Geometry_Pipeline SHALL extrude each panel's 2D Shapely polygon into a 3D Trimesh object using trimesh.creation.extrude_polygon with the panel-specific thickness value along the Z-axis
2. THE Geometry_Pipeline SHALL verify each extruded mesh by confirming trimesh.is_watertight returns True, indicating the mesh is both watertight (no holes or gaps) and manifold (every edge shared by exactly two faces)
3. IF extrusion of a panel produces a mesh that fails the watertight/manifold validation check, THEN THE Geometry_Pipeline SHALL attempt automated repair using trimesh.repair utilities and display an error message identifying the affected layer if repair does not achieve a valid mesh
4. WHEN a panel layer contains multiple disjoint polygon regions after Floating Island handling, THE Geometry_Pipeline SHALL extrude each region independently and combine them into a single mesh per panel

### Requirement 10: Parametric Enclosure Generation

**User Story:** As a user, I want an automatically generated enclosure box that precisely fits my shadow box panels, so that I can 3D print a complete assembly.

#### Acceptance Criteria

1. WHEN panel geometries are finalized, THE Enclosure_Generator SHALL programmatically generate a slotted main housing STL (shadowbox_enclosure.stl) whose internal cavity width and height equal the maximum panel width and height (respectively) plus two times the configured Wall_Thickness (default: 2.0 mm) on each side
2. WHEN panel geometries are finalized, THE Enclosure_Generator SHALL generate a top lid STL (shadowbox_top_lid.stl) designed as a slide-in cap that mates with the main housing along rail channels running the full length of the enclosure opening
3. THE Enclosure_Generator SHALL calculate each internal slot width as the corresponding panel thickness plus the configured Slot_Tolerance (default mode: 0.3–0.5 mm range, step 0.05 mm, default +0.4 mm; advanced mode: 0.1–1.0 mm range with warning label)
4. THE Enclosure_Generator SHALL compute the total enclosure depth using the formula: Front_Lip (default: 1.5 mm) + Σ(Thickness_i + Slot_Tolerance) + [(N-1) × Layer_Spacing (default: 2.0 mm)] + Back_Wall (default: 2.0 mm) + LED_Channel_Depth (default: 10.0 mm, included only when LED Channel is enabled)
5. THE Enclosure_Generator SHALL construct the enclosure using constructive box primitives with no overhang angles exceeding 45 degrees from vertical, ensuring all geometry is printable on FDM printers without support material
6. WHEN the Enclosure_Generator produces an STL file, THE Enclosure_Generator SHALL output a manifold, watertight mesh with zero non-manifold edges and zero degenerate triangles

### Requirement 11: Enclosure Configuration Parameters

**User Story:** As a user, I want to fine-tune enclosure dimensions and tolerances, so that the housing fits my specific printer and panel setup.

#### Acceptance Criteria

1. THE Application SHALL allow the user to configure panel width within the range of 50 mm to 500 mm with a step precision of 1 mm; panel height SHALL be auto-calculated from the source image aspect ratio and displayed as a read-only value; a "swap" button SHALL allow the user to set height instead (with width auto-calculated)
2. THE Application SHALL provide a slot clearance tolerance control: default mode range 0.3–0.5 mm (step 0.05 mm, default 0.4 mm); an advanced mode toggle unlocks 0.1–1.0 mm range with a warning label indicating extreme values may produce unusable prints
3. THE Application SHALL allow the user to configure inter-panel air gap within the range of 2.0 mm to 5.0 mm, with a step precision of 0.5 mm and a default value of 3.0 mm
4. THE Application SHALL provide an LED Channel toggle (default: OFF); WHEN enabled, THE Enclosure_Generator SHALL include a rear 10 mm LED_Channel with power cable cutout in the enclosure design
5. THE Application SHALL allow the user to configure the front retaining bezel depth within the range of 1.0 mm to 5.0 mm, with a step precision of 0.5 mm and a default value of 2.0 mm
6. IF the user enters a value outside the defined range for any enclosure parameter, THEN THE Application SHALL reject the input, retain the previous valid value, and display an error message indicating the acceptable range

### Requirement 12: 2D Layer Preview

**User Story:** As a user, I want to visually inspect individual extracted depth layers before generating 3D meshes, so that I can verify the slicing quality and adjust parameters.

#### Acceptance Criteria

1. WHEN depth layers are generated, THE Visualization_Engine SHALL display a 2D binary mask preview (white for included regions, black for excluded regions) for each extracted layer, arranged side-by-side, with each preview labeled by its layer number and depth range
2. WHEN the user changes slicing parameters (panel count or depth inversion), THE Visualization_Engine SHALL update the 2D layer previews to reflect the new segmentation (aspirational target: within 3 seconds; acceptable to exceed on complex configurations)
3. IF depth layer generation produces zero layers, THEN THE Visualization_Engine SHALL display an informational message indicating that no layers were generated and prompting the user to adjust parameters

### Requirement 13: Interactive 3D Exploded View

**User Story:** As a user, I want an interactive 3D preview of all panels in an exploded arrangement, so that I can visualize the depth composition before exporting.

#### Acceptance Criteria

1. WHEN panel meshes are generated, THE Visualization_Engine SHALL render an interactive 3D exploded view using Plotly go.Mesh3d, positioning each panel along the Z-axis in its depth order with a uniform spacing of at least 2× the maximum panel thickness between consecutive layers; preview meshes SHALL be decimated to a combined maximum of ~50k faces to keep memory and HTML payload manageable
2. THE Visualization_Engine SHALL operate without any headless OpenGL or X11 dependencies, relying solely on browser-side WebGL rendering to ensure compatibility on minimal Linux containers without GPU or display server access
3. WHILE the 3D exploded view is displayed, THE Visualization_Engine SHALL allow the user to rotate, zoom, and pan the scene via mouse or trackpad input within the Streamlit browser interface
4. WHEN panel meshes are generated, THE Visualization_Engine SHALL assign a visually distinct color to each panel layer so that adjacent panels are distinguishable without relying on spacing alone
5. WHEN only a single panel mesh is generated, THE Visualization_Engine SHALL render it as a single 3D mesh at Z-position 0 without exploded spacing

### Requirement 14: Performance and Caching

**User Story:** As a user, I want the application to remain responsive when I adjust UI controls, so that unrelated parameter changes do not trigger expensive recomputations.

#### Acceptance Criteria

1. THE Application SHALL apply @st.cache_data to contour extraction and mesh extrusion functions, keyed on their input arguments
2. WHEN the user modifies a UI parameter that is not an input argument to a cached function, THE Application SHALL return the previously computed result from cache and complete the UI update (aspirational target: within 2 seconds on a 1-2 vCPU container)
3. WHEN a cached function is invoked with input arguments that differ from any previously cached call, THE Application SHALL execute the full computation and cache the new result before returning
4. IF a cached computation fails on first invocation, THEN THE Application SHALL display an error message indicating the failure and SHALL NOT cache the failed result

### Requirement 15: ZIP Export Package

**User Story:** As a user, I want to download all generated STL files and documentation in a single ZIP archive, so that I have everything needed to 3D print and assemble the shadow box.

#### Acceptance Criteria

1. WHEN the user triggers export, THE Export_Manager SHALL generate a ZIP archive named `shadowbox_<original_filename>_<YYYYMMDD_HHMMSS>.zip` containing individual panel STLs named `layer_01_front.stl` for the first layer, `layer_02.stl` through `layer_(N-1).stl` for intermediate layers, and `layer_NN_back.stl` for the last layer, where NN is zero-padded to two digits
2. WHEN the user triggers export, THE Export_Manager SHALL include shadowbox_enclosure.stl and shadowbox_top_lid.stl in the ZIP archive
3. WHEN the user triggers export, THE Export_Manager SHALL include a README_3DPRINT.txt file containing specific layer height values in millimeters, nozzle size values in millimeters, and a numbered assembly sequence listing each panel and enclosure component in installation order
4. WHEN the ZIP archive has been successfully generated, THE Application SHALL display a download button that initiates the ZIP file download on a single click
5. IF the export process fails to generate the ZIP archive, THEN THE Export_Manager SHALL display an error message indicating which file or step caused the failure and preserve any previously generated STL files without modification
6. WHILE the ZIP archive is being generated, THE Application SHALL display a progress indicator showing the current step of the export process

### Requirement 16: Sidebar Controls Layout

**User Story:** As a user, I want all configuration controls organized in a sidebar, so that the main area remains focused on previews and output.

#### Acceptance Criteria

1. THE Application SHALL place all configuration controls in the Streamlit sidebar (st.sidebar) including: panel count slider, thickness controls, outer dimensions (width input + auto-calculated height display + swap button), slot tolerances (with advanced mode toggle), depth inversion toggle, border width, bridge strap width, and LED channel toggle, grouped by category with descriptive labels separating each group
2. THE Application SHALL display only the following elements in the main content area: image upload widget, 2D preview images, 3D visualization, and export action buttons — no parameter controls shall appear in the main content area
3. THE Application SHALL place the Shutdown App button in the Streamlit sidebar, positioned after all configuration controls, so it remains accessible without scrolling past main content

### Requirement 17: Progress Feedback

**User Story:** As a user, I want to see progress indicators during long-running operations, so that I know the application is working and not frozen.

#### Acceptance Criteria

1. WHILE the Geometry_Pipeline processes contour extraction, THE Application SHALL display a progress bar that advances once per panel processed and a status message showing the current panel number out of total panels and the operation name (e.g., "Extracting contours: panel 2 of 5")
2. WHILE the Geometry_Pipeline processes mesh extrusion, THE Application SHALL display a progress bar that advances once per panel processed and a status message showing the current panel number out of total panels and the operation name (e.g., "Extruding mesh: panel 3 of 5")
3. WHILE the Export_Manager generates the ZIP archive, THE Application SHALL display a progress bar that advances once per file added and a status message showing the current file number out of total files and the operation name (e.g., "Archiving: file 4 of 12")
4. IF an error occurs during a progress-tracked operation, THEN THE Application SHALL stop advancing the progress bar, display an error message indicating which step failed, and preserve any user inputs entered before the operation started

### Requirement 18: Application Shutdown

**User Story:** As a user, I want to gracefully shut down the application, so that I can terminate the Streamlit process cleanly.

#### Acceptance Criteria

1. THE Application SHALL display a Shutdown App button in the Streamlit sidebar
2. WHEN the user clicks the Shutdown App button, THE Application SHALL display a warning message indicating the application is shutting down
3. WHEN the user clicks the Shutdown App button, THE Application SHALL terminate the Streamlit process using psutil.Process.terminate() within 3 seconds of the button click
4. IF the termination process fails, THEN THE Application SHALL force exit using os._exit(0) so that no orphan process remains running

### Requirement 19: Logging

**User Story:** As a developer, I want comprehensive logging throughout the application, so that I can debug issues and monitor processing state.

#### Acceptance Criteria

1. THE Application SHALL configure Python's `logging` module to write log entries to both the console and a persistent log file, where each entry includes a timestamp, log level, module name, and message text
2. THE Application SHALL use log levels as follows: DEBUG for variable values and detailed diagnostic data, INFO for pipeline stage entry and exit, WARNING for recoverable issues and fallback behavior, ERROR for operation failures, and CRITICAL for unrecoverable application errors
3. THE Application SHALL log an INFO-level entry at the start and completion of each pipeline stage (image upload, preprocessing, slicing, geometry construction, mesh extrusion, enclosure generation, and export), including relevant contextual values such as file names, image dimensions, slice counts, vertex counts, or mesh sizes as applicable to that stage
4. IF an exception occurs during any pipeline stage, THEN THE Application SHALL log an ERROR-level entry that includes the stage name, the exception type, the exception message, and a traceback
5. THE Application SHALL log a DEBUG-level entry recording the values of key input parameters and intermediate state variables at function entry points within each pipeline stage

### Requirement 20: Deployment Compatibility

**User Story:** As a deployer, I want the application to run within strict container resource limits, so that it operates reliably on Hugging Face Spaces and Streamlit Community Cloud.

#### Acceptance Criteria

1. WHEN processing an 8-panel shadow box at maximum supported image resolution, THE Application SHALL consume no more than 2 GB of resident memory
2. WHEN deployed in a container without GPU hardware or X11 display server, THE Application SHALL start up and complete all shadow box generation operations without error
3. THE Application SHALL list opencv-python-headless (not opencv-python) as its OpenCV dependency in requirements.txt
4. THE Application SHALL include a requirements.txt file listing all pip dependencies such that running `pip install -r requirements.txt` in a clean Python 3.11 environment installs all packages needed to launch and operate the application without additional manual installation steps
5. THE Application SHALL not import or depend on any package that requires GPU drivers or native display libraries at runtime

### Requirement 21: Session State Management

**User Story:** As a user, I want my uploaded image and configuration to persist across UI interactions, so that adjusting a parameter does not lose my work.

#### Acceptance Criteria

1. WHEN a user uploads an image, THE Application SHALL store the validated image, luminance map, and all derived layer data in st.session_state so that subsequent UI re-runs do not require re-uploading
2. WHEN the user adjusts any configuration parameter, THE Application SHALL preserve all other session state values (uploaded image, other parameters, computed results that remain valid) without loss
3. WHEN a cached computation is invalidated by a parameter change, THE Application SHALL recompute only the affected pipeline stages and update the relevant session state entries while preserving unaffected state
