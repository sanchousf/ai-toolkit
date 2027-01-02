# CAD CLI Tools Reference (`ai-toolkit`)

This document outlines all command-line executables provided by the toolkit: `cad`, `cad-view`, `cad-save`, and `cad-bridge`.

---

> [!IMPORTANT]
> **Agent Operating Directive**:
> **Unless instructed otherwise you need to do all changes in memory and then ask if you should store latest changes to the file.**
> Leverage in-memory flags (`cad check --code`, `cad save --code ... --memory`, `cad --code`, and `cad-bridge push-code`) to validate and inspect changes before requesting confirmation to write files to disk.

---

## 1. Interactive 3D Viewer (`cad` or `cad-view`)

Launches the Dear PyGui desktop CAD viewport.

### Synopsis
```bash
cad [OPTIONS] [TARGET]
cad-view [OPTIONS] [TARGET]
```

`TARGET` can be:
- Path to a `.py` scene file (e.g. `cad scenes/assembly_demo.py`).
- Path to any 3D CAD or manufacturing file (`.3mf`, `.fbx`, `.stl`, `.obj`, `.ply`, `.glb`, `.gltf`, `.blend`), which loads the asset directly into a compliant scene with automatic camera framing.
- Path to a directory containing scenes (e.g. `cad scenes/`).
- Name of a scene registered in the scenes folder.

### Options
| Option | Short | Description |
| :--- | :--- | :--- |
| `--scene-file PATH` | `-f` | Direct path to a standalone scene `.py` script anywhere on disk. |
| `--scenes-dir PATH` | `-d` | Directory to discover and load scene scripts from (default: active workspace). |
| `--scene NAME` | `-s` | Initial scene class name to activate upon launch. |
| `--code CODE` | | In-memory Python scene code string, or `-` to read from standard input (zero files on disk). |
| `--opengl` | | Force hardware OpenGL 3.3+ offscreen Z-buffer rendering. |
| `--cpu` | | Force CPU Painter's algorithm software rendering (recommended for PRoot / Termux / WSL without GPU pass-through). |
| `--no-bridge` | | Disable automatic CollabBridge HTTP/REST server startup on port 8765. |
| `--bridge-port PORT` | | Port for CollabBridge HTTP/REST server (default: from config or 8765). |
| `--install-skill [DEST]` / `--install-skills [DEST]` | | Install bundled CAD agent skills (all bundled skills by default, or one via `--skill`). `DEST` is `workspace` (default), `global`, `print`, or a custom directory path. |
| `--skill NAME` | | Install only a specific bundled skill (e.g. `cad-tool`, `cad-rigging`). |
| `--all` / `--all-skills` | | Explicitly install all bundled CAD skills simultaneously. |
| `--list-skills` | | Print all bundled CAD skill names and exit. |
| `--agent AGENT` | | AI agent convention for `--install-skill`: `antigravity` (default), `claude`, `cursor`, `windsurf`, `copilot`. |
| `--folder-name NAME` | | Skill sub-folder override name for single-skill `--install-skill`. |
| `--slice` | | Enable live cross-section clipping plane on launch. |
| `--slice-axis AXIS` | | Slicing normal axis (`Z`: Layers/Horizontal, `X`: Side, `Y`: Front). Default: `Z`. |
| `--slice-offset MM` | `--slice-pos` | Cross-section plane offset in mm relative to selected object's center (default: `0.0`). |
| `--slice-flip` | | Flip direction of cross-section clipping plane normal. |
| `--solidify` | | Automatically detect and plug internal cavities/hollow spaces on launch. |
| `--help` | `-h` | Display command usage and available arguments. |

### Live Slicing & Cavity Solidify Inspector
- **Interactive Cross-Section Slicing**: Slices along `Z`, `X`, or `Y` axis with real-time positional scrubbing and step adjustments.
- **Hollow-Aware Capped Cuts**: Cut surfaces are capped with closed polygon fills while accurately preserving and showing hollow interior cavities.
- **Relative Bounding-Box Centering**: Slicing offset `0.0 mm` is relative to the center of the currently selected object or assembly group.
- **Solidify Cavity Plugging**: Detects enclosed interior void cavities and fuses solid plugs into an `SDFGroup` union, leaving all unselected parts unaffected.

### In-Memory Scenes & Multi-Scene Coexistence
- **Zero Disk Footprint**: Launching with `--code "..."` or piping `cat script.py | cad --code -` evaluates and renders Python scene code without writing temporary `.py` files.
- **Unified Scene Dropdown**: The UI dropdown selector (`combo_scene_select`) lists on-disk files alongside in-memory scenes prefixed with `[Memory] SceneName`.
- **New In-Memory Scene Button**: Clicking `+ New In-Memory Scene` in the viewer sidebar creates a new blank in-memory tab without disturbing any open files.
- **State Preservation**: Switching scenes seamlessly retains and isolates memory scenes and parameter tweaks.

### Multi-Format CAD File Management
- **Universal Save & Export**: The viewer sidebar features unified CAD file management supporting all major 3D and 2D CAD formats: **3MF**, **FBX**, **GLB**, **STL**, **OBJ**, **PLY**, **BLEND**, **GLTF**, **DXF**, and **SVG**.
- **Format Dropdown**: Select `AUTO` (auto-detects format from file extension) or force any explicit format (`3MF`, `FBX`, `GLB`, `STL`, `OBJ`, `PLY`, `BLEND`, `GLTF`, `DXF`, `SVG`). Changing the dropdown automatically updates the extension in the path input.
- **Browse Dialog**: Native file picker with color-coded extension filters for quickly locating any 3D mesh, 3MF package, FBX rig/model, Blender file, or scene script.
- **Save / Export**: Exports the active scene model to the target path with collision and locked-file fallback protection (e.g. if open in an external slicer).
- **Load / Import**: Loads any 3D CAD model (`.3mf`, `.fbx`, `.blend`, `.stl`, `.obj`, `.ply`, `.glb`, `.gltf`) or Python scene script directly into the viewport, resets the camera framing, and registers it as a selectable scene in the dropdown.

### Viewport Navigation & Keyboard Shortcuts

| Input | Action |
| :--- | :--- |
| **Left Click + Drag** | Orbit / Rotate camera around scene focal center. |
| **Right Click + Drag** | First-person look / pan-tilt camera in place (WASD + Q/E to fly). |
| **Middle Click + Drag** | Pan camera laterally in the view plane. |
| **Scroll Wheel** | Zoom camera smoothly in and out. |
| **Double Click Mesh** | Focus camera directly on the selected object. |
| **Key `R` or `Space`** | Reset camera to default isometric framing. |
| **Key `W`** | Toggle wireframe mesh overlay. |
| **Key `G`** | Toggle ground alignment grid. |
| **Key `A`** | Toggle coordinate axes gizmo (X: Red, Y: Green, Z: Blue). |
| **Key `M`** | Toggle interactive point-to-point 3D measurement calipers. |
| **Key `S`** | Toggle interactive dynamic cross-section slicing plane. |

---

## 2. Headless Exporter (`cad-save`)

Generates 3D models and exports them directly to disk without requiring a display server, X11, or GUI window.

### Synopsis
```bash
cad-save -f <SCENE_FILE> -o <OUTPUT_PATH> [OPTIONS]
```

### Common Commands
```bash
# Export STL directly from an in-memory Python script (zero files created on disk)
cad save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" -o output/model.stl

# Export from standard input pipeline
cat my_script.py | cad save --code - -o output/piped.stl --merge

# Exact 2-manifold CSG boolean union (no voxelization, instant via Manifold3D)
cad save -s assembly_demo -e output/model.stl --merge

# Volumetric SDF merge with smooth union and custom voxel size
cad save -s organic_demo -e output/model.stl --sdf-merge smooth_union --sdf-k 2.0 --voxel-size 0.2

# Export to GLB with colored materials and animations
cad save -s assembly.py -e output/assembly.glb

# Export scene to binary STL with printability analysis
# Export STL directly to memory without writing to disk (returns base64 JSON)
cad save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)" --memory --format stl --json

# Pipe raw binary STL directly to standard output
cad save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)" -o - --format stl > output.stl
```

### Options
| Option | Short | Default | Description |
| :--- | :--- | :--- | :--- |
| `--scene STEM / --scene-file PATH` | `-s`, `-f` | *auto* | Scene name stem or path to python scene file. |
| `--code CODE` | | `None` | In-memory Python scene code string, or `-` for stdin. |
| `--export PATH` / `--output PATH` | `-e`, `-o` | | Export CAD model (auto-detects STL, OBJ, 3MF, GLB, GLTF, PLY, FBX, STEP, IGES, BREP, DXF, SVG, BLEND). Pass `-` for stdout. |
| `--memory` / `--bytes` / `--to-bytes` | | `False` | Serialize CAD geometry directly to memory as raw bytes without writing to disk. |
| `--stdout` | | `False` | Stream raw binary/text export data directly to stdout stream (alias for `-o -`). |
| `--ascii` / `--ascii-stl` | | `False` | Export STL in human-readable ASCII format instead of default binary. |
| `--merge` / `--boolean-merge` | `-m` | `False` | **Exact 2-manifold CSG boolean union** via Manifold3D (lossless, zero voxelization, fast). |
| `--sdf-merge [OP]` | | `None` | Volumetric SDF merge via Marching Cubes (`union`, `smooth_union`, `difference`, `intersection`). |
| `--voxel-size MM` | | `0.5` | Voxel sampling step size in millimeters for SDF meshing (e.g. `0.2`, `0.08`). |
| `--sdf-k MM` | | `4.0` | Blend radius (k) in mm for `smooth_union`, `smooth_difference`. |
| `--format FMT` | | *auto* | Explicitly force format (`stl`, `obj`, `3mf`, `glb`, `gltf`, `ply`, `fbx`, `step`, `iges`, `brep`, `dxf`, `svg`, `blend`). Required if target is memory or stdout without extension. |
| `--progress` | | `True` | Render multi-stage Rich progress bar during processing (`--no-progress` to disable). |
| `--sdf-origin-mode M`| | `ground` | Origin alignment: `ground` (flush on Z=0) or `center` (centered at origin). |
| `--workers N` | | `auto` | Number of parallel worker threads for multi-threaded chunk meshing. |
| `--solidify` | | `False` | Detect internal enclosed cavities and plug with boolean union before export. |
| `--cavity-algorithm ALGO` | `--cavity-algo` | `manifold` | Cavity detection algorithm: `manifold` (exact B-Rep), `linear_slice` (ruled loft), or `step_slice` (staircase). |
| `--auto-cap` / `--no-auto-cap` | | `False` | Automatically cap boundary openings in manifold mode. Set `--no-auto-cap` when relying on targeted hole seals. |
| `--cavity-max-z MM` | `--max-coord` | `None` | Upper boundary coordinate cutoff along cavity slicing axis. |
| `--cavity-min-z MM` | `--min-coord` | `None` | Lower boundary coordinate cutoff along cavity slicing axis. |
| `--cavity-step MM` | | `0.5` | Slicing distance step in mm for slice-based detection. |
| `--plug-indices IDS` | `--plug-index` | `None` | Comma-separated list of 1-based cavity indices to plug (e.g. `1` or `1,3`). |
| `--cavity-min-vol MM3`| | `50.0` | Minimum cavity volume in mm³ to detect/plug. |
| `--cavity-axis AXIS` | | `Z` | Slicing axis for layer-based cavity detection (`Z`, `X`, `Y`). |
| `--image PATH` | `-i`, `-p` | `None` | Save a preview snapshot of the scene to an image file (`.png`, `.jpg`, `.webp`). |
| `--resolution WxH` | `--res` | `1920x1080`| Output image resolution (e.g. `1920x1080`, `1280x720`). |
| `--render-mode MODE` | `--mode` | `Shaded + Wireframe` | Shading mode: `Shaded + Wireframe`, `Shaded`, `Wireframe`. |
| `--background COLOR` | `--bg` | `dark` | Background color (`dark`, `slate`, `white`, `transparent`, `#RRGGBB`). |
| `--supersample N` | `--ssaa` | `2` | Anti-aliasing factor: `1` (fast), `2` (crisp), `4` (ultra). |
| `--show-bones` | | `False` | Overlay skeletal `Bone` diamond gizmos & joint pivots on the preview image. |
| `--xray-bones` | | `False` | Render translucent mesh with X-ray `Bone` gizmos overlaid on top for rig verification. |
| `--bone-labels` | | `False` | Draw bone names next to joint pivots when rendering bone gizmos. |
| `--views SPEC` | | `None` | Comma-separated views for a multi-view contact sheet (e.g. `front,side,iso`). |
| `--focus NAME` | | `None` | Object or bone name to frame tightly in the preview image (e.g. `Hand_L`). |
| `--param KEY=VAL` | | `[]` | Repeatable scene parameter override applied before model evaluation (e.g. `--param pose="Wave Hello"`). |
| `--analyze-print` | | `False` | Run printability diagnostics (watertight, volume, bounding box, bed fit). |
| `--json` | | `False` | Emit pure, machine-readable JSON output for automated agent tooling (includes `data_text` and `is_ascii: true` for text/ASCII formats, and `data_base64` for memory export). |

---

## 3. Collaboration Bridge (`cad-bridge`)

Provides an IPC WebSocket and HTTP REST bridge to communicate with, query, and manipulate a running CAD viewer instance programmatically.

### Synopsis
```bash
cad-bridge --port 8765
```

### REST API Endpoints

#### `GET /status`
Queries current viewport status, active scene name, and bounding box.
```json
{
  "active_scene": "Parametric Housing",
  "vertex_count": 482,
  "face_count": 960,
  "bounds": [[-30, -20, -12.5], [30, 20, 12.5]],
  "is_watertight": true
}
```

#### `POST /command`
Sends runtime commands to the active viewport:
```json
// Rotate camera 45 degrees around Z
{
  "action": "rotate_camera",
  "yaw": 45.0,
  "pitch": 0.0
}

// Update a scene parameter
{
  "action": "set_parameter",
  "param": "housing_len",
  "value": 75.0
}

// Trigger instant STL export
{
  "action": "export",
  "filepath": "output/remote_save.stl"
}
```

CLI subcommands also support `--json` (e.g. `cad-bridge scenes --json`, `cad-bridge selected --json`).

#### `GET /drawings`
Queries all active 3D scratchpad annotations, including stroke count, point count, 3D lengths, bounds, colors, and the available palette:
```json
{
  "stroke_count": 2,
  "active_stroke_color": [255, 69, 58, 255],
  "active_color_name": "red",
  "available_palette": {
    "yellow": [255, 215, 0, 255],
    "red": [255, 69, 58, 255],
    "green": [50, 215, 75, 255],
    "blue": [10, 132, 255, 255],
    "cyan": [0, 220, 255, 255],
    "purple": [191, 90, 242, 255],
    "orange": [255, 159, 10, 255],
    "white": [255, 255, 255, 255]
  },
  "strokes": [
    {
      "stroke_id": 1,
      "color": [255, 215, 0, 255],
      "color_rgba": [255, 215, 0, 255],
      "color_hex": "#FFD700",
      "color_name": "yellow",
      "point_count": 28,
      "length_mm": 64.2,
      "closed": false,
      "start_point": [-12.0, 5.0, 0.0],
      "end_point": [15.0, 32.0, 10.0],
      "points": [[-12.0, 5.0, 0.0], [15.0, 32.0, 10.0]],
      "bounds_min": [-12.0, 5.0, 0.0],
      "bounds_max": [15.0, 32.0, 10.0]
    }
  ]
}
```

#### `GET /scratchpad/color` & `POST /scratchpad/color`
- `GET /scratchpad/color`: Returns active stroke color name, RGBA tuple, and palette.
- `POST /scratchpad/color`: Sets active drawing color or retroactively recolors an existing stroke:
  ```json
  { "color": "green" }
  { "color": "#00FFCC", "stroke_index": 0 }
  ```

#### `POST /scratchpad/sweep` & `POST /scratchpad/polyline`
Converts 3D drawn strokes into persistent scene mesh objects:
```json
// Sweep stroke to 3D solid tube
{ "stroke_index": -1, "radius": 2.5, "segments": 16 }

// Convert stroke to PolylineModel
{ "stroke_index": -1, "thickness": 1.5 }
```

#### `GET /scene/code` & `POST /scene/code`
- `GET /scene/code`: Returns the Python source code of the active scene:
  ```json
  { "name": "in_memory_scene", "code": "from cad.scene import ..." }
  ```
- `POST /scene/code`: Injects or hot-reloads in-memory Python scene code into the running viewer with zero disk footprint:
  ```json
  {
    "code": "from cad.scene import BoxModel; model = BoxModel(30, 20, 10)",
    "name": "my_in_memory_part"
  }
  ```

#### `POST /scene/new`
Creates a brand-new blank in-memory scene tab in the viewer without overwriting or mutating any on-disk scenes:
```json
{
  "name": "Minecraft Fox"
}
```

### CLI Subcommands for In-Memory Scenes & Bridge IPC
```bash
# Query active scene and list all available scenes (on-disk and in-memory)
cad-bridge scenes
cad-bridge scenes --json

# Switch to a specific scene in the running viewer
cad-bridge scene "in_memory_fox"
cad-bridge scene "parametric_demo"

# Create a new isolated in-memory scene tab
cad-bridge new-scene "Minecraft Fox"

# Push in-memory scene Python code string into the active viewer
cad-bridge push-code "from cad.scene import CylinderModel; model = CylinderModel(10, 30)" my_part

# Pipe Python code from stdin into the active viewer
cat scene.py | cad-bridge push-code - my_part

# Fetch and print active scene's Python source code
cad-bridge code
cad-bridge code --json

# Inspect scene tree hierarchy
cad-bridge tree
cad-bridge tree --json

# Query latest runtime error or traceback
cad-bridge last-error
cad-bridge last-error --json

# Export active viewer scene to file or directly to memory as base64 JSON
cad-bridge export output/model.stl
cad-bridge export memory --format stl --json
```

### CLI Subcommands for Drawings & Annotations
```bash
# Query all annotations formatted with colored badge indicators
cad-bridge drawings

# Machine-readable drawings JSON
cad-bridge drawings --json

# Query current active stroke color and available palette
cad-bridge color

# Set active stroke color
cad-bridge color red
cad-bridge color "#3399FF"

# Recolor existing stroke by index (e.g. stroke #0 to green)
cad-bridge color green 0

# Clear all scratchpad drawings
cad-bridge clear-drawings

# Convert last stroke to a 3D swept solid CADPart (or specify index and radius)
cad-bridge sweep -1 2.5

# Convert stroke to a PolylineModel
cad-bridge polyline -1 1.5
```

### CLI Subcommands for Slicing & Cavity Solidify
```bash
# Toggle cross-section clipping plane
cad-bridge section Z 5.0          # Set horizontal slice at +5.0 mm
cad-bridge section X 0.0 --flip   # Set sagittal slice at 0.0 mm with inverted normal
cad-bridge section clear          # Disable clipping plane

# Solidify cavity / plug hollow space
cad-bridge solidify                                             # Solidify active model with boolean union
cad-bridge solidify --algorithm linear_slice --step 0.4         # Solidify using smooth ruled layer lofts
cad-bridge plug "Housing" --plug-only                           # Extract cavity plug only without merging
cad-bridge plug "Base" --plug-only --no-auto-cap --max-z 16.8   # Plug with targeted boundaries and preserved sockets
cad-bridge fill-cavity                                          # Alias for solidify

# Deep topology, anatomy scanning, cross-section centering, rig QA & X-ray screenshots
cad-bridge topology --json
cad-bridge slice-center 15.0,-2.0,110.0 Z --json          # Project surface hit to interior contour centroid
cad-bridge scan-sections Z 24 --json                      # Sweep slices for limb transitions, pinches & islands
cad-bridge rig-guides check --json                        # Validate guide pin SDF containment, containing part & L/R symmetry
cad-bridge rig-guides set-pins '{"pelvis":[0,22,36.5]}'   # Batch-update guide pins in one request (or --pins-file / '-' stdin)
cad-bridge rig-guides frontupper_r --pos="-9.5,-19,36" --no-mirror  # Move single pin with negative coords & no L<->R mirroring
cad-bridge rig-check --json                               # Validate bone SDF containment, L/R symmetry & weights
cad-bridge screenshot guides.png front,side,iso --xray-guides --guide-labels --rulers
cad-bridge screenshot rig.png front,side,iso --xray-bones --bone-labels
cad-bridge screenshot hand.png front,side --xray-bones --focus Hand_L

# SDF Inspection (also exposed via MCP tool `cad_bridge_sdf`)
cad-bridge sdf status --json                                           # Live viewer SDF config + target SDF summary
cad-bridge sdf stats "Housing" --sdf-res 32 --json                     # Grid shape, analytical SDF flag, global min/max, volume estimate
cad-bridge sdf probe "0,0,10;5,0,10" --object "Housing" --json         # Probe SDF value, gradient, Laplacian, Hessian eigenvalues & ShapeType (--points-file PATH|- , --no-hessian)
cad-bridge sdf flows "Housing" --direction descent --stride 2.5 --json # Trace gradient descent/ascent streamlines (--seeds "x,y,z;...", --max-steps K, --max-paths M)
cad-bridge sdf extrema "Housing" --sdf-res 32 --json                   # Global & local minima, local maxima, saddles (subcommands: extrema, minima, maxima, saddles)
cad-bridge sdf screenshot sdf.png --sdf-mode 2d_slice --slice-axis Z --slice-offset 0.0 --hessian --view iso
cad-bridge sdf enable streamlines --sdf-res 32 --opacity 0.5           # Configure/enable live SDF overlay (or `sdf disable`, `sdf config ...`)
```

#### Additional Rigging & Inspection HTTP Endpoints
- `POST /analysis/slice_center` (`/slice-center`): `{ "point": [x, y, z], "normal": "Z", "target": optional }` -> returns enclosing contour `centroid`, `radius_mm`, `area_mm2`, `signed_distance_mm`, `is_inside`, and all slice `loops`.
- `GET /analysis/scan_sections` (`/scan-sections`): query params `axis=Z&slices=20&min_coord=...&max_coord=...` -> returns `slices`, loop `transitions`, `area_minima` pinches, `islands`, and `materials`.
- `GET /rig/guides/check` (`/rig-guides/check`, `/analysis/rig_guides_check`): returns `passed`, `pin_count`, `outside_pins`, `asymmetric_pairs`, per-pin `sd_mm` / `inside` / `part`, and `warnings`.
- `GET /analysis/rig_check` (`/rig-check`): returns `passed`, per-bone SDF containment, `outside_bones`, `symmetry_pairs`, `symmetry_warnings`, and `skinning_checks`.
- `POST /screenshot` (`/snapshot`): `{ "filepath": "...", "views": "front,side,iso", "xray_bones": true, "bone_labels": false, "xray_guides": true, "guide_labels": false, "show_rulers": true, "focus": "Hand_L", "width": 800, "height": 600 }`.
- `GET /sdf` (`/sdf/status`, `/sdf/stats`): query params `target=...&resolution=28` -> returns live viewer `SDFInspectionConfig` and target SDF summary (`global_min`, `global_max`, `analytical_sdf`, `grid_shape`, `estimated_volume_mm3`).
- `POST /sdf/probe`: `{ "points": [[x,y,z], ...], "target": optional, "resolution": 32, "include_hessian": true }` -> returns per-point `sdf_mm`, `region`, `gradient`, `gradient_norm`, `laplacian`, `shape_type`, `critical_type`, `eigenvalues`, `primary_axis`, `plane_normal`.
- `POST /sdf/flows` (`/sdf/streamlines`): `{ "target": optional, "seeds": optional, "direction": "descent"|"ascent", "resolution": 28, "stride": 3.0, "max_steps": 32, "min_val": optional, "max_val": optional, "max_paths": 200 }` -> returns gradient flow trajectories.
- `POST /sdf/extrema` (`/sdf/minima`, `/sdf/maxima`): `{ "target": optional, "kind": "all"|"minima"|"maxima"|"saddles", "resolution": 28, "stride": 1.0, "max_points": 250 }` -> returns `global_min`, `global_max`, settled Hessian-classified `minima`, discrete `maxima`, and `saddles`.
- `POST /sdf/config` (`/sdf/configure`): queues a main-thread `set_sdf_inspection` viewer update (`enabled`, `mode`, `resolution`, `min_val`, `max_val`, `opacity`, `opaque_threshold`, `iso_levels`, `point_size`, `hessian_point_size`, `streamline_stride`, `slice_with_live_slicer`, `hide_original_mesh`, `show_hessian_minima`).
- `POST /sdf/screenshot` (`/sdf/snapshot`): `{ "filepath": "...", "mode": "2d_slice"|"opaque_3d"|"transparent_3d"|"grid_points"|"streamlines"|"iso_opaque"|"iso_transparent"|"iso_wireframe", "view": "iso", "slice_axis": "Z", "slice_offset": 0.0, "show_hessian_minima": true, "hide_original_mesh": false, "width": 800, "height": 600 }`.

### Checking Bridge Output & Error Reference

Always verify `cad-bridge` output, exit code, and viewer state after every invocation:
- **Exit codes**: `0` = HTTP request/CLI succeeded; `1` = client/runtime error (`[CollabBridge Client Error]`); `2` = connection refused (viewer not running on target port) or `argparse` CLI syntax error.
- **JSON error payloads**: Even when the CLI exits `0` or prints JSON, check for `"error"`, `"status": "error"`, or `"valid": false`.
- **Asynchronous viewer errors**: Commands that mutate scene state (`push-code`, `push-project`, `scene`, `reload`, `solidify`, `export`, `auto-rig`) enqueue an action for the viewer's main UI loop and return immediately. Always follow up with `cad-bridge last-error` (or `cad-bridge last-error --json`) to verify that no Python, geometry, or export exception occurred inside the viewer.

| Output / Error Pattern | Layer / HTTP Code | Meaning | Recommended Fix |
| :--- | :--- | :--- | :--- |
| `[CollabBridge Client] CAD Viewer is not currently running on port <P> (Connection Refused).` | Client (exit `2`) | No viewer is listening on `127.0.0.1:<P>` (viewer closed, started with `--no-bridge`, or bound to another port). | Launch `cad`, pass `-p <port>`, or verify `bridge_port` in `cad.config.json`. Note: if port 8765 was busy, the viewer may have auto-bound to the next free port (check viewer startup log `[CollabBridge] Live Collaborative API listening on ...`). |
| `[CollabBridge Client Error] <message>` | Client (exit `1`) | Local CLI exception: unknown command, unreadable local file (e.g. `push-code` file missing), invalid argument format, or request timeout (`> 2s`). | Inspect `<message>`, correct the local path/arguments, or check if the viewer is busy building a heavy scene. |
| `[CollabBridge CLI] Skipping conflicting argument ...` / `reserved global flag` / `invalid argument` | CLI Parser (stderr) | Non-fatal flag registration conflict when initializing CLI commands. The CLI keeps running, but the conflicting flag is skipped for that command. | Do not rely on the skipped flag — use an alternative flag alias, positional argument, or call the REST HTTP endpoint directly; upgrade `sanchousf-ai-toolkit-cad` (`pip install -U sanchousf-ai-toolkit-cad`) or report the logged conflict. |
| `usage: cad-bridge ... error: unrecognized arguments` / `invalid choice` / `Empty command segment around '--then'` | `argparse` (exit `2`) | Invalid subcommand, unsupported flag/choice, or empty segment before/after `--then`. | Check `cad-bridge --help` and ensure every `--then` separates two complete commands. |
| `{"error": "No active model"}` / `{"error": "No model active"}` | HTTP `404` | Viewer is running, but `active_model` is `None` (no scene loaded or previous scene failed during `construct_model()`). | Run `cad-bridge last-error` to see why the scene failed, or load a scene with `cad-bridge scene <name>` / `push-code`. |
| `{"error": "Object '<name>' not found"}` / `{"error": "Type '<name>' not found"}` | HTTP `404` | Requested object, bone, or schema type does not exist in the active scene/registry. | Query valid names with `cad-bridge tree --json` or `cad-bridge status --json`. |
| `{"error": "Unknown POST endpoint '...'"}` / `{"error": "Path '...' not found"}` | HTTP `404` | Endpoint is not supported by the running viewer instance (version mismatch or typo in direct HTTP call). | Upgrade/restart the viewer so CLI and server versions match. |
| `{"error": "Missing '...' parameter ..."}` / `{"error": "Invalid JSON body: ..."}` / `{"error": "Invalid origin '...'"}` / `{"error": "Unknown weight_method '...'"}` | HTTP `400` | Required query/body field missing or invalid value/format (e.g. `point` must be `[x, y, z]`). | Supply the required parameter with the expected type/enum value. |
| `{"error": "Bridge reference not available"}` / `{"error": "HTTP 500: ..."}` / `{"status": "error", "error": "..."}` | HTTP `500` | Server-side exception inside the viewer while handling screenshot, export, topology, scan, or rig-check. | Read the `"error"` string and run `cad-bridge last-error` for details. |
| `cad-bridge last-error` returns `Error loading in-memory scene: ...` / `Error loading project: ...` / `Viewer app does not support load_project` / `[WARN] [CollabBridge] Error executing action ...` | Viewer Main Thread (async) | The queued bridge action raised an exception while executing in the viewer (e.g., syntax error, `ImportError`, `CADGeometryError`, or export path failure). | Fix the reported Python/geometry issue in the scene code or target path, then re-run `push-code` / `reload`. |

---

## 4. Dedicated Headless Validator (`cad check` / `cad validate` / `cad-check`)

Verifies CAD scene files without opening an OS window. Performs import validation, scene instantiation, UI dry-run via headless mock DPG contexts, geometric evaluation, and 3D printability health checks.

### Synopsis
```bash
cad check [OPTIONS] [TARGET]
cad validate [OPTIONS] [TARGET]
cad-check [OPTIONS] [TARGET]

# Or direct shell launchers:
./check.sh [OPTIONS] [TARGET]       # Linux / macOS / Termux
check.bat [OPTIONS] [TARGET]        # Windows CMD / PowerShell
```

### Common Commands
```bash
# Validate a specific scene with human-readable summary
cad check scenes/parametric_demo.py

# Validate scene with machine-readable JSON output
cad check scenes/parametric_demo.py --json

# Validate in-memory Python script string (zero files created on disk)
cad check --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)" --json

# Read in-memory scene from standard input pipeline
cat my_scene.py | cad check --code - --strict

# Validate all scenes found in the workspace or scenes/ directory
cad check --all --json

# Validate with custom parametric overrides
cad check scenes/parametric_demo.py --param width=120 --param height=80

# Validate against custom 3D printer bed volume (WxHxD in mm)
cad check scenes/parametric_demo.py --bed 300x300x400

# Strict mode (exit with code 1 on any non-watertight or invalid geometry)
cad check scenes/parametric_demo.py --strict
```

### Options
| Option | Short | Default | Description |
| :--- | :--- | :--- | :--- |
| `target` | | `None` | Path to a scene script (`.py`), directory, or scene name. |
| `--code CODE` | | `None` | In-memory Python scene code string, or `-` for stdin. |
| `--all` | `-a` | `False` | Validate all scene scripts found in the discovered scenes directory. |
| `--json` | | `False` | Output results as structured JSON to stdout. |
| `--strict` | | `False` | Exit with status code 1 if any scene geometry is non-watertight or fails bed check. |
| `--bed SPEC` | | `250x250x250` | Build volume — a preset name (`bambu`, `prusa`, `ender`) or dimensions as `WxHxD` in mm (e.g. `300x300x400`). |
| `--param KEY=VAL` | `-p` | `[]` | Override scene parameter values during validation (supports multiple). |
| `--cavities` | `--detect-cavities` | `False` | Detect internal enclosed hollow spaces and trapped void cavities. |
| `--cavity-algorithm ALGO` | `--cavity-algo` | `manifold` | Cavity algorithm: `manifold` (exact B-Rep), `linear_slice` (ruled loft), or `step_slice` (staircase). |
| `--auto-cap` / `--no-auto-cap` | | `False` | Automatically cap boundary openings in manifold mode. Set `--no-auto-cap` when testing custom hole seals. |
| `--cavity-max-z MM` | `--max-coord` | `None` | Upper boundary coordinate cutoff along cavity slicing axis. |
| `--cavity-min-z MM` | `--min-coord` | `None` | Lower boundary coordinate cutoff along cavity slicing axis. |
| `--cavity-step MM` | | `0.5` | Slicing distance step in mm for slice-based detection. |
| `--cavity-min-vol MM3`| | `50.0` | Minimum cavity volume in mm³ to detect. |
| `--cavity-axis AXIS` | | `Z` | Slicing axis for layer-based cavity detection (`Z`, `X`, `Y`). |
| `--capabilities` | `--caps` | `False` | Display installed optional capabilities (e.g. B-rep/OCP, Blender, Remesh) and exit. |

---

## 5. Workspace Configuration (`.cadrc`, `cad.config.json`, `pyproject.toml`)

The CAD tool automatically discovers configuration files starting from the active working directory upwards to the Git repository root.

### Supported File Formats (in order of priority):
1. `.cadrc` (JSON or TOML syntax)
2. `cad.config.json`
3. `pyproject.toml` (under `[tool.cad]`)

### Example `pyproject.toml`
```toml
[tool.cad]
scenes_dir = "cad/scenes"
default_scene = "parametric_demo"
units = "mm"
export_dir = "dist/exports"

[tool.cad.printer_bed]
width = 250.0
depth = 250.0
height = 250.0
origin = "center"
```

### Example `.cadrc` (JSON)
```json
{
  "scenes_dir": ["scenes", "shared_scenes"],
  "default_scene": "electronics_enclosure",
  "units": "mm",
  "export_dir": "exports",
  "printer_bed": "300x300x300",
  "bridge_port": 8765
}
```

> **Multiple Scene Folders**: `scenes_dir` accepts either a single path string (`"scenes"`) or a list of paths (`["scenes", "../shared_scenes"]`). You can also use the plural `scenes_dirs` array key (if both are specified, they are combined in order and deduplicated). Relative paths are resolved against the config file's directory.

---

## 6. Project Initializer (`cad init`)

Scaffolds a new CAD project with auto-discovered scenes, directory structure, configuration, and convenience launcher scripts.

### Synopsis
```bash
cad init [DIRECTORY] [OPTIONS]
```

### Options
| Option | Short | Default | Description |
| :--- | :--- | :--- | :--- |
| `target` | | `.` | Target project directory on disk. |
| `--name NAME` | `-n` | folder name | Human-readable project name. |
| `--scenes-dir DIR` | `-d` | `scenes` | Directory for scene scripts relative to project root. |
| `--export-dir DIR` | `-o` | `output` | Directory for exports relative to project root. |
| `--bed SPEC` | `-b` | `bambu` | Target printer bed preset or dimensions (`300x300x300`). |
| `--scene NAME` | `-s` | *auto* | Default scene stem (auto-detected if scenes exist). |
| `--units UNITS` | `-u` | `mm` | Measurement units (`mm`, `cm`, `m`, `in`). |
| `--no-wrappers` | | `False` | Skip generating convenience scripts (`view.bat`, `check.bat`, etc.). |
| `--no-example` | | `False` | Skip generating starter scene if scenes folder is empty. |
| `--install-skill [DEST]` | | `None` | Install AI agent skill (`workspace` or path). |
| `--force` | `-f` | `False` | Overwrite existing configuration and scripts. |
| `--json` | | `False` | Output structured result in JSON format. |

---

## 7. Workspace Configuration Management (`cad config`)

Inspect, validate, and dump configuration schemas.

### Common Commands
```bash
# Print active configuration and file location
cad config show
cad config show --json

# Validate workspace configuration and verify directories
cad config validate

# Dump workspace JSON schema
cad config schema
cad schema config --json
```



---

## Sandboxed Projects, `.cadpkg` Packaging & Trust (`cad project`, `cad trust`)

> **MCP First:** When connected to the `ai-toolkit-cad` MCP server, prefer `cad_project_init`, `cad_project_pack`, `cad_project_unpack`, `cad_trust_list`, `cad_trust_add`, and `cad_trust_remove` over shelling out to the CLI. They run in the host process and avoid terminal-sandbox denials on the host-owned trust registry (`~/.cad/trusted_projects.json`) or Windows Store Python paths.

### `cad project`
```bash
# Scaffold a new empty CAD project and auto-register it as a Trusted Project Folder
cad project init ./my_robot [--name "My Robot"] [--no-trust]

# Bundle a project folder into a shareable .cadpkg archive
cad project pack ./my_robot [-o my_robot.cadpkg] [--include-cache] [--entry scenes/main.py] [--name "My Robot"]

# Safely unpack a .cadpkg archive into an empty directory for editing
cad project unpack my_robot.cadpkg ./my_robot_edit [--trust]
```

| Command | Option | Behavior | Default if omitted |
| :--- | :--- | :--- | :--- |
| `init` | `--name NAME` | Sets `"name"` in `cad_project.json` and `MainScene.name`. | Folder name |
| `init` | `--no-trust` | Skips registering the new folder as trusted. | Auto-registered as trusted |
| `pack` | `-o` / `--output PATH` | Destination `.cadpkg` file path. | `<parent>/<folder_name>.cadpkg` |
| `pack` | `--include-cache` | Bundles `.cad/cache/*.npz` for instant loading. | Cache excluded |
| `pack` | `--entry REL_PATH` | Default entry scene `.py` in `manifest.json`. | First `.py` scene alphabetically (`scenes/` first) |
| `pack` | `--name NAME` | Package display name in `manifest.json`. | Folder name |
| `unpack` | `--trust` | Registers unpacked folder as trusted. | Remains untrusted |

### `cad trust`
```bash
# List registered Trusted Project Folders (stored in host app-data, never inside project dirs)
cad trust list

# Register an existing directory (requires confirmation / --yes if non-empty; broad/sensitive dirs rejected)
cad trust add ./my_project [--yes]

# Remove a directory from the Trusted Project Folder registry
cad trust remove ./my_project
```

| Command | Option | Behavior | Default if omitted |
| :--- | :--- | :--- | :--- |
| `add` | `directory` *(required)* | Folder to register (rejects home, root, Downloads, Desktop, `.ssh`, etc.). | Error |
| `add` | `-y` / `--yes` | Confirms trusting an existing non-empty folder without prompting. | Prompts `[y/N]` interactively; errors in non-interactive shells |
| `remove` | `directory` *(required)* | Folder to remove from the host trust registry. | Error |

### Shared Sandbox Flags (`cad`, `cad save`, `cad check`)
| Flag | Description |
| :--- | :--- |
| `--sandbox-config <file>` | Load host-owned sandbox limits from a JSON/TOML file (overrides global app-data `sandbox.json`; supports `trusted`, `untrusted`, and `strict` profile sections). |
| `--sandbox-strict` | Contain all temp/env/cache files inside `.cad/tmp/run_<pid>_*/` (auto-cleaned on exit & stale-swept on next start), mount project folders read-only, and apply strict limits (12.5% RAM, 5 min timeout). |
| `--sandbox-timeout <sec>` | Wall-clock timeout in seconds (`0` = unlimited; defaults: `trusted` = unlimited, `untrusted` = `1800s`, `strict` = `300s`). |
| `--sandbox-max-memory <MiB>` | Maximum worker memory in MiB (`0` = unlimited; defaults: `trusted` = 100% / unlimited, `untrusted` = 25% RAM, `strict` = 12.5% RAM). |
| `--sandbox-max-cpu-percent <pct>` | Maximum worker CPU utilization percentage (`100` or `0` = unlimited; defaults: `trusted` = 100%, `untrusted` = 50%, `strict` = 25%). |
| `--sandbox-max-cpu-count <n>` | Maximum worker logical CPU / thread count (`0` = unlimited; takes priority over `--sandbox-max-cpu-percent`). |
| `--sandbox-max-cpu-time <sec>` | Maximum worker CPU time in seconds (`0` = unlimited; enforced via OS limits). |
| `--sandbox-max-package-size <MiB>` | Maximum uncompressed `.cadpkg` size in MiB (`0` = unlimited; default: `4096` MiB). |
| `--unsafe-no-sandbox` | Disable OS-level sandboxing and run scene code in-process (unsafe; off by default). |

#### Per-Profile `sandbox.json` Example (Host App-Data or `--sandbox-config`)
```json
{
  "profiles": {
    "trusted":   { "max_memory_percent": 100,  "max_cpu_percent": 100, "timeout_s": null },
    "untrusted": { "max_memory_percent": 25,   "max_cpu_percent": 50,  "timeout_s": 1800 },
    "strict":    { "max_memory_percent": 12.5, "max_cpu_percent": 25,  "timeout_s": 300 }
  }
}
```
*(Per-profile sections also accept `max_memory_mb`, `max_cpu_count`, and `max_cpu_time_s`; `max_cpu_count` takes priority over `max_cpu_percent`.)*
