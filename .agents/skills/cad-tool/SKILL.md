---
name: cad-tool
description: >-
  Expert guide for using the AI-Toolkit 3D CAD modeling engine, Human-AI collaborative 3D Scratchpad spatial annotations, parametric scene authoring, exact OpenCascade B-rep modeling, CSG booleans, 2D sketch-to-extrusion pipelines, procedural synthesis, skeletal rigging/skinning, and CLI commands (cad-view, cad-save, cad-check, cad-bridge). Activate this skill whenever the user asks to create 3D models, inspect 3D Scratchpad drawings/annotations, write CAD scenes, generate 3D assets (STL, OBJ, GLB, 3MF, FBX, STEP, IGES, BREP, DXF, SVG), perform mesh decimation/analysis, or launch/control the interactive CAD viewer. CRITICAL DIRECTIVE: Unless instructed otherwise, you must do all changes in memory and then ask if you should store latest changes to the file.
license: MIT
metadata:
  version: v2
---

# CAD Modeling & Scene Authoring Skill (`ai-toolkit`)

This skill teaches agents how to design 3D parts, write parametric scenes, perform exact boolean operations, analyze meshes for 3D printing, introspect APIs and schemas on demand, and operate the CLI tools (`cad`, `cad-view`, `cad-save`, `cad-check`, `cad-bridge`) provided by `sanchousf-ai-toolkit-cad` / `sanchousf-ai-toolkit`.

---

## Prerequisites & Installation

Before running `cad`, `cad-save`, `cad-check`, or `cad-bridge`, verify the CLI is installed on `PATH`:

```bash
cad --version
```

If `cad` is not found (for example, when this skill was installed standalone via `npx skills add sanchousf/ai-toolkit`), install the package first:

```bash
pip install sanchousf-ai-toolkit-cad
# Or with optional PyVista remeshing & Blender (.blend) support:
pip install "sanchousf-ai-toolkit-cad[all]"

# Upgrade an existing installation if a command or flag is missing:
pip install -U sanchousf-ai-toolkit-cad
# (or if managed via ai-toolkit: ai-toolkit update)
```

---

## ⚠️ CRITICAL AGENT DIRECTIVE: In-Memory Changes First

> [!IMPORTANT]
> **Mandatory Rule**:
> **Unless instructed otherwise you need to do all changes in memory and then ask if you should store latest changes to the file.**
>
> ### Protocol:
> 1. **Do not write to scene files on disk upfront**:
>    Unless the user explicitly instructed to write/modify a file directly, all prototyping, scene creation, and editing must be executed and verified **in memory**.
> 2. **In-memory authoring & testing tools**:
>    - **Headless validation**: Test scripts using `cad check --code "<code>" --json` or `cad.scene.loader.load_scene_from_code(code, name, project_root=<trusted_dir>)` (passing `project_root` grants scoped access to project assets/modules only if `<trusted_dir>` is in the Trusted Project Folders registry).
>    - **Live viewer hot-reloading**: Send updates via `cad-bridge push-code "<code>" [scene_name]` (or `cad_bridge_push_code`) or create in-memory scenes via `cad-bridge new-scene [name]` and `cad --code "<code>"`. When the viewer has a Trusted Project Folder open, pushed/new in-memory scenes automatically inherit its scoped sandbox so they can import sibling modules and load project assets (e.g. `assets/*.stl`) without leaving the sandbox.
>    - **In-memory export & geometry check**: Validate exports using `cad save --code "<code>" --memory --format stl` or `cad-bridge export memory`.
> 3. **Explicit confirmation before disk write**:
>    Once changes are completed and verified in memory, present the proposed changes/diff to the user and ask:
>    > *"I have verified the changes in memory. Would you like me to store these latest changes to `<filename>`?"*
>    Only save or write to the file after the user confirms.

## 🛡️ CRITICAL AGENT DIRECTIVE: Never Bypass the CAD Sandbox

> [!CAUTION]
> **Mandatory Security Rule**:
> **Never execute CAD scene files or user-provided/downloaded `.py` / `.cadpkg` scenes outside the CAD OS sandbox.**
>
> 1. **Never run scene code directly on the host**: Do **not** run `python scene.py`, `exec()`, `importlib`, or `load_scene_from_file(..., sandbox=False)` / `load_scene_from_code(..., sandbox=False)` to test, inspect, or tweak a scene.
> 2. **Always use sandboxed entrypoints**: Validate and run scenes through `cad check`, `cad save`, `cad view`, the `ai-toolkit-cad` MCP tools, or `load_scene_from_file()` / `load_scene_from_code()` with sandboxing enabled (the default).
> 3. **Never disable safety flags unprompted**: Never pass `--unsafe-no-sandbox`, `CAD_UNSAFE_NO_SANDBOX=1`, or `sandbox=False` unless the user explicitly asks you to do so.
> 4. **Inspect before executing**: For downloaded `.cadpkg` packages or unfamiliar scenes, run `cad project inspect <path>` (or `cad_project_inspect`) first — it inspects files statically without executing any Python code.

---

## 🚀 Quick Reference: Core Capabilities

| Capability | Primary Class / Function | Module |
| :--- | :--- | :--- |
| **Standard 3D Primitives** | `BoxModel`, `RoundedBoxModel`, `CylinderModel`, `SphereModel`, `ConeModel`, `TorusModel`, `WedgeModel`, `RegularPrismModel`, `HeightfieldModel`, `TextModel`, `PolylineModel` | `cad.scene` or `cad.core.primitives` |
| **Procedural Terrain & Presets** | `TerrainModel` (any `NoiseGenerator`), `RockModel` (planar-cleavage) | `cad.scene` or `cad.core.presets` |
| **Noise Generators (2D/3D)** | `NoiseGenerator`, `PerlinNoise`, `SimplexNoise`, `ValueNoise`, `VoronoiNoise`, `RadialVoronoiNoise`, `FBMNoise`, `WhiteNoise`, `CompositeNoise` | `cad.scene` or `cad.core.noise_generator` |
| **2D Sketching** | `Sketch2D` (`rectangle`, `circle`, `polygon`, `fillet`, `chamfer`, `offset`, booleans) | `cad.scene` or `cad.core.modeling.sketch` |
| **3D Modeling Operations** | `ExtrusionModel`, `RevolveModel`, `SweepModel`, `LoftModel` | `cad.scene` or `cad.core.modeling.operations` |
| **Solid Modifiers & Patterns** | `linear_pattern`, `circular_pattern`, `radial_tilt`, `radial_pattern`, `radial_frame_matrix`, `relax_sdf_tangential`, `snuggle_radial_layer`, `subdivide_mesh` / `obj.tessellate()`, `displace_mesh` / `obj.displace()`, `obj.smooth_edges()`, `mirror_object`, `align_objects` | `cad.scene` or `cad.core.modeling.modifiers` |
| **Exact Manifold Booleans** | `obj.union(other)`, `obj.difference(other)`, `obj.intersection(other)` | `MeshObject` (via `manifold3d`) |
| **OpenCascade B-rep Kernel** | `BRepObject`, `BRepPoint`, `BRepEdge`, `BRepPlane`, `obj.to_brep()`, `brep.triangulate()`, `brep.fillet()`, `brep.chamfer()`, `brep.to_sdf()`, `EvaluationPath.BREP` | `cad.core.brep` (optional `cadquery-ocp`) |
| **Fuzzy Union & STL Cleanup** | `obj.fuse(other, overlap=0.5)`, `obj.remove_slivers()`, `obj.unpinch_vertices()`, `obj.cleanup_for_export()`, `CADExporter.export(..., cleanup=True)` | `MeshObject` / `cad.core.modeling` / `cad.core.io` |
| **Cavity Detection & Plugs** | `detect_hollow_spaces()`, `CavityAlgorithm` (`manifold`, `linear_slice`, `step_slice`), `CavityInfo`, `cad-check --cavities` | `cad.core.analysis.topology` |
| **Cavity Fill & Solidification** | `SolidifyOp`, `CavitiesOp`, `PlugOp`, `fill_cavity()`, `cad-save --solidify`, `cad-bridge solidify` | `cad.scene` / `cad.core.modeling` |
| **Composite SDF Operators** | `UnionOp() + SolidifyOp()`, `UnionOp() + PlugOp()`, chained declarative pipelines | `cad.scene` or `cad.core.sdf` |
| **Hole Sealing & Patching** | Targeted perimeter extrusion, `orient(poly, sign=1.0)`, `Bottom_Seal`, `Feet_Seal` | `cad.scene` / `cad.core.modeling` |
| **3D Scratchpad & Spatial Markup** | `SceneScratchpad`, `cad-bridge drawings --json` (`cad_bridge_drawings`), `sweep`, `polyline` | `cad.core.scratchpad` / `cad-bridge` |
| **Live Slicing & Cross-Section** | `cad --slice`, `cad-bridge section [axis] [offset]`, `set_clip_plane()` | `cad.view` / `cad.core.rendering` |
| **Topology & Defect Diagnostics** | `obj.inspect_topology()`, `analyze_topology()`, `cad-bridge topology` | `cad.core.analysis.topology` |
| **Anatomy, Centering & Rig QA** | `extract_skeleton_graph()`, `slice_center()`, `scan_sections()` (cardinal & oblique axes), `verify_rig()`, `cad-bridge skeleton-graph` / `slice-center` / `scan-sections` / `rig-check` | `cad.core.analysis` |
| **Geometry Memoization & Caching**| `@memoize_geometry()`, `self.memoize()`, `GeometryCache` | `cad.scene.cache` |
| **Assemblies & Constraints** | `CADAssembly`, `CADPart`, mate constraints | `cad.scene` or `cad.core.modeling.assembly` |
| **Procedural SDF Meshing** | `SDFModel`, `SDFGroup`, `SDFOps`, `SDFMesher` | `cad.scene` or `cad.core.sdf` |
| **Skeletal Rigging & Auto-Rigging** | `Bone`, `compute_bone_weights` (`voxel`, `heat`, `geodesic`, `distance`), `RigGuideSet` / `auto_rig_humanoid`, `solve_two_bone_ik` / `solve_fabrik_ik`, `cad-bridge rig-guides` / `auto-rig` (`cad-rigging` skill) | `cad.core.rigging` / `cad.core.geometry` |
| **Visual X-Ray, Rulers & Multi-View QA** | `render_multiview_to_file()`, `cad save -i ... --xray-bones --rulers --views --focus --param`, `cad-bridge screenshot` | `cad.core.rendering` / `cad.save` / `cad-bridge` |
| **In-Memory Scene Evaluation** | `load_scene_from_code(code, name)` | `cad.scene` or `cad.scene.loader` |
| **Declarative & Code-Driven Scene UI + HUDs** | `SceneUI` (`section`, `group`, `tree_node`, `tabs`/`tab` [all accept `key=`], `slider_*`, `drag_*`, `vec2`/`vec3`, `input_*`, `checkbox`, `combo`, `radio_buttons`, `listbox`, `selectable`, `color_edit`, `file_picker`, `button(rebuild=...)`, `async_button`, `text`, `progress_bar`, `callout`; custom viewport HUDs: `hud_panel`, `world_hud`, `hud_badge`, `hud_line`, `hud_marker`, `hud_handle`; `on_param_change`, `set_ui`/`set_ui_visible`/`set_ui_enabled`/`set_ui_label`/`set_ui_range`/`set_ui_options`/`set_ui_open`/`set_ui_value`/`set_hud_position`/`set_ui_text`/`set_ui_progress`/`set_ui_callout`/`request_ui_rebuild`, plus optional `visible_when`/`enabled_when`) | `cad.scene` |
| **Scene Sandbox, Projects & Packaging** | `cad project init\|pack\|unpack`, `cad trust add\|remove\|list`, `.cadpkg`, `--sandbox-strict`, `--sandbox-config` | `cad.scene.sandbox` / `cad.scene.package` / `cad.scene.trust` |
| **Live 60 FPS Animation** | `is_animated = True`, dynamic VBO invalidation | `cad.scene.BaseScene` |
| **Multi-Scene Management** | `register_in_memory_scene`, `switch_scene` | `cad.view` / `CollabBridge` |
| **File Export** | `CADExporter.export(model, path, format="stl"\|"obj"\|"glb"\|"3mf"\|"fbx"\|"blend"\|"step"\|"iges"\|"brep"...)` | `cad.core.io.exporter` / `cad.core.io.brep` |
| **Model & Scene Loading** | `FileModel(path)`, `MeshFileModel`, `SceneFileModel`, `CADLoader.load(path)` (supports STL, OBJ, PLY, GLB, GLTF, 3MF, FBX, BLEND, STEP, IGES, BREP) | `cad.scene` / `cad.core.geometry` / `cad.core.io` |
| **In-Memory CAD Export** | `save_to_memory(scene=..., code=..., format="stl"\|"fbx"\|"blend"...)`, `cad save --memory` | `cad.save` or `cad` / `cad.scene` |
| **Mesh Simplification** | `MeshSimplifier` (PyVista VTK & Custom fallback) | `cad.core.modeling.remesh` |
| **Printability Inspection** | `PrintabilityAnalyzer.analyze(mesh, max_overhang=45.0)` | `cad.core.analysis.printability` |
| **Runtime Introspection** | `get_primitives_schema()`, `get_operations_schema()`, `get_schema_for_type()` | `cad.core.introspection` |

---

## 🛠️ CLI Tools & Introspection Cheat Sheet

### 1. Project Scaffolder, Sandboxed Projects & Trust (`cad init`, `cad project`, `cad trust`, `cad config`)
Initialize projects atomically, manage Trusted Project Folders, package `.cadpkg` bundles, or inspect workspace config:
```bash
# Initialize a new isolated Trusted Project Folder (creates cad_project.json, scenes/main.py, assets/, .cadignore)
cad project init ./my_robot [--name "My Robot"] [--no-trust]

# Create a default .cadignore inside an existing project folder (fails if .cadignore already exists)
cad project init-ignore [./existing_project]

# Pack a project folder into a shareable .cadpkg archive (SHA-256 file_hashes + optional Ed25519 signature)
cad project pack ./my_robot -o my_robot.cadpkg [--include-cache] [--exclude "scratch/*"] [--sign [./my_studio]]

# Zero-execution pre-flight inspection (files, asset/cache sizes, SHA-256 integrity, Ed25519 signature, AST scan)
cad project inspect my_robot.cadpkg [--json]

# Unpack a .cadpkg archive into a clean directory for code editing
cad project unpack my_robot.cadpkg ./my_robot_edit [--trust]

# Manage Trusted Project Folders & Ed25519 signing keyring (host-owned; never stored inside project dirs)
cad trust list
cad trust add ./existing_project --yes
cad trust remove ./existing_project
cad trust new-signature [--name "Acme 3D Studio"] [--file ./my_studio]  # defaults to ~/.cad/.cadkey.json + auto-trusts
cad trust keygen [./my_studio] [--name "Acme 3D Studio"]                # lower-level keygen without auto-trust
cad trust key-add "Acme 3D Studio" ./my_studio.cadpub                   # or raw 'cadpub1:<base64url>' string
cad trust key-list
cad trust key-remove "Acme 3D Studio"                                   # by display name or 16-char key_id
```

> **Agent Execution Tip (Prefer MCP Tools):** When the `ai-toolkit-cad` MCP server is connected, **prefer the native MCP tools** (`cad_project_init`, `cad_project_init_ignore`, `cad_project_pack`, `cad_project_unpack`, `cad_project_inspect`, `cad_trust_list`, `cad_trust_add`, `cad_trust_remove`, `cad_trust_new_signature`, `cad_trust_keygen`, `cad_trust_key_add`, `cad_trust_key_list`, `cad_trust_key_remove`, `cad_open_viewer`, `cad_bridge_*`, `cad_save_*`, `cad_check_*`) instead of shelling out to `cad` CLI. MCP tools run in the host process and succeed on the first attempt without hitting terminal-sandbox restrictions on `~/.cad/trusted_projects.json`, localhost `127.0.0.1:8765`, nested OS sandboxes, or Windows Store Python script paths. When MCP is unavailable and you use the CLI directly, `cad`, `cad-bridge`, `cad trust`, `cad project init`, `cad check`, and `cad save` require host execution outside a terminal sandbox if sandboxed execution is denied.

```bash
# Sandbox runtime controls (available on `cad`, `cad save`, and `cad check`)
cad my_scene.py --sandbox-strict --sandbox-timeout 60 --sandbox-max-memory 1024 --sandbox-max-cpu-percent 50 --sandbox-max-cpu-time 30
cad my_scene.cadpkg --sandbox-config path/to/sandbox.json --sandbox-max-package-size 4096 --sandbox-require-signed

# Initialize a CAD project with auto-detected folders, config, and launchers
cad init [dir] [--bed 300x300x300] [--json]

# Validate active workspace configuration
cad config validate

# Inspect active workspace & global editor settings
cad config show --json
cad config set selection_highlight_mode Silhouette          # workspace scope (default)
cad config set gizmo_snap_step_translate 1.0 --global       # global scope
cad config get selection_highlight_mode
cad config reset --workspace                                # reset workspace overrides

# Dump workspace configuration schema (supported keys, types, defaults)
cad schema config --json
```

### 2. Introspection & Template Generator (`cad info`, `cad schema`, `cad new-scene`)
Discover API parameters, primitive capabilities, or scaffold starter scenes:
```bash
# List all primitives and their required/optional parameters
cad info --primitives

# Inspect an STL/OBJ/GLB/3MF/FBX file (bounds, extents, watertightness, 3MF parts & transforms)
cad info --mesh model.3mf --json

# List all CAD modeling operations (Extrusion, Revolve, Loft, Sweep, CSG, SDF)
cad info --operations

# Dump full JSON schema & types for a specific primitive or operation
cad schema BoxModel
cad schema ExtrusionModel

# Generate ready-to-run scene template (types: parametric, basic, assembly, sdf, sketch)
cad new-scene --type parametric --output scenes/my_param_scene.py
cad new-scene --type assembly --output scenes/my_assembly.py
```

### 2. Dedicated Headless Validator (`cad check` or `cad-check`)
Verify scenes headlessly without opening any GUI window:
```bash
# Validate single scene file with machine-readable JSON output
cad check scenes/parametric_demo.py --json

# Validate with verbose step-by-step diagnostic tracing & call stacks
cad check scenes/parametric_demo.py --debug

# Validate all scenes in workspace with strict watertight/bed check (exits 1 on warnings)
cad check --all --strict

# Detailed defect report: exact 3D coordinates/bounds of open & non-manifold edges, shell breakdown, and per-child topology
cad check scenes/parametric_demo.py --details --strict --json

# Validate in-memory Python script string without creating any file on disk
cad check --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)" --json

# Read in-memory scene from standard input pipeline
cat my_scene.py | cad check --code - --strict

# Test parameter overrides headlessly
cad check scenes/parametric_demo.py --param "plate_length=120" --json
```

> **Windows speed note**: Always prefer `cad check <scene>` (subcommand via `cad.exe`) over
> `cad-check <scene>` (separate executable). The dedicated `cad-check.exe` incurs an extra
> Python interpreter startup cost per invocation – on Windows this adds ~0.5–1 s to every
> check. The `cad check` subcommand reuses the already-loaded interpreter and is noticeably
> faster in tight agent validation loops.

### 3. Interactive Viewer (`cad` or `cad-view`)
Launch interactive Dear PyGui 3D CAD viewer (or call the `cad_open_viewer` MCP tool when operating through the `cad-mcp` / `sanchousf-ai-toolkit-cad` MCP server without shell access):
```bash
# Launch default viewer scanning current directory for scenes
cad

# Launch viewer with an in-memory scene script (zero files created on disk)
cad --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)"

# Pipe in-memory scene script via standard input
cat my_script.py | cad --code -

# Launch specific scene file
cad -f scenes/my_scene.py

# Launch a windowless headless CAD bridge daemon on an auto-picked free port
# (ideal for agents inspecting .fbx/.stl/.py files, taking screenshots, measuring, or building/exporting meshes)
cad --headless -f assets/model.fbx
cad-bridge instances                          # discover all running GUI & headless viewers + ports
cad-bridge --port <PORT> screenshot snap.png --views front,side,top,iso
cad-bridge --port <PORT> shutdown             # cleanly stop the headless session when finished
```

#### 🤖 Headless CAD Workbench Workflow for AI Agents

Instead of trying to parse raw binary 3D files (`.fbx`, `.stl`, `.glb`, `.step`, `.blend`) or hand-writing raw triangle soup, **use a persistent headless CAD bridge session as your 3D visual workbench**:

1. **Inspecting & Understanding Existing 3D Files** (e.g., *"What's inside `character.fbx`?"* or *"How wide is the handle on `bracket.stl`?"*):
   - Launch a windowless session on an auto-picked free port: `cad_open_viewer(headless=True, scene_file="path/to/model.fbx")` (or `cad --headless -f path/to/model.fbx`).
   - Query the hierarchy & dimensions (`cad_bridge_tree`, `cad_bridge_object`, `cad_bridge_topology`, `cad_bridge_rig_check`), slice cross-sections (`section`, `scan-sections`, `slice-center`), or measure features (`measure`).
   - Render multi-view or zoomed-in screenshots (`cad_bridge_screenshot` with `views="front,side,top,iso"`, `focus="<PartName>"`, `xray_bones=True`) and **read the PNGs directly** to visually understand the asset.
2. **Constructing New 3D Assets Without Dealing With Raw Triangles** (e.g., *"Create a model of a sword and export it to GLB/STL"*):
   - Start a headless session (`cad_open_viewer(headless=True)`), then construct the model cleanly using high-level CAD primitives, `Sketch2D`, `ExtrusionModel`, `RevolveModel`, `SweepModel`, `LoftModel`, B-rep, or SDF CSG via `cad_bridge_push_code(port=<PORT>, ...)`.
   - Reuse the **same** warm headless session across iterations: tweak code → `screenshot` → visually inspect → refine proportions/details → run `print-check` / `topology` → `cad_bridge_export` to `.stl`, `.glb`, `.obj`, `.fbx`, `.step`, or `memory`.
3. **Working With Multiple Open Viewers (No Port Guessing)**:
   - When the user refers to an already-open viewer (e.g., *"look at the Charmander model I have open"*), call **`cad_bridge_instances`** (`cad-bridge instances`) first — it lists every live GUI and headless instance with its `port`, `mode`, `workspace`, `active_scene`, and `selected_object` (auto-pruning dead/crashed instances).
   - Always pass `port=<PORT>` on every call to your headless session so it never interferes with the user's interactive GUI viewer on `8765`.
4. **Always Clean Up**:
   - Call **`cad_bridge_shutdown(port=<PORT>)`** (`cad-bridge --port <PORT> shutdown`) as soon as your headless inspection or modeling task is done (headless sessions also auto-exit after `--idle-timeout`, default 15 min, as a safety net).

```bash
# Launch directory with auto-refresh
cad -d scenes/

# Launch viewer with live cross-section slicing along X axis at offset 0.0 mm
cad -s assembly_demo --slice --slice-axis X --slice-offset 0.0

# Launch viewer with inverted slice normal
cad -s housing --slice --slice-axis Z --slice-offset 15.0 --slice-flip

# Automatically detect internal hollow cavities and plug on startup
cad -s hornet_base --solidify

# Enable debug logging and full tracebacks on scene errors
cad --debug

# Force rendering mode (use --cpu for PRoot/Termux/software rendering without GPU)
cad --opengl
cad --cpu
```

**Live Slicing & Cavity Solidify Inspector**:
- **Cross-Section Clipping Plane**: The sidebar provides an interactive slice controller across 3 axes: `Z (Horizontal / Layers)`, `X (Side / Sagittal)`, and `Y (Front / Coronal)` with real-time slider controls and step buttons.
- **Capped Cross-Section Cuts**: Generates closed polygon caps over cut surfaces with hollow cavity awareness. Trapped internal air pockets and hollow voids remain visible and un-capped.
- **Relative Bounding-Box Centering**: When an object or sub-assembly is selected, slice offset `0.0 mm` centers precisely at the selected object's bounding-box center.
- **Cavity Solidify / Plug Workflow**:
  * For open shells (e.g. hollow bases open at the bottom), place the shell and a thin closure plate/cylinder into an `ObjectGroup`.
  * Select the group and click **Solidify** in the viewer (or run `cad-bridge solidify`).
  * The algorithm detects internal enclosed void cavities, extracts watertight solid plugs, and wraps the group and plug into an `SDFGroup` with boolean union (`CSGOperation.UNION`), preserving all unselected scene objects (screws, lids, fasteners).

**Multi-Scene Coexistence & In-Memory Tabs in Viewer**:
- The viewer displays all scenes in a single synchronized dropdown selector (`combo_scene_select`).
- In-memory scenes are tagged as `[Memory] SceneName` and coexist peacefully with on-disk scenes (`scenes/*.py`). Switching between them retains all states.
- Click **`+ New In-Memory Scene`** in the control panel to create a new blank in-memory scene without altering any files on disk.
- **Trusted Project Scope**: In-memory scenes created via **`+ New In-Memory Scene`** or **`cad-bridge push-code`** automatically inherit the currently open **Trusted Project Folder**'s scoped sandbox (assets, sibling modules, `.cad/cache`). When viewing an untrusted folder or `.cadpkg`, they stay isolated in zero-FS mode.

**Interactive Viewport Editing, Bones, Pivot & Scratchpad**:
- **Mouse Bone Selection & Posing**: Click any visible skeleton bone joint/segment in the viewport to select it (with hover highlight and repeat-click cycling through overlapping bones/meshes), then pose it live with `W` (Move) / `E` (Rotate) / `R` (Scale) in `WORLD` or `LOCAL` space. Use the **Nearby Bones** distance slider in Display Settings (`0 = All`) to hide distant bones when inspecting dense hand/face rigs.
- **Pickable 3D Orbit Pivot**: Press `P` (or click **Pivot (P)**), `Alt + Left Click`, or stationary **Middle Click** on any mesh surface or bone joint to pin that exact 3D point as the camera's orbit & zoom center (`Esc` or **Reset Pivot** clears it).
- **3D Scratchpad & Individual Stroke Eraser**:
  - `Ctrl + Left Drag`: Draw 3D polyline annotations onto object surfaces or in 3D view space.
  - `Ctrl + Right Click/Drag` (or toggle **Eraser Mode** with adjustable pixel radius in the Scratchpad panel): Erase individual strokes with live hover highlight (`Esc` exits Eraser Mode).
  - `C` / `1`–`8`: Cycle or quick-select active stroke color (`Yellow`, `Red`, `Green`, `Blue`, `Cyan`, `Purple`, `Orange`, `White`).
  - Scratchpad panel: Live color swatch, `0..255` RGBA picker, `Recolor Last Stroke`, `Sweep to Solid`, and `Stroke to Polyline`.
- **Global Undo / Redo**: `Ctrl + Z` (Undo) and `Ctrl + Y` / `Ctrl + Shift + Z` (Redo) — plus top-sidebar **Undo** / **Redo** buttons — work globally across object/bone transforms, pose resets, visibility, object parameters, SDF operators, scratchpad draw/erase/recolor/clear, measurements, and orbit pivots.

### 4. Headless Exporter (`cad-save` or `cad save`)
Generate 3D files headlessly from scenes without opening any GUI window:
```bash
# Export STL directly from an in-memory Python script (zero files created on disk)
cad save --code "from cad.scene import BoxModel, CylinderModel; model = BoxModel(30, 20, 10).difference(CylinderModel(4, 14))" -o output/model.stl

# Export STL from standard input pipeline
cat my_script.py | cad save --code - -o output/piped.stl --merge

# Exact 2-Manifold CSG Boolean Merge (lossless precision, crisp faces, instant via Manifold3D)
cad save -s assembly_demo -e output/model.stl --merge

# Volumetric SDF Mesh Merge (for smooth organic fillets / blends via Marching Cubes)
cad save -s assembly_demo -e output/model.stl --sdf-merge smooth_union --sdf-k 2.0 --voxel-size 0.2

# Universal Export (auto-detects .stl, .obj, .glb, .3mf, .fbx, .ply, .dxf, .svg)
cad save -s my_scene -e output/model.glb --progress
cad save -s my_scene -e output/model.fbx

# Export STL in human-readable ASCII format instead of default binary
cad save -s my_scene -e output/model.stl --ascii

# Detect internal hollow cavities and plug them solid before export
cad save -s hornet_base -o output/solid_base.stl --solidify

# Plug specific 1-based cavity indices (e.g. cavity 1 only)
cad save -s enclosure -o output/plugged.stl --solidify --plug-indices 1 --cavity-min-vol 20.0

# In-Memory Direct Export (zero files written to disk; returns raw bytes or base64 JSON)
cad save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)" --memory --format stl --json

# Pipe raw binary/text export stream directly to standard output
cad save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)" -o - --format stl > output.stl

# Enable debug mode to print full tracebacks if a scene crashes
cad save -s my_scene -e output/model.stl --debug
```

> **Unified CLI Options**:
> - **Scene Selection**: `-s`, `-f`, `--scene`, `--scene-file` (accepts scene stem name, display name, or direct `.py` path).
> - **In-Memory Scene**: `--code "<code>"` or `--code -` (stdin).
> - **In-Memory & Stdout Export**: `--memory` / `--bytes` / `--to-bytes` (serializes geometry to memory without disk write; returns raw bytes programmatically or base64 in `--json`); `-o -` / `--stdout` (pipes raw bytes to stdout).
> - **ASCII STL Output**: `--ascii` / `--ascii-stl` (or format `stl_ascii` / `stla`) exports STL as human-readable ASCII text (`solid ... facet normal ... vertex ... endfacet ... endsolid`) instead of default binary.
> - **Post-Boolean STL Cleanup**: `--cleanup` (or individual `--prune-slivers` / `--unpinch`), `--min-volume <mm³>` (default `1.0`), and `--unpinch-offset <mm>` (default `0.002`) prune small disconnected boolean slivers and separate pinched duplicate-coordinate vertices before export.
> - **Unified Export Target**: `-e`, `-o`, `--export`, `--output` (auto-detects format from `.stl`, `.obj`, `.glb`, `.3mf`, `.fbx`, `.ply`, `.dxf`, `.svg`).
> - **Solidify / Cavity Plugging**:
>   - `--solidify` (aliases: `--fill-cavity`, `--plug-cavity`): Scans for enclosed cavities and plugs them with boolean union before export.
>   - `--cavity-algorithm` / `--cavity-algo`: Algorithm to use: `manifold` (exact 2-manifold B-Rep negative shell decomposition), `linear_slice` (1st-order smooth ruled lofts), or `step_slice` (staircase step extrusions). Default: `manifold`.
>   - `--auto-cap` / `--no-auto-cap`: Automatically caps boundary openings at upper/lower bounds with bounding geometry in manifold mode (`default: False`). Set `--no-auto-cap` when relying on targeted custom hole/socket seals.
>   - `--cavity-max-z` / `--max-coord`: Upper boundary cutoff coordinate in mm along the cavity axis.
>   - `--cavity-min-z` / `--min-coord`: Lower boundary cutoff coordinate in mm along the cavity axis.
>   - `--cavity-step`: Layer slicing step increment in mm for slice-based detection (default: `0.5`).
>   - `--plug-indices`: Comma-separated list of 1-based cavity indices to plug (e.g. `1` or `1,3`). Omit to plug all.
>   - `--cavity-min-vol`: Minimum cavity volume in mm³ (default: `50.0`).
>   - `--cavity-axis`: Slicing scan axis (`Z`, `X`, `Y`).
> - **Merging Strategy**:
>   - Use `--merge` (or `-m`, `--boolean-merge`) for mechanical assemblies and solid CAD models. It performs an exact 2-manifold CSG boolean union using `manifold3d` with **zero voxelization**, zero precision loss, crisp edges, and near-instant execution.
>   - Use `--sdf-merge [op]` (aliases: `--merge-sdf`, `--sdf-op`) for organic shapes or procedural smooth blending (e.g. `smooth_union`, `smooth_difference`) with `--sdf-k` blend radius. Set `--voxel-size` (e.g. `0.2` or `0.08`) for fine features.
> - **Headless Snapshot Rendering**:
>   - Use `-i <path.png>` / `--image <path.png>` (e.g. `cad save -s my_scene -i preview.png --resolution 1280x720`) to render PNG/JPEG previews headlessly without opening the GUI. Supports `--camera-position`, `--camera-orientation`, `--camera-target`, `--render-mode`, `--show-bbox`, `--show-grid`, `--show-axes`, `--show-bones`, `--xray-bones`, `--bone-labels`, `--views front,side,iso`, `--focus <name>`, `--param key=val`, and `--code -`.


### 5. Collab Bridge (`cad-bridge`)
REST/WebSocket IPC bridge for programmatic inspection and control of a running viewer instance:
```bash
# Query active scene, selection, and viewport stats
cad-bridge status --json

# List active scene and all available scenes (on-disk and in-memory)
cad-bridge scenes

# Switch between scenes in the running viewer
cad-bridge scene "in_memory_fox"
cad-bridge scene "parametric_demo"

# Create a brand new isolated in-memory scene without modifying on-disk scenes
cad-bridge new-scene "Minecraft Fox"

# Inject or hot-reload in-memory Python script code into running viewer (zero files created)
cad-bridge push-code "from cad.scene import CylinderModel; model = CylinderModel(10, 30)" my_part

# Pipe Python scene code directly from stdin into running viewer
cat scene.py | cad-bridge push-code - my_part

# Push an entire CAD project directory (cad.config.json / scenes/) to running viewer
cad-bridge push-project .
cad-bridge push-project /path/to/project default_scene --replace

# Fetch and inspect the active scene's Python source code
cad-bridge code

# Inspect object hierarchy tree
cad-bridge tree --json

# Inspect primitives/operations schema via running viewer
cad-bridge schema BoxModel

# Check latest domain or runtime error
cad-bridge last-error

# Validate a scene change or transform before execution
cad-bridge validate scenes/my_scene.py

# Export active model directly from running viewer to STL/GLB (file or memory)
cad-bridge export output/model.stl
cad-bridge export memory --format stl --json

# Query scratchpad 3D annotations with colors, lengths, centroids, closed-loop flags, and bounds (JSON)
# Always check drawings --json + screenshot when the user refers to what they drew in the viewer!
cad-bridge drawings --json

# Query or set active scratchpad drawing color
cad-bridge color
cad-bridge color red
cad-bridge color green 1   # Recolor stroke #1 to green

# Clear all scratchpad drawings
cad-bridge clear-drawings

# Convert last stroke to a 3D swept solid CADPart (or specify index and radius)
cad-bridge sweep -1 2.5

# Convert stroke to a PolylineModel
cad-bridge polyline -1 1.5

# Interactive cross-section slicing plane
cad-bridge section Z 5.0          # Set horizontal slice at +5.0 mm
cad-bridge section X 0.0 --flip   # Set sagittal slice at 0.0 mm with inverted normal
cad-bridge section clear          # Disable clipping plane

# Cavity solidification & plug creation
cad-bridge solidify                                             # Solidify active model with default manifold detection
cad-bridge solidify --algorithm linear_slice --step 0.4         # Solidify using smooth ruled layer lofts
cad-bridge plug "Housing" --plug-only                           # Extract cavity plug only without merging
cad-bridge plug "Base" --plug-only --no-auto-cap --max-z 16.8   # Plug with targeted boundaries and preserved sockets

# Deep topology, printability, cross-section centering, anatomy scanning, rig QA, and instant viewport snapshots
cad-bridge topology --json
cad-bridge print-check --details --json                         # Live printability & exact defect edge coordinates/shell breakdown
cad-bridge slice-center 15.0,-2.0,110.0 Z --json
cad-bridge scan-sections Z 24 --json
cad-bridge rig-guides check --json                              # Validate guide pin SDF containment, part & L/R symmetry
cad-bridge rig-guides set-pins --pins-file pins.json            # Batch-update guide pins in one call (no mirroring)
cad-bridge rig-check --json
cad-bridge snapshot preview.png                                 # Instant live viewport framebuffer grab (no scene rebuild)
cad-bridge snapshot preview.png --live --resolution 1280x720    # Resized live viewport snapshot
cad-bridge screenshot guides_xray.png front,side,iso --xray-guides --guide-labels --rulers
cad-bridge screenshot rig_xray.png front,side,iso --xray-bones --bone-labels
cad-bridge screenshot hand_check.png front,side --xray-bones --focus Hand_L

# SDF Inspection (also exposed as MCP tool `cad_bridge_sdf`): stats, point probing, gradient flows, extrema, live config & SDF screenshots
cad-bridge sdf status --json                                    # Live viewer SDF config + target SDF summary (bounds, global min/max, volume)
cad-bridge sdf stats "Housing" --sdf-res 32 --json              # Target SDF summary for a specific object
cad-bridge sdf probe "0,0,10;5,0,10" --object "Housing" --json  # SDF value, region, gradient, Laplacian, Hessian eigenvalues & ShapeType
cad-bridge sdf flows "Housing" --direction descent --stride 2.5 --json  # 3D gradient-descent streamlines toward local minima (or --direction ascent, --seeds "x,y,z;...")
cad-bridge sdf extrema "Housing" --sdf-res 32 --json            # Global min/max, settled interior local minima (Hessian ShapeType), discrete local maxima & saddles (or subcommands: minima, maxima, saddles)
cad-bridge sdf screenshot sdf_slice.png --sdf-mode 2d_slice --slice-axis Z --slice-offset 0.0 --hessian --view iso  # Offscreen OpenGL SDF screenshot (modes: 2d_slice, opaque_3d, transparent_3d, grid_points, streamlines, iso_opaque, iso_transparent, iso_wireframe)
cad-bridge sdf enable 2d_slice --sdf-res 32 --hessian           # Enable/configure live SDF overlay in viewer (or `sdf disable`, `sdf config ...`)
```

#### Checking `cad-bridge` Output & Error Reference
**Always inspect `cad-bridge` output and exit codes after every call** — never assume a command succeeded just because the CLI returned quickly:
1. **Check exit code & stdout/stderr**: Non-zero exit codes (`1` or `2`), `[CollabBridge Client ...]` lines, or JSON responses containing `"error"`, `"status": "error"`, or `"valid": false` indicate failure.
2. **Check async viewer errors with `cad-bridge last-error`**: Mutating commands (`push-code`, `push-project`, `scene`, `reload`, `solidify`, `export`, `auto-rig`) queue work on the viewer's main thread and return HTTP 200 (`queued`/`ok`) immediately. Always run `cad-bridge last-error` (or `cad-bridge status --json`) afterward to catch script syntax/runtime errors or geometry exceptions.

| Output / Error Pattern | Meaning | Action |
| :--- | :--- | :--- |
| `[CollabBridge Client] CAD Viewer is not currently running on port <P> (Connection Refused).` *(exit 2)* | No viewer is listening on port `<P>`, or viewer was started with `--no-bridge` / a different port. | Start `cad` (or check active port in `cad.config.json` / pass `-p <port>`). |
| `[CollabBridge Client Error] <msg>` *(exit 1)* | Local CLI/client failure (unknown command, missing local file, bad CLI argument value, or timeout). | Read `<msg>`, fix the argument or file path, and retry. |
| `[CollabBridge CLI] Skipping conflicting argument ...` / `reserved global flag` *(stderr log)* | A bridge command registered a flag that collides with a global flag or another command's incompatible definition. The CLI still runs, but that flag is disabled for that command. | Do not rely on the skipped flag — use a non-conflicting flag alias, positional argument, or direct HTTP endpoint instead, and upgrade `sanchousf-ai-toolkit-cad` (or report the logged message). |
| `usage: cad-bridge ... error: unrecognized arguments` / `invalid choice` / `Empty command segment around '--then'` *(exit 2)* | CLI syntax error (typo in subcommand/flag, unsupported option value, or malformed `--then` chain). | Run `cad-bridge --help` or check `references/cli_reference.md` for valid flags. |
| `{"error": "No active model"}` / `{"error": "No model active"}` *(HTTP 404)* | Viewer is running, but no scene/model is currently loaded (or the active scene failed to build). | Load a scene (`cad-bridge scene <name>` or `push-code`) and check `cad-bridge last-error`. |
| `{"error": "Object '<name>' not found"}` / `Unknown POST endpoint` / `Path '...' not found` *(HTTP 404)* | Target object/scene name does not exist in the active tree, or the viewer version lacks that endpoint. | Inspect names via `cad-bridge tree --json` / `cad-bridge scenes`, or upgrade `cad`. |
| `{"error": "Missing '...' parameter ..."}` / `Invalid JSON body` / `Unknown weight_method` *(HTTP 400)* | Required parameter missing or malformed (e.g. coordinates not `[x, y, z]`, invalid enum value). | Fix the command arguments or JSON payload and retry. |
| `{"error": "HTTP 500: ..."}` / `{"status": "error", "error": "..."}` *(HTTP 500)* | Unhandled server-side exception inside the viewer during snapshot, export, topology, or analysis. | Read the `"error"` message and run `cad-bridge last-error` for full context. |
| `cad-bridge last-error` returns `Error loading in-memory scene: ...` / `Error loading project: ...` / `Error executing action ...` | Asynchronous failure in pushed scene code, project loader, or queued viewer action. | Fix the reported Python/geometry error in your scene code and re-push via `cad-bridge push-code`. |

### 6. File Objects & External 3D Asset Loading (`FileModel`)
Seamlessly import existing 3D assets (3MF, STL, OBJ, PLY, GLB, GLTF, BLEND) and external Python scenes (`.py`) into CAD scenes with full spatial transformations, multi-part grouping, and exact Signed Distance Field (SDF) evaluation:
```python
from cad.scene import CadScene, FileModel, BoxModel, CylinderModel, ObjectGroup

class CombinedEnclosureScene(CadScene):
    name = "Enclosure with Imported 3D Asset"

    def __init__(self):
        super().__init__()
        # 1. Universal polymorphic loading:
        # - Single-mesh files return MeshFileModel.
        # - Multi-part files (e.g. 3MF with multiple parts, GLTF with nodes) load as FileGroupModel.
        # - External Python scripts (.py) load as SceneFileModel.
        self.part = FileModel(
            "assets/bracket.3mf",
            position=(0.0, 0.0, 10.0),       # [X, Y, Z] translation in mm
            rotation=(0.0, 0.0, 45.0),       # Euler rotation [rx, ry, rz] in degrees
            scale=1.0,                       # Uniform float or [sx, sy, sz]
            color=(70, 140, 220, 255),       # RGBA color tuple (0-255)
        )

        # 2. Add procedural elements and CSG booleans:
        # File models support exact Euclidean SDF & Manifold3D booleans
        self.base = BoxModel(100.0, 80.0, 10.0)
        self.model = self.part.union(self.base)

    def construct_model(self):
        return self.model
```

**Key Capabilities**:
- **Automatic Multi-Object Grouping**: If a file contains multiple objects (such as 3MF files with multiple items/components), `FileModel` returns `FileGroupModel` (subclass of `ObjectGroup`). Children are preserved in `.children` with their relative transforms and names intact.
- **FBX Material Groups & Disconnected Islands**: Loaded FBX meshes expose `mesh.material_groups` (face/vertex indices per FBX material name such as `Eyeballs`, `Teeth`, `Skin`), `mesh.get_material_vertex_mask("eyeball")`, optional `FileModel(path, split_by_material=True)`, and `mesh.split_islands()` / `mesh.get_islands_info()`.
- **Exact Triangle Mesh Signed Distance Field (SDF)**: Evaluates exact Euclidean distance to triangle surfaces via 7-region Voronoi projection accelerated with `scipy.spatial.cKDTree`. Watertight meshes accurately determine interior points ($< 0$) vs exterior points ($> 0$). Open meshes evaluate unsigned distance ($\ge 0$).
- **Path Resolution**: Relative paths resolve automatically relative to the caller script directory (`__file__`), the current working directory, or the workspace root.
- **Direct CLI Opening & Conversion**: Open 3D files directly into the interactive viewer (`cad part.3mf` or `cad -f part.stl`) or convert formats headlessly (`cad save -s part.3mf -e output/part.stl`).

### 7. PEP 484/561 Type Stubs (`.pyi`) & Static Autocompletion
The package is PEP 561 typed (`py.typed` marker and `.pyi` stubs across all modules). Scene authors and AI coding assistants have full typed access, parameter tooltips, and static validation for all primitives, CSG booleans, parametric sketches, assemblies, SDF meshing, and exporters:
```python
from cad.scene import BaseScene, CadScene, FileModel, BoxModel, CylinderModel, OriginMode, MeshObject
from cad.core.modeling import Sketch2D, ExtrusionModel, Assembly, MateConstraint, MateType
from cad.core.sdf import SDFModel, SDFUnion, SDFBlend, TriangleMeshSDF
from cad.core.io import CADExporter, CADLoader
```

---

## 🏛️ Engine Lifecycle & Architectural Contracts

When writing scenes that inherit from `BaseScene`, adhere to the 3 distinct engine execution phases:

### Phase 1: Instantiation (`__init__`)
- **Responsibility**: Initialize instance attributes, assign default parameter values, and evaluate the initial model (`self.model = self.construct_model()`).
- **Performance Warning**: **Always set `self.model = self.construct_model()` in `__init__`**. If `__init__` is omitted or `self.model` is left `None`, `BaseScene.get_model()` falls back to calling `self.construct_model()` on every viewport query/frame, causing 1–3 FPS lag for procedural or CSG meshes.
- **Contract**: **Never use `dearpygui` inside a scene**. Scenes run inside an out-of-process OS sandbox (Windows AppContainer + hidden desktop / Linux `bwrap` / macOS Seatbelt with no display server), so GUI toolkits cannot render into the viewer — use `SceneUI` in `setup_ui(self, ui: SceneUI)` instead.

### Phase 2: Declarative UI Setup (`setup_ui(self, ui: SceneUI)`)
- **Responsibility**: Declares interactive controls as pure JSON-serializable data via `SceneUI`. The trusted host renders native widgets and forwards parameter edits / button actions over IPC.
- **Contract**:
  - Signature is `def setup_ui(self, ui: SceneUI) -> None:`.
  - Value controls (`ui.slider_float`, `ui.slider_int`, `ui.drag_float`, `ui.drag_int`, `ui.checkbox`, `ui.combo`, `ui.input_text`, `ui.color_edit`) bind their first argument `key` directly to `self.<key>`: they auto-read `default` from `getattr(self, key)`, validate/clamp values, write `setattr(self, key, val)`, call optional `on_change(val)` (useful for nested objects or custom logic), and trigger `construct_model()` unless `rebuild=False` is passed. Always pass `label="..."` as a keyword argument for readability.
  - Buttons (`ui.button`, `ui.async_button`) require an explicit `action=` callback (e.g. `action=self.construct_model`) or an `on_action(self, action_key)` override — clicking a button with neither is a no-op. Use `ui.button(key, label=..., action=...)` for instant actions and `ui.async_button(key, label=..., busy_label="Applying... {percent}% ({elapsed:.1f}s)", action=...)` for heavy non-blocking rebuilds.
  - Organize > 6 controls into `with ui.section("Section Name", default_open=True):` blocks, and keep labels concise (1–3 words) with optional `tooltip="..."`.
  - All internal CAD data lives under `.cad/` (`.cad/cache/`, `.cad/tmp/`, `.cad/settings.json`), managed via `CADPaths`.

### Scene Loading Progress Bar (`report_progress`)
When switching or reloading scenes in the viewer, `SceneViewerApp` loads the scene asynchronously on a background thread and displays a left-panel loading spinner + progress bar so the window never freezes:
- **Indeterminate by default**: If a scene does not report progress, the bar pulses smoothly with elapsed time and no fake percentages.
- **Real progress & custom stages**: Call `self.report_progress(progress, stage)` (or `self.set_progress(...)`, `self.set_loading_stage(stage)`, or standalone `report_scene_progress(...)`) inside `__init__()` or `construct_model()`:
  ```python
  self.report_progress(0.20, "Generating terrain heightfield...")
  # ...
  self.report_progress(0.65, "Sculpting cleaved rocks...")
  # ...
  self.report_progress(0.90, "Running CSG union & cleanup...")
  ```
  Pass `progress=None` with `stage="..."` to update only the stage text while staying indeterminate. Safe no-op in headless `cad check` / `cad save` runs.

### Phase 3: Model Evaluation (`construct_model` & `get_model`)
- **Responsibility**: Pure function of the scene parameters that returns a watertight 3D entity (`MeshObject`, `ObjectGroup`, or `CSGNode`).
- **Contract**:
  - Must return a valid non-`None` object.
  - Must handle parameter edge cases cleanly (e.g. clamp negative dimensions).
  - **Model Caching & `get_model()` Contract**: `BaseScene.get_model()` automatically checks `self.model` to return the cached evaluation in $O(1)$ time without re-running boolean operations every frame (60 FPS rendering loop).
  - **Do NOT override `get_model()` with `return self.construct_model()`**: Overriding `get_model()` to call `construct_model()` bypasses caching and forces expensive geometry recalculations on every frame.
  - **Overriding `get_model()`**: `get_model()` can be overridden if necessary (e.g. for dynamic dispatch or specialized behavior), but in this case caching the model in `self.model` must be done manually.

---

## 🌐 Coordinate Standards & Units

| Property | Rule / Standard | Notes |
| :--- | :--- | :--- |
| **Units** | **Millimeters (mm)** | 1.0 unit = 1.0 mm across all primitives, sketches, and exports. |
| **Axes Orientation** | **+Z is Up**, Right-handed | +X: Right, +Y: Forward/Depth, +Z: Elevation/Height. |
| **OriginMode** | `OriginMode.GROUND` vs `CENTER` | `OriginMode.GROUND`: Z=0 is bottom plane (flush on print bed).<br>`OriginMode.CENTER`: Bounding box centered at (0, 0, 0). |
| **Polygon Rotation** | Right-Hand Rule | Positive rotation angles rotate counter-clockwise around the positive axis. |

---

## 🧩 Scene Design, Multi-Scene Projects & Assembly Best Practices

Unless instructed otherwise, follow these engineering conventions when authoring parts and multi-part assemblies:

1. **Multi-Scene Projects (`scenes/` + `cad init`)**:
   - When a project has multiple parts or scenes, place each part in its own module inside the `scenes/` folder and initialize the project with `cad init [dir] --json` (creating `cad.config.json` / `.cadrc`) so the CAD viewer auto-discovers all scenes (the running viewer also watches for newly created `cad.config.json` / `scenes/*.py` files).
   - If a viewer instance is already running, push an entire project with `cad-bridge push-project [dir]` or hot-reload individual scenes with `cad-bridge push-code - <scene_name>` without restarting the viewer.
2. **Prefer Primitives & SDF Operations**:
   - Prefer 3D primitives (`BoxModel`, `RoundedBoxModel`, `CylinderModel`, `ConeModel`, `SphereModel`, `TorusModel`) combined with `SDFGroup` (`UnionOp`, `DifferenceOp`) over raw polygon point lists where possible — this produces cleaner, higher-quality, watertight manifold geometry.
   - Use `ObjectGroup` and `SDFGroup` with **proper descriptive names** for every part and sub-assembly (e.g. `SDFGroup("Base_Tub", ...)`, `ObjectGroup("Pots", [...])`).
3. **Local Origin First, Transform Last**:
   - Build every part at its own **local origin** `(0, 0, 0)` (centered in XY, `Z = 0` at its bottom plane).
   - Never bake assembly or print-bed coordinates into a part's internal geometry; position parts in assembled or slicer views solely via transforms (`.translate(...)`, `.rotate_x(...)`, etc.).
4. **Optimize for Fast Interactive Editing**:
   - Cache evaluated part meshes (e.g. `CADPart(name=..., vertices=..., faces=...)` keyed by geometry parameters, or `@memoize_geometry()`) so view-only toggles (such as **Assembled View** vs **On Slicer View**) only update transforms without re-running CSG booleans.
   - For repeated identical parts (e.g. grids of pots, fasteners, ribs), evaluate the prototype mesh **once** and `.copy()` + `.translate()` each instance instead of repeating CSG booleans $N$ times.
   - Use practical tessellation (`segments=10..16` for small ribs/details, `32..48` for primary cylinders/cones) to keep interactive updates snappy.

---

## ⚠️ Known Anti-Patterns & Pitfalls

1. **Mutating `ObjectGroup.objects` during iteration**:
   * *Anti-pattern*: Iterating over `group.objects` and appending or deleting children in place.
   * *Fix*: Create a copy list `for obj in list(group.objects):` or instantiate a new `ObjectGroup`.
2. **Using `dearpygui` Inside a Scene**:
   * *Anti-pattern*: Calling `dearpygui` (`dpg.*`) inside a `.py` scene file. Because scenes run in an isolated out-of-process worker with no access to the host viewer's window or display, direct GUI calls cannot attach to the sidebar.
   * *Fix*: Use `from cad.scene import SceneUI` and declare widgets in `def setup_ui(self, ui: SceneUI) -> None:`.
3. **Non-Manifold / Coincident CSG Booleans**:
   * *Anti-pattern*: Cutting a hole with a cylinder that has the exact same height and flush coplanar faces as the box. Coincident planar faces cause mathematical ambiguity in polygon clipping.
   * *Fix*: Extend cutting cylinders slightly past both surfaces (e.g. `height = box_height + 2.0`, positioned at `z = -1.0`).
4. **Zero-Thickness / Infinitesimal Geometry**:
   * *Anti-pattern*: Extrusions with height <= 0 or sketch offsets that collapse geometry to zero area.
   * *Fix*: Enforce minimum feature size: `height = max(0.1, requested_height)`.
5. **`ObjectGroup` & `CADPart` Constructor Signature**:
   * *Anti-pattern*: Calling `ObjectGroup(body, head, name="Fox")` or `CADPart(verts, faces, name="Part")`. The first positional parameter of both `ObjectGroup` and `CADPart` is `name`, so passing `name=...` as a keyword argument alongside positional arguments raises `TypeError: ... got multiple values for argument 'name'`.
   * *Fix*: Always pass `name` first (`ObjectGroup("Fox", [body, head])`), use keyword arguments (`CADPart(name="Part", vertices=verts, faces=faces)`), or use `CADPart.from_mesh(verts, faces, name="Part")` and `ObjectGroup.from_objects([body, head], name="Fox")`.
6. **Animated Scenes Without `is_animated` Flag**:
   * *Anti-pattern*: Updating child transforms in a loop without setting `is_animated = True`. The CAD viewer caches OpenGL VBO vertex buffers for stationary scenes and will not re-upload geometry.
   * *Fix*: Declare `is_animated: bool = True` on the `BaseScene` class. The viewer then queries `get_model()` every frame and forces GPU VBO buffer recreation (`reload_geometry=True`).
7. **`BaseScene` vs `CadScene` & Model Caching Contract**:
   * *Anti-pattern*: Omitting `__init__` (leaving `self.model` unset) or overriding `def get_model(self): return self.construct_model()`. The 3D viewport queries `get_model()` every frame (~60 FPS). When `self.model` is missing or `get_model()` bypasses it, `BaseScene.get_model()` falls back to `self.construct_model()`, forcing the engine to recalculate boolean operations, mesh slices, and procedural geometry from scratch every frame (1–3 FPS).
   * *Fix*: Define `construct_model()` and initialize `self.model = self.construct_model()` in `__init__` (after `super().__init__()`). Do not override `get_model()` unless necessary; `BaseScene.get_model()` returns `self.model` automatically. `get_model()` can be overridden if necessary, but in this case caching the model must be done manually.
8. **Accessing Children in Multi-Mesh `FileModel` Containers**:
   * *Anti-pattern*: Expecting `FileModel("multi.3mf").vertices` to contain all vertices directly without checking children.
   * *Fix*: Multi-object files return a `FileGroupModel`. Access individual sub-components via `model.children` (e.g. `[c.name for c in model.children]`).

---

## 📐 Modeling Recipes & Patterns

### Recipe 1: 2D Sketch to 3D Extrusion with Holes
The most robust approach for mechanical CAD parts:
```python
from cad.scene import Sketch2D, ExtrusionModel, CADExporter

# 1. Base 2D sketch with rounded corners
base_sketch = (
    Sketch2D.rectangle(length=100.0, width=60.0)
    .fillet(radius=5.0)
)

# 2. Mounting holes sketch (subtracted in 2D before extrusion)
hole1 = Sketch2D.circle(radius=4.0, center=(-35.0, -15.0))
hole2 = Sketch2D.circle(radius=4.0, center=(35.0, -15.0))
hole3 = Sketch2D.circle(radius=4.0, center=(-35.0, 15.0))
hole4 = Sketch2D.circle(radius=4.0, center=(35.0, 15.0))

sketch_with_holes = base_sketch.difference(hole1).difference(hole2).difference(hole3).difference(hole4)

# 3. Extrude into solid 3D mesh
part = ExtrusionModel(sketch=sketch_with_holes, height=12.0)

# 4. Save to STL
CADExporter.export(part, "bracket.stl")
```

### Recipe 2: Manifold 3D CSG Booleans
Combine solid 3D models with watertight boolean operations backed by `manifold3d`:
```python
from cad.scene import BoxModel, CylinderModel, OriginMode, CADExporter

# Create main housing body
body = BoxModel(length=50.0, width=50.0, height=30.0, origin_mode=OriginMode.CENTER)

# Create bore hole cylinder along Z axis (extended by 4mm to prevent coincident coplanar faces)
cutter = CylinderModel(radius=15.0, height=34.0, origin_mode=OriginMode.CENTER)

# Perform exact boolean subtraction
result = body.difference(cutter)

# Export watertight manifold mesh
CADExporter.export(result, "bored_block.stl")
```

### Recipe 3: Parametric Scene for Interactive Viewer & Headless Validator
```python
from __future__ import annotations
from cad.scene import BaseScene, SceneUI, BoxModel, CylinderModel, OriginMode, MeshObject

class ParametricHousingScene(BaseScene):
    name: str = "Parametric Housing"

    def __init__(self):
        super().__init__()
        self.length = 60.0
        self.width = 40.0
        self.height = 25.0
        self.hole_radius = 8.0
        # Phase 1: Pure headless initialization
        self.model: MeshObject = self.construct_model()

    def construct_model(self) -> MeshObject:
        body = BoxModel(length=self.length, width=self.width, height=self.height, origin_mode=OriginMode.CENTER)
        hole = CylinderModel(radius=self.hole_radius, height=self.height + 4.0, origin_mode=OriginMode.CENTER)
        return body.difference(hole)

    def get_model(self) -> MeshObject:
        return self.model

    def setup_ui(self, ui: SceneUI) -> None:
        # Phase 2: Sandbox-safe declarative UI controls
        with ui.section("Housing Parameters", default_open=True):
            ui.slider_float("length", label="Length", min=20.0, max=120.0)
            ui.slider_float("width", label="Width", min=20.0, max=80.0)
            ui.slider_float("height", label="Height", min=10.0, max=50.0)
            ui.slider_float("hole_radius", label="Hole Radius", min=2.0, max=18.0)
```

### Recipe 4: Dynamic 60 FPS Animated Scene & In-Memory Bridge Control
Scenes declare `is_animated = True` to enable smooth 60 FPS live animation in the viewer. The rendering loop evaluates `get_model()` every frame and invalidates the OpenGL VBO geometry cache:
```python
import time
import numpy as np
from cad.scene import BaseScene, BoxModel, CylinderModel, ObjectGroup, OriginMode

class AnimatedRobotScene(BaseScene):
    name: str = "Animated Robot"
    is_animated: bool = True  # Tells viewport renderer to refresh geometry at 60 FPS

    def __init__(self):
        super().__init__()
        self.base = CylinderModel(radius=15, height=6, origin_mode=OriginMode.GROUND)
        self.base.color = (0.2, 0.4, 0.8, 1.0)
        self.arm = BoxModel(length=30, width=6, height=6, origin_mode=OriginMode.CENTER)
        self.arm.color = (0.9, 0.5, 0.1, 1.0)
        self.model = ObjectGroup("RobotArm", [self.base, self.arm])

    def construct_model(self):
        t = time.perf_counter()
        angle = np.sin(t * 3.0) * 45.0  # Oscillate between -45 and +45 deg
        self.arm.rotate_z(angle)
        return self.model

    # In animated scenes (is_animated = True), re-evaluating each frame is intended:
    def get_model(self):
        return self.construct_model()
```
Load directly into the running viewer with zero disk footprint:
```bash
cad-bridge push-code - my_robot << 'EOF'
# (Paste scene Python code here)
EOF
```

### Recipe 5: Loading & Combining External File Assets (3MF, STL, OBJ)
Import an external CAD asset and perform CSG booleans or spatial alignment:
```python
from cad.scene import CadScene, FileModel, CylinderModel

class MountedPartScene(CadScene):
    name = "Mounted 3MF Part"

    def __init__(self):
        super().__init__()
        # Load external asset (e.g. 3MF with multi-body components)
        self.part = FileModel("bracket.3mf", position=(0.0, 0.0, 10.0))

        # Carve mounting hole directly through the imported mesh
        hole_cutter = CylinderModel(radius=3.0, height=50.0).translate(x=20.0, y=0.0)
        self.model = self.part.difference(hole_cutter)

    def construct_model(self):
        return self.model
```

### Recipe 6: First-Class Cavity Detection & Solidify Plugging Workflow
Detect hollow interior cavities or solidify open shells declaratively using first-class `SolidifyOp` and `CavitiesOp` / `PlugOp`:
```python
from cad.scene import (
    CadScene,
    FileModel,
    CylinderModel,
    SDFGroup,
    SolidifyOp,
    CavitiesOp,
    PlugOp,
    UnionOp,
    Axis,
    Vector3,
)

# 1. Load an open-bottom hollow model (e.g. hornet_base.stl)
base = FileModel("hornet_base.stl")

# 2. Cover opening with a thin flush seal cylinder
cx, cy = 374.0, 110.0
bottom_seal = CylinderModel(radius=78.34, height=0.3).translate(cx, cy, -0.3)

# 3. Declarative Solidify: automatically detects enclosed cavity voids and fuses the solid plug
solidified_base = SDFGroup(
    name="Hornet_Base_Solidified",
    objects=[base, bottom_seal],
    op=SolidifyOp(axis=Axis.Z, max_z=16.8, min_volume=500.0, step=0.4),
)

# 4. Or extract solely the solid cavity plug
cavity_plug = SDFGroup(
    name="Hornet_Cavity_Plug",
    objects=[base, bottom_seal],
    op=CavitiesOp(axis=Axis.Z, max_z=16.8, min_volume=500.0, step=0.4),
)

# 5. Multi-part composition via standard UnionOp
multi_part = SDFGroup(
    name="Composed_Base",
    objects=[base, cavity_plug],
    op=UnionOp(),
)
```

---

## 🕳️ Comprehensive Guide: Sealing Holes, Filling Voids, and Creating Plugs

When 3D printing or manufacturing hollow parts, you frequently need to seal openings, eliminate internal suction cavities, or create removable plugs. Depending on whether your model is fully watertight, has planar open boundaries, or contains delicate mounting sockets that must remain open, select the appropriate method from the table and recipes below.

### Void Topology Classification
1. **Enclosed Internal Voids**: Trapped air pockets completely encapsulated within solid walls (no exterior opening).
2. **Open-Boundary Shell Cavities**: Hollow shells open to the environment at planar boundaries (e.g. open bottom rim on the build plate).
3. **Complex Cavities with Functional Pockets & Leak Holes**: Models that have intentional mounting holes/sockets (e.g. feet sockets) open to the outside, but whose floors connect via leak holes into an internal hollow body.

---

### Method Comparison & Decision Matrix

| Method | Best For | Socket / Feature Preservation | Watertight Guarantee | Algorithm / Operator |
| :--- | :--- | :--- | :--- | :--- |
| **Method A: Analytical Manifold Auto-Cap** | Planar cutoff shells where all openings should be capped shut | ❌ Caps everything at boundary | 100% Manifold B-Rep | `CavityAlgorithm.MANIFOLD` + `auto_cap=True` |
| **Method B: Targeted Perimeter Patch** | Open sockets/pockets that must remain open while sealing internal leaks | ✅ Keeps sockets completely open | 100% Manifold B-Rep | `CavityAlgorithm.MANIFOLD` + `auto_cap=False` + Custom CADPart |
| **Method C: Geometric Primitive Seal** | Simple circular or rectangular open rims (e.g. base plate) | N/A (Seals full base rim) | Exact primitive boolean | `CylinderModel` / `BoxModel` union |
| **Method D: Smooth Linear Ruled Slicing** | Non-manifold, organic, or self-intersecting meshes where B-Rep fails | ⚠️ Approximates layer cuts | Watertight 1st-order loft | `CavityAlgorithm.LINEAR_SLICE` |
| **Method E: Staircase Step Extrusion** | Fast 0th-order preview or layered geometry | ⚠️ Stepped layers | Watertight micro-buffered steps | `CavityAlgorithm.STEP_SLICE` |
| **Method F: Declarative Composite Operators** | Multi-part assemblies, interactive property inspection, and plug extraction | ✅ Full parametric control | Native SDF engine | `UnionOp() + SolidifyOp()` / `UnionOp() + PlugOp()` |

---

### Method A: Analytical Manifold Decomposition with Auto-Cap
Use when your model is an open shell (e.g. a hollow figurine or housing) and all openings at `max_coord` or `min_coord` should be capped solid.

```python
from cad.scene import CadScene, FileModel, SDFGroup, SolidifyOp, Axis

class SolidifiedShellScene(CadScene):
    name = "Solidified Shell"

    def __init__(self):
        super().__init__()
        self.base = FileModel("hollow_shell.stl")
        # auto_cap=True automatically places bounding caps at boundary cutoffs
        self.model = SDFGroup(
            name="Solid_Model",
            objects=[self.base],
            op=SolidifyOp(
                axis=Axis.Z,
                max_z=50.0,
                min_volume=50.0,
                algorithm="manifold",
                auto_cap=True,
            ),
        )

    def construct_model(self):
        return self.model
```
**CLI Invocation**:
```bash
cad save -s shell.py -o solid.stl --solidify --cavity-algorithm manifold --auto-cap --cavity-max-z 50.0
```

---

### Method B: Targeted Custom Perimeter Patch & Negative Cutter Trimming (Socket Preservation)
Use when a hollow model has functional sockets/pockets (like feet mounting sockets) that **must remain open**, but small connection leak holes link the socket floor to the hollow internal body. Enabling `auto_cap` would close the sockets; disabling `auto_cap` without a patch causes the cavity algorithm to find zero enclosed voids because air leaks through the holes.

#### Complete 4-Step Engineering Workflow:
1. **Targeted Positive Seal Patch ($Z \le Z_{floor}$)**:
   - Identify the 2D footprint around the leak orifices (via viewer scratchpad annotations or slice contours).
   - Buffer polygon slightly ($\sim 0.5 - 2.0\text{ mm}$) to ensure full perimeter overlap.
   - **MANDATORY**: Enforce CCW winding with `shapely.geometry.polygon.orient(poly, sign=1.0)`.
   - Extrude a thin patch stopping flush at the socket floor (e.g. $Z = 16.0 \rightarrow 16.71\text{ mm}$, `height = 0.71 mm`).
2. **Cavity Solidification (`SolidifyOp` with `auto_cap=False`)**:
   - Wrap the base, bottom seal, and positive seal patch in `SDFGroup(..., op=SolidifyOp(auto_cap=False))`.
   - Because all leak orifices are sealed, the algorithm finds and fills the internal cavity 100% solid, while leaving sockets open to the ambient exterior.
3. **Negative Socket Cutter Trimming (`DifferenceOp`)**:
   - If patch extrusion extends slightly above the socket floor or creates internal steps, subtract a negative cutter extruded from the socket footprint.
   - Start the cutter strictly at or above the socket floor ($Z_{min} = Z_{floor} - \epsilon \approx 16.58\text{ mm}$) with a small wall clearance buffer ($\approx 0.35\text{ mm}$) subtracted via `DifferenceOp`.
   - This cleanly restores functional socket depth while preserving the seal below.
4. **Independent Slicing Audit**:
   - Audit layer cross-sections via `audit_printability.py --scan-z-min ... --scan-z-max ...`.
   - Verify that layers below the socket floor ($Z \in [1.0, 16.0]\text{ mm}$) contain zero interior voids (`interior_hole_loops == 0`), while layers above ($Z \ge 16.71\text{ mm}$) maintain open, unobstructed socket perimeter holes.

```python
from cad.scene import (
    CadScene, FileModel, CylinderModel, ExtrusionModel,
    CADPart, SDFGroup, SolidifyOp, DifferenceOp, Axis
)
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

def make_feet_seal_patch() -> CADPart:
    # 1. Footprint around socket floor holes (yellow annotated boundary)
    left_pts = [(348.0, 102.0), (354.0, 102.0), (354.0, 114.0), (348.0, 114.0)]
    right_pts = [(394.0, 104.0), (401.0, 104.0), (401.0, 116.0), (394.0, 116.0)]
    poly_left = Polygon(left_pts).buffer(0.5)
    poly_right = Polygon(right_pts).buffer(0.5)
    combined = orient(poly_left.union(poly_right), sign=1.0)

    # Flush positive seal: stops exactly at socket floor Z = 16.71 mm
    raw = ExtrusionModel(sketch=combined, height=0.71).translate(z=16.0)
    return CADPart(raw.vertices, raw.faces, name="Feet_Seal")

def make_feet_cutter() -> CADPart:
    # Negative cutter starting at socket floor Z = 16.58 mm with 0.35 mm wall buffer
    left_pts = [(348.0, 102.0), (354.0, 102.0), (354.0, 114.0), (348.0, 114.0)]
    right_pts = [(394.0, 104.0), (401.0, 104.0), (401.0, 116.0), (394.0, 116.0)]
    cutter_poly = orient(Polygon(left_pts).union(Polygon(right_pts)).buffer(0.35), sign=1.0)
    raw = ExtrusionModel(sketch=cutter_poly, height=5.0).translate(z=16.58)
    return CADPart(raw.vertices, raw.faces, name="Feet_Cutter")

class HornetBaseScene(CadScene):
    name = "Hornet Base Solidified"

    def __init__(self):
        super().__init__()
        self.base = FileModel("hornet_base.stl")
        self.bottom_seal = CylinderModel(radius=78.34, height=0.3).translate(374.0, 110.0, 0.0)
        self.feet_seal = make_feet_seal_patch()
        self.feet_cutter = make_feet_cutter()

        # Step 2: Solidify interior cavity (auto_cap=False preserves open sockets)
        self.solidified = SDFGroup(
            name="Solidified_Base",
            objects=[self.base, self.bottom_seal, self.feet_seal],
            op=SolidifyOp(axis=Axis.Z, min_volume=500.0, algorithm="manifold", auto_cap=False),
        )

        # Step 3: Trim socket floor with negative cutter DifferenceOp
        self.model = SDFGroup(
            name="Hornet_Base_Final",
            objects=[self.solidified, self.feet_cutter],
            op=DifferenceOp(),
        )

    def construct_model(self):
        return self.model
```

---

### Method C: Geometric Primitive Bottom/Top Seal
Use for simple planar openings, such as a hollow base sitting flush on the print bed ($Z = 0.0\text{ mm}$).

```python
# Create thin flush circular seal (e.g. 0.3 mm layer height)
bottom_seal = CylinderModel(radius=78.34, height=0.3).translate(374.0, 110.0, 0.0)

# Or thin rectangular plate for box openings
plate_seal = BoxModel(length=120.0, width=80.0, height=0.4).translate(0.0, 0.0, -0.4)
```

---

### Method D: Smooth Linear Ruled Slicing (`CavityAlgorithm.LINEAR_SLICE`)
Use when dealing with organic geometries, non-manifold meshes, or scanned STL files where `manifold3d` CSG operations report self-intersections or fail to extract negative shells.

- Slices the model into 2D polygon layers along an axis (e.g. every $0.4\text{ mm}$).
- Computes negative polygon differences layer by layer (`exterior_hull - layer_polygons`).
- Connects successive layer contours with 1st-order linear ruled loft interpolations.

```python
op = SolidifyOp(
    axis=Axis.Z,
    step=0.4,
    min_volume=50.0,
    algorithm="linear_slice",
)
```
**CLI Invocation**:
```bash
cad save -s organic.stl -o solid.stl --solidify --cavity-algorithm linear_slice --cavity-step 0.4
```

---

### Method E: Staircase Step Extrusion (`CavityAlgorithm.STEP_SLICE`)
Use for ultra-fast 0th-order previews or discrete layered CAD assemblies.
- Extrudes each layer polygon by `step` height.
- Adds micro-overlap buffers between steps to eliminate coplanar face seams.

```python
op = SolidifyOp(
    axis=Axis.Z,
    step=0.5,
    min_volume=50.0,
    algorithm="step_slice",
)
```

---

### Method F: Declarative Composite Operators (`UnionOp() + SolidifyOp()`, `UnionOp() + PlugOp()`)
Composite operators allow combining base meshes, seals, and plugs into multi-part assemblies with full parametric inspection in the Scene Inspector.

```python
from cad.scene import SDFGroup, UnionOp, SolidifyOp, PlugOp, CavitiesOp, Axis

# 1. Operator chaining with Python '+' operator
composite_solidify = UnionOp() + SolidifyOp(axis=Axis.Z, min_volume=500.0, auto_cap=False)
composite_plug = UnionOp() + PlugOp(axis=Axis.Z, min_volume=500.0, auto_cap=False)

# 2. Multi-Part Assembly: Base + Cavity Plug + Bottom Seal
# In the Scene Inspector, all objects and operator parameters are fully visible and editable:
solid_model = SDFGroup(
    name="Assembly_Solidified",
    objects=[base_mesh, bottom_seal, feet_seal],
    op=composite_solidify,
)

plug_model = SDFGroup(
    name="Assembly_Plug_Only",
    objects=[base_mesh, bottom_seal, feet_seal],
    op=composite_plug,
)
```

---

### Recipe 7: Diorama / Fractured Stone Base (Noise-Driven Terrain, Cleaved Rocks & Export Cleanup)
Build 3D-printable fractured stone stands, impact craters, and organic diorama bases cleanly by combining multi-frequency noise generators into `TerrainModel`:
```python
from cad.scene import (
    BaseScene,
    TerrainModel,
    RockModel,
    FBMNoise,
    PerlinNoise,
    VoronoiNoise,
    CompositeNoise,
    SDFGroup,
    UnionOp,
    CADExporter,
    radial_pattern,
)

class ImpactDioramaBaseScene(BaseScene):
    name = "Impact Diorama Base"

    def __init__(self):
        super().__init__()
        # Always cache initial build in __init__ to keep viewport at 60 FPS
        self.model = self.construct_model()

    def construct_model(self):
        # 1. Combine multi-frequency FBM terrain + Voronoi stone plate steps & cracks
        stone_noise = CompositeNoise(
            generators=[
                FBMNoise(PerlinNoise(seed=42), octaves=4, frequency=0.04, amplitude=1.6),
                VoronoiNoise(seed=7, frequency=0.055, mode="cell_id", amplitude=1.4, offset=-0.7),
                VoronoiNoise(seed=7, frequency=0.055, mode="crack", crack_width=0.08, amplitude=2.8),
            ],
            combiner=lambda relief, plate_step, crack: relief + plate_step - crack,
        )

        # 2. Watertight polar terrain deck with subtle impact crater & rim falloff
        deck = TerrainModel(
            noise=stone_noise,
            mode="polar",
            radius=65.0,
            height=14.0,
            crater_depth=3.0,
            crater_radius=26.0,
            edge_falloff=4.0,
            name="Cracked_Deck",
        )

        # 2. Faceted planar-cleavage rock shards (guaranteed convex & watertight)
        shards = [
            RockModel(
                size=(18.0 + (i % 3) * 4.0, 14.0, 22.0 + (i % 2) * 8.0),
                num_planes=16,
                angularity=0.65,
                flat_bottom=True,
                taper_top=0.35,
                seed=100 + i,
                name=f"Shard_{i}",
            )
            for i in range(8)
        ]

        # 3. Flare shards outward around the crater rim in local (radial, tangent, up) frames
        ring = radial_pattern(
            shards,
            radius=50.0,
            z=6.0,                 # Embed bottom cleanly into deck to avoid coplanar seams
            tilt_out_deg=28.0,     # Flare tops outward away from impact center
            roll_deg=[-8.0, 6.0],  # Alternate subtle sideways lean
            name="Impact_Ring",
        )

        # 4. Exact manifold boolean union + post-boolean cleanup
        fused = SDFGroup("Diorama_Raw", [deck, *ring.children], op=UnionOp())
        # Prune tiny disconnected boolean sliver shells (decompose() + min_volume)
        # and unpinch duplicate-coordinate vertices so binary STL stays 2-manifold in slicers
        return fused.cleanup_for_export(min_volume=2.0, unpinch_offset=2e-3)

# Or enable cleanup directly during export:
# CADExporter.export(scene.model, "diorama_base.stl", cleanup=True, min_volume=2.0)
```

**Noise Shaping & Masking with `CompositeNoise`**:
Besides blending multiple noises, `CompositeNoise`'s `combiner` function (or `noise.map(fn)`) can apply arbitrary mathematical effects or spatial/noise masks:
- **Sharpen peaks / valleys**: `CompositeNoise(fbm, lambda n: np.sign(n) * (np.abs(n) ** 2))` or `lambda n: np.maximum(0.0, n) ** 2` for crisp mountain peaks and ridges.
- **Terracing / stepped strata**: `CompositeNoise(fbm, lambda n: np.floor(n * 4.0) / 4.0)`.
- **Noise-driven masking** (one noise masks another): `CompositeNoise([detail, mask], lambda d, m: d * np.clip(m, 0.0, 1.0))` (e.g., apply fine roughness only outside cracks or on high ridges).
- **Spatial coordinate masks (`pass_coords=True`)**: `CompositeNoise([noise], lambda n, x, y: n * np.clip((np.hypot(x, y) - 18.0) / 8.0, 0.0, 1.0), pass_coords=True)` to flatten a center mounting pad or fade detail near edges.
- **Uniform physical-mm radial cracks**: prefer `RadialVoronoiNoise(max_radius=65.0, ring_spacing=15.0, mode="crack", crack_width=2.0, physical_units=True)` over polar-mapped `VoronoiNoise` so crack widths stay uniform in mm from `r = 0` to the outer rim with zero center pinching.
- **Natural Gaussian stone ridges & variation masking**: `VoronoiNoise(mode="gaussian", sharpness=120.0, mask=mask_noise, sharpness_mod=mod_noise, variation=0.85)` varies both ridge height (`mask`, tuned via `mask_offset`, `mask_scale`, `mask_power`) and ridge sharpness (`sharpness_mod`, tuned via `sharpness_range`, `sharpness_power`) per region.
- **Selective sharp-edge smoothing (`obj.smooth_edges`)**: softens harsh faceted/boolean creases without blurring flat faces: `obj.smooth_edges(passes=3, angle_deg=14.0, cos_ramp_width=0.15, band_rings=1, strength=0.45, ring_decay=0.75, keep_flat_bottom=True)` (`cos_ramp_width` controls the cosine transition ramp width around `angle_deg`; narrower values create a crisper threshold, wider values blend more gradually).
- **SDF-aware radial ring packing**: after `radial_pattern(...)`, call `relax_sdf_tangential(rocks, center=(0, 0, 0), target_overlap=-0.5)` to push apart overlapping siblings tangentially at constant radius, and `snuggle_radial_layer(inner_rocks, outer_rocks, min_radius=..., max_radius=..., min_overlap=0.3, max_overlap=1.1)` to slide an inner ring radially until it achieves controlled SDF contact with an outer ring (both accept lightweight `proxies` meshes for fast iteration).

**Fast Visual Iteration Loop**:
Instead of running `cad save -i preview.png` (which spawns a fresh Python process and rebuilds the scene from scratch every time), push code to the running viewer and grab an instant live framebuffer snapshot:
```bash
cat diorama_base.py | cad-bridge push-code - diorama_base
cad-bridge snapshot preview.png
```

### Recipe 8: Exact OpenCascade B-rep Modeling & STEP / IGES / BREP I/O
Requires the optional `cadquery-ocp` (`OCP`) dependency (`pip install "sanchousf-ai-toolkit-cad[brep]"`).
```python
from cad.scene import (
    BoxModel, CylinderModel, ObjectGroup, SDFGroup,
    DifferenceOp, EvaluationPath, OriginMode,
    CADExporter, CADLoader, FileModel,
)

# 1. Analytic primitives & modeling ops convert directly to exact BRepObject
body = BoxModel(40, 30, 15, origin_mode=OriginMode.GROUND, name="Body", color=(52, 101, 164, 255)).to_brep()
body = body.fillet(2.5)  # or body.chamfer(1.5, edges=body.edges()[:4])
bore = CylinderModel(radius=6.0, height=20.0, origin_mode=OriginMode.GROUND, name="Bore").to_brep()

# 2. Exact B-rep boolean via SDFGroup (auto-selects BREP path when inputs are BRepObjects)
part = SDFGroup("MachinedBlock", objects=[body, bore], op=DifferenceOp(), path=EvaluationPath.BREP)

# 3. Export / import exact CAD interchange formats (STEP preserves full assembly hierarchy, names & sRGB colors)
asm = ObjectGroup("DemoAssembly", objects=[part])
CADExporter.export(asm, "output/assembly.step")   # Full hierarchy + names + transforms + sRGB colors (XCAF)
CADExporter.export(asm, "output/assembly.iges")   # Flat assembly + part names + colors (IGES Type 186 MSBO)
CADExporter.export(asm, "output/assembly.brep")   # Raw OpenCascade topology (no names/colors in .brep spec)

loaded = CADLoader.load("output/assembly.step")   # Returns BRepObject or hierarchical ObjectGroup
```
- **Format fidelity**: Prefer **STEP (`.step`/`.stp`)** for assemblies (lossless hierarchy, names, rigid transforms, and sRGB colors); **IGES (`.iges`/`.igs`)** preserves flat part names and colors; native **BREP (`.brep`)** stores raw OpenCascade topology only.
- **Hybrid B-rep ↔ SDF**: Call `brep_obj.to_sdf(mode="approximate"|"precise")` to mix exact B-rep parts with smooth SDF blends/offsets, or `sdf_obj.to_brep()` to sew a meshed SDF back into B-rep for STEP export.

---

## ⬛ Blackbox Mode: Solidifying, Plugging, and Slicing without Source Code

When using the CAD tool as an external opaque binary or service without access to its internal Python implementation:

### 1. Headless Blackbox CLI Operations
Treat `cad save` and `cad check` as standalone command-line executables:
- **Solidifying Void Cavities**:
  ```bash
  # Exact manifold cavity filling
  cad save -s model.stl -o solid.stl --solidify --cavity-algorithm manifold --no-auto-cap

  # Organic / scanned models via linear ruled lofts
  cad save -s scan.stl -o solid.stl --solidify --cavity-algorithm linear_slice --cavity-step 0.4
  ```
- **Extracting Cavity Plugs Only**:
  ```bash
  # Extract isolated interior core/plug without fusing to exterior shell
  cad save -s model.stl -o plug.stl --solidify --plug-only --cavity-min-vol 50.0
  ```
- **Checking Cavities & Mesh Health**:
  ```bash
  cad check model.stl --json
  ```

### 2. Live IPC Bridge Daemon Operations
If a viewer or background bridge server is active (port 8765):
- **Drive Cross-Section Slicing Plane**:
  ```bash
  cad-bridge section Z 5.0          # Horizontal layer cut at Z = +5.0 mm
  cad-bridge section X 0.0 --flip   # Sagittal cut at X = 0.0 mm with flipped normal
  cad-bridge section clear          # Disable clipping plane
  ```
- **Trigger Remote Solidification or Plug Extraction**:
  ```bash
  cad-bridge solidify                                             # Solidify active model
  cad-bridge plug "Housing" --plug-only                           # Extract isolated plug
  cad-bridge plug "Base" --plug-only --no-auto-cap --max-z 16.8   # Custom cutoff boundaries
  ```

### 3. Independent Blackbox Slicing & Verification (`audit_printability.py`)
Never trust that a model is solid based solely on metadata. Verify layer cross-sections independently using the standalone slicing auditor:
- **Scan Layer Range Across Void Height**:
  ```bash
  python path/to/audit_printability.py solid.stl --scan-z-min 1.0 --scan-z-max 16.0 --scan-step 1.0
  ```
  * Verification Criterion: Every layer within the sealed cavity must have `interior_hole_loops == 0`.
- **Inspect Specific Layer Cross-Section**:
  ```bash
  python path/to/audit_printability.py solid.stl --slice-z 5.0 --export-svg layer_5.svg
  ```
- **Verify Socket Clearance Above Socket Floor**:
  ```bash
  python path/to/audit_printability.py solid.stl --slice-z 17.0
  ```
  * Verification Criterion: Mounting socket holes must remain open and unobstructed (`interior_hole_loops >= 2`).

---

## 📚 Detailed References

Read the corresponding reference files for exhaustive documentation:
- [API Reference](./references/api_reference.md) — Comprehensive signatures, arguments, and return types for modeling primitives, operations, booleans, modifiers, constraints, and exporters.
- [CLI Reference](./references/cli_reference.md) — Complete manual for `cad`, `cad-view`, `cad-save`, `cad-check`, and `cad-bridge`.
- [Scene Authoring Guide](./references/scene_authoring_guide.md) — Standard protocols, Dear PyGui UI architecture, and dynamic rebuild triggers.

