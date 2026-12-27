<!-- mcp-name: io.github.sanchousf/ai-toolkit-cad -->

# 3D CAD Toolkit

[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://sanchousf.github.io/ai-toolkit/cad/overview/)

A high-performance, modular 3D Computer-Aided Design (CAD), procedural modeling, skeletal rigging, and visualization engine built for **human–AI collaborative 3D design** — featuring a live **3D Scratchpad** so you can draw directly on models instead of describing geometry in chat.

> **Full Documentation & Guides:** [3D CAD Docs](https://sanchousf.github.io/ai-toolkit/cad/overview/) • [Viewer & Properties Panel](https://sanchousf.github.io/ai-toolkit/cad/viewer/) • [3D Scratchpad](https://sanchousf.github.io/ai-toolkit/cad/viewer/scratchpad/) • [SDF & Function Objects](https://sanchousf.github.io/ai-toolkit/cad/sdf/) • [API Reference](https://sanchousf.github.io/ai-toolkit/reference/cad/)

---

## Collaborative Philosophy

This toolkit is designed around a simple premise: **humans and AI agents build better 3D work together than either does alone.** While full end-to-end automation is always a welcome outcome, complex modeling and rigging inevitably benefit from visual judgment, quick manual corrections, and rapid iteration.

Every subsystem in `cad/` is therefore built as a **shared human + agent surface**:

- **3D Scratchpad — Draw on the Model, Not in Chat**: Describing 3D edits in plain text is slow and ambiguous. With the **3D Scratchpad** (`Ctrl+Left Drag`), you draw freehand 3D polylines directly onto model surfaces or cross-section caps using an 8-color semantic palette (e.g., red for cuts, green for additions, cyan for chamfers). The AI agent reads exact 3D millimeter coordinates, centroids, bounds, closed loops, and colors via `cad-bridge drawings --json` (`cad_bridge_drawings`), or sweeps strokes directly into solid CAD geometry (`cad-bridge sweep` / `polyline`).
- **Interactive Viewer + Live Bridge (`cad` ↔ `cad-bridge`)**: Orbit, slice, measure, annotate with the **3D Scratchpad**, tweak **custom per-scene UI elements**, drag **Auto-Rig Guide Pins** (`W` gizmo or `Shift+Click` surface-midpoint placement), or pose bones in **Rig Edit Mode** — while an AI agent inspects your exact viewport, strokes, hierarchy, and pins over the HTTP/CLI/MCP bridge and applies programmatic updates live.
- **Same Pipeline, Two Drivers**: Features like the **Guide-Pin Auto-Rigger**, **Cavity Solidifier**, and **Cross-Section Slicer** expose the exact same editable controls to both manual GUI editing and headless/bridge automation. Start automatically, refine by hand, or have the agent finish the tedious steps (mirroring, hinge alignment, skinning, verification).
- **Safe In-Memory Iteration**: Changes can be pushed, previewed, and verified in memory (`--code`, `cad-bridge push-code`) with zero disk footprint until you decide to save.

---

## Viewer Showcase

| Exploded Multi-Part Assembly & 3D Gizmos | Skeletal Rigging, Bone Gizmos & Weight Heatmap |
| :---: | :---: |
| ![Exploded Electronics Enclosure Assembly](../docs/images/cad_viewer_assembly.png) | ![Skeletal Rigging & Skinning](../docs/images/cad_viewer_rigging.png) |

| Live Cross-Section Slicing & Hollow Cavity Caps | Live Slider-Driven Parametric CAD |
| :---: | :---: |
| ![Live Cross-Section Slicing](../docs/images/cad_viewer_slicing.png) | ![Parametric CAD Feature Explorer](../docs/images/cad_viewer_parametric.png) |

---

## 3D Scratchpad: Draw Directly on Models Instead of Chat

![3D Scratchpad — Draw directly on a 3D model and let AI reshape it live](../docs/images/scratchpad_demo.webp)

![3D Scratchpad annotations drawn on an electronics enclosure](../docs/images/viewer/scratchpad_annotations.png)

Instead of trying to explain *"cut a pocket slightly left of the top corner and route a handle on the right"* in text:
1. **Draw in 3D (`Ctrl + Left Drag`)** directly onto any mesh surface or cross-section cap, using semantic colors (`1`–`8` / `C`: e.g., **Red** for cuts, **Green** for additions, **Cyan** for edge chamfers, **Orange** for clearances). Erase any individual stroke with `Ctrl + Right Drag`.
2. **Tell your AI agent** to inspect your drawings (`cad_bridge_drawings` / `cad-bridge drawings --json` + `screenshot`).
3. **Exact 3D execution:** The agent receives true 3D millimeter coordinates, centroids, bounding boxes, arc lengths, closed-loop flags, and color names—and can either generate exact parametric CAD code at those coordinates or convert strokes directly into geometry (`cad_bridge_sweep` / `cad_bridge_polyline`).

See the full **[3D Scratchpad Guide](https://sanchousf.github.io/ai-toolkit/cad/viewer/scratchpad/)** for controls, semantic palette conventions, and examples.

---

## Key Features

- **Interactive 3D Viewport (`cad` / `cad-view`)**:
  - Built with [Dear PyGui](https://github.com/hoffstadt/DearPyGui) for a responsive, lightweight cross-platform GUI.
  - Hardware-accelerated OpenGL offscreen rendering with per-pixel depth buffering (Z-buffer), polygon-offset shaded-wireframe overlays, and automatic CPU rasterizer fallback.
  - Adaptive camera speed, pickable 3D orbit/zoom pivot (`P` / `Alt+Click` / Middle-Click) or selected-object pivot, first-person fly mode (WASD + Q/E), 3D translate/rotate/scale manipulator gizmos (including center origin handles for parallel camera-plane movement in Translate mode and free screen-relative trackball rotation in Rotate mode) for meshes, skeleton bones, and auto-rig Guide Pins, configurable selection highlight styles (`AABB Box`, `Silhouette`, `Corner Brackets`, `Origin Halo`, `None`), layered **Workspace + Global Editor Settings** persistence (`cad config set/get/reset`), global **Undo/Redo** (`Ctrl+Z` / `Ctrl+Y`), RGB coordinate axes, and build-plate grid.
  - **Live Cross-Section Slicing**: Interactive Z/X/Y clipping planes with hollow-aware capped cuts, relative bounding-box centering, and `--slice` startup support.
  - **3D Scratchpad & Measurements**: Freehand 3D surface polyline annotations (`Ctrl+Left Drag`) with an 8-color palette, individual stroke **Eraser** (`Ctrl+Right Drag` or Eraser Mode toggle with adjustable brush radius), sweep-to-solid / stroke-to-polyline conversion, and interactive point-to-point distance, angle, and surface area calipers.
  - **In-Memory Multi-Scene Workspace & Responsive UI**: Edit and preview scenes with zero disk footprint (`--code`), switch seamlessly between on-disk and `[Memory]` tabs, resize the left properties panel via a draggable splitter with horizontal scrolling, track long scene builds & bridge updates with non-blocking progress bars (`BaseScene.report_progress()`), run non-blocking Print Checks with live elapsed time, and load/export all supported CAD formats from the sidebar.

- **OS-Sandboxed Scene Isolation, `.cadpkg` Packaging & Declarative `SceneUI`**:
  - Every scene (`cad`, `cad save`, `cad check`, `cad-bridge push-code`) and static 3D import (`.fbx`, `.stl`, `.glb`, `.step`, …) runs in an isolated out-of-process worker (`1 scene = 1 container`, pickle-free IPC, OS-enforced kernel isolation via Windows AppContainer + Hidden Desktop + Job Object / Linux `bwrap` / macOS Seatbelt — blocking network, child processes, unauthorized files, and GUI access even from native DLLs — plus RAM/CPU/timeout caps).
  - **4-tier trust & packaging model**: zero-FS sandbox for standalone `.py` files, single-file RO sandbox for static 3D assets, shareable `.cadpkg` bundles (`cad project pack <dir> [-o out.cadpkg] [--include-cache] [--entry rel.py] [--name title] [--exclude glob]... [--sign [key]]`, `cad project init-ignore [dir]` for `.cadignore`, `cad project inspect <pkg> [--json]` for zero-execution pre-flight file/size/SHA-256/Ed25519/AST security scanning, `cad project unpack <pkg> <dir> [--trust]`), and scoped Trusted Project Folders + Ed25519 signing keyring (`cad project init <dir> [--name title] [--no-trust]`, `cad trust list|add <dir> [--yes]|remove <dir>`, `cad trust new-signature [--name AUTHOR] [--file PATH]` storing default keys in `~/.cad/` and auto-trusting, `cad trust keygen|key-add|key-list|key-remove`, `--sandbox-require-signed`, foldable Viewer `Security & Signature` badge card, and Windows Mark-of-the-Web auto-downgrade). Omitting `--name`, `-o`, or `--entry` defaults to the folder name, `<parent>/<folder>.cadpkg`, and the first `.py` scene alphabetically.
  - **Declarative & Code-Driven `SceneUI` + Custom Viewport HUDs**: Pure-Python JSON-serializable sidebar widgets (`ui.section`, `ui.group`, `ui.tree_node`, `ui.tabs`/`ui.tab`, `ui.slider_*`, `ui.drag_*`, `ui.vec2`/`ui.vec3`, `ui.input_*`, `ui.checkbox`, `ui.combo`, `ui.radio_buttons`, `ui.listbox`, `ui.selectable`, `ui.color_edit`, host-staged `ui.file_picker`, `ui.button`, `ui.async_button`, `ui.progress_bar`, `ui.callout`) plus foldable screen-space & 3D world-space HUDs (`ui.hud_panel`, `ui.world_hud`, `ui.hud_badge`, `ui.hud_line`, `ui.hud_marker`, and directly draggable 3D `ui.hud_handle` manipulators) with automatic same-key sidebar ↔ HUD synchronization, `on_param_change()`, and live `set_ui_*()` / `set_hud_position()` / `request_ui_rebuild()` updates over sandbox IPC.
  - **Host-Owned Sandbox Config**: Global app-data `sandbox.json` with per-profile defaults (`trusted`: 100% RAM/CPU & unlimited timeout; `untrusted`: 25% RAM, 50% CPU, 30 min; `strict`: 12.5% RAM, 25% CPU, 5 min) + CLI overrides (`--sandbox-config`, `--sandbox-strict`, `--sandbox-timeout`, `--sandbox-max-memory`, `--sandbox-max-cpu-percent`, `--sandbox-max-cpu-count`, `--sandbox-max-cpu-time`, `--sandbox-max-package-size`, `--unsafe-no-sandbox`), with all internal CAD storage kept under `.cad/` (`CADPaths`).

- **AI Agent CollabBridge (HTTP API, Headless Workbench & Modular `cad-bridge` CLI)**:
  - Built-in HTTP JSON API (default `port 8765` with automatic free-port fallback for multiple GUI viewers, plus `cad --headless` windowless sessions on auto-picked ports with `cad-bridge instances` discovery and `cad-bridge shutdown`).
  - Lets AI agents inspect `.fbx`/`.stl`/`.glb`/`.step`/`.py` files via screenshots, slicing, and measurements — or iteratively construct, visually verify, and export 3D meshes using high-level CAD operations without touching raw triangles.
  - Supports `--then` command chaining, live in-memory scene injection (`push-code`, `new-scene`, `push-project`), scene/tree/schema inspection, object transforms, camera control, cross-section slicing, cavity solidification (`solidify`, `plug`), `slice-center`, `scan-sections`, `rig-guides`, `auto-rig`, `rig-check`, instant live-framebuffer `snapshot`, X-ray `screenshot`, `drawings --json` (full polyline vertices + endpoints), topology diagnostics, and file/in-memory export.

- **Procedural & Parametric Modeling**:
  - **Primitives & Presets**: `BoxModel`, `RoundedBoxModel`, `SphereModel`, `CylinderModel`, `ConeModel`, `TorusModel`, `WedgeModel`, `RegularPrismModel`, `HeightfieldModel`, `TextModel`, `PolylineModel`, plus procedural presets (`TerrainModel`, `RockModel`).
  - **2D Sketches & 3D Operations**: `Sketch2D` (rectangles, circles, polygons, fillets, chamfers, offsets, 2D booleans) with `ExtrusionModel`, `RevolveModel`, `SweepModel`, `LoftModel`, linear/circular/radial patterns (`radial_frame_matrix`, `radial_tilt`, `radial_pattern`, `relax_sdf_tangential`, `snuggle_radial_layer`), and mirroring.
  - **Procedural Displacement & Edge Smoothing**: `tessellate()` / `subdivide_mesh()`, `displace()` / `displace_mesh()` (2D UV/XY or 3D local space) with modular `cad.core.noise_generator` (`PerlinNoise`, `SimplexNoise`, `ValueNoise`, `WhiteNoise`, `FBMNoise`, `VoronoiNoise` with `physical_units`/`gaussian`/`crack` modes, `RadialVoronoiNoise`, `CompositeNoise`), and selective `smooth_edges()` (`angle_deg`, `cos_ramp_width`, `keep_flat_bottom`).
  - **Exact & Fuzzy CSG Booleans + STL Cleanup**: Exact 2-manifold Boolean Union, Difference, and Intersection via [Manifold3D](https://github.com/elalish/manifold), penetrating `fuse()` / `fuzzy_union()`, and built-in post-boolean cleanup (`unpinch_vertices()`, `cleanup_for_export()`, `cad save --cleanup --min-volume`).
  - **Exact OpenCascade B-rep Kernel (Optional `[brep]` / `cadquery-ocp`)**: `BRepObject`, `BRepPoint`, `BRepEdge`, `BRepPlane`, analytic `.to_brep()` on all primitives & 2D-to-3D operations, curvature-adaptive `.triangulate()`, exact edge `.fillet()` / `.chamfer()`, `EvaluationPath.BREP` booleans, dual approximate/precise `.to_sdf()`, and **STEP / IGES / BREP** export & import (XCAF assembly hierarchy, part names, rigid transforms, and exact sRGB colors).
  - **Universal File Asset Loading (`FileModel`)**: Polymorphic importing (`MeshFileModel`, `FileGroupModel`, `SceneFileModel`) supporting **STEP, IGES, BREP, 3MF, FBX, STL, OBJ, PLY, GLB, GLTF, BLEND**, and external Python scene scripts (`.py`) with multi-part hierarchy preservation, FBX per-material face groups (`material_groups`, `get_material_vertex_mask()`, `split_by_material=True`), disconnected island decomposition (`split_islands()`, `get_islands_info()`), and exact triangle mesh SDF evaluation.
  - **Assemblies & Geometry Caching**: Hierarchical `ObjectGroup` / `CADAssembly` with mate constraints, interactive exploded views, and `@memoize_geometry()` caching.

- **Collaborative Auto-Rigging, Skeletal Skinning & IK**:
  - **Guide-Pin Auto-Rig Pipeline (`cad.core.rigging`)**: 100% cross-platform pure `numpy`/`scipy`/`trimesh` auto-rigger (`auto_detect_humanoid_guides`, `build_rig_from_guides`, `auto_rig_humanoid`) shared between artists in the 3D viewer and AI agents via `cad-bridge rig-guides` / `auto-rig`. Places 28 body/face pins (`pelvis`, `spine`, `chest`, `neck`, `chin`, `head_top`, `jaw`, `jaw_tip`, `mouth_l/r`, limbs, eyes) + 40 editable 5-finger joint pins, seeds directly from existing skeletons when present, supports **Entry/Exit Surface Volume Midpoint** pin placement (`Shift+Click` / `Aim Pin`), and mirrors single pins or entire limb+finger branches (`L ↔ R`).
  - **Advanced Skinning Solvers & IK**: **Dual Quaternion Skinning (DQS)** (default, volume-preserving) and **Linear Blend Skinning (LBS)** with vectorized **Geodesic Voxel Binding** (`method="voxel"`, robust on non-manifold/multi-island/layered clothing meshes), **Bone Heat Diffusion PDE** (`method="heat"`), mesh-surface **geodesic**, and **distance** `compute_bone_weights`, plus closed-form 2-bone analytical IK (`solve_two_bone_ik`) and multi-bone FABRIK IK (`solve_fabrik_ik`).
  - **Interactive Rigging & Hinge Alignment**: Dedicated **🦴 Rigging & Skeleton** panel with **Rig Edit Mode (Freeze Mesh)** (rebinds edited bones to the current mesh shape without snap-back), **Live Mirror L<>R**, one-click **Mirror Bone / Branch L<>R**, **Show Bone Axes (RGB)**, **Nearby Bones** distance culling, and programmatic/UI hinge orientation (`bend_axis`, `bend_direction`, `Bone.align_roll_to_axis`, `Bone.orient_chain_hinges`, `Bone.orient_hand_digits`) to prevent diagonal finger or limb hinges.
  - Built-in geometry & rig diagnostics: `extract_skeleton_graph`, `slice_center`, `scan_sections`, `verify_rig` (SDF interior containment, L/R mirror symmetry, digit/chain hinge twist validation, and weight leak checks), plus pure-Python Binary (7.1–7.7) and ASCII **FBX** skeletal import/export.

- **Signed Distance Fields (SDF), Cavity Detection & Solidification**:
  - Mathematical SDF representation with smooth polynomial CSG blending (`smooth_union`, `smooth_difference`, `smooth_intersection`) and exact Euclidean triangle mesh SDF (`TriangleMeshSDF`).
  - High-resolution Marching Cubes and Dual Contouring meshing with optional quadric mesh decimation (`pyvista` / custom fallback).
  - Enclosed hollow cavity detection (`detect_hollow_spaces()`) with `manifold` (exact B-Rep), `linear_slice` (ruled loft), and `step_slice` algorithms, plus declarative `SolidifyOp`, `CavitiesOp`, `PlugOp`, and composite operators (`UnionOp() + SolidifyOp()`).

- **3D Printability Analysis**:
  - Watertight, manifold, Euler/genus topology diagnostics, critical overhang detection, thin-wall estimation, and support volume calculation.
  - **30+ Printer Build-Volume Presets**: Creality (K1/K1C/K1 SE/K1 Max, K2/K2 Pro/K2 Plus, K3, Hi, SparkX i7, Ender-3/5 series, CR-10/CR-M4), Bambu Lab (X1/P1/A1, A1 Mini, H2D), Prusa (MK3/MK4, CORE One, Mini, XL), Voron (0.2, 2.4/Trident 250/300/350), Elegoo (Centauri Carbon, Neptune 4 series), Anycubic Kobra 3/Max, Qidi Plus 4, Sovol SV08, Flashforge AD5M, and RatRig V-Core 400 (plus custom `WxDxH` dimensions).
  - Automatic print orientation optimization (`--auto-orient`) to reduce support volume and improve build-plate contact.

- **Multi-Format Export & Headless Rendering (`cad-save`)**:
  - **3D Mesh & B-rep Formats**: STEP, IGES, BREP (with optional `cadquery-ocp`), 3MF, Binary/ASCII FBX, Binary/ASCII STL, OBJ, PLY, GLB, GLTF, and BLEND (with optional `bpy`).
  - **2D Formats**: DXF and SVG.
  - **In-Memory & Stdout Streaming**: `--memory` (raw bytes / base64 JSON) and `-o -` (`--stdout`) with zero disk writes.
  - **High-Resolution Snapshots, Millimeter Rulers & X-Ray Contact Sheets**: Anti-aliased (SSAA 1x/2x/4x) headless PNG/JPEG/WebP/TIFF/BMP renders with `--show-bones`, `--xray-bones`, `--bone-labels`, `--bone-axes`, `--rulers` / `--grid-overlay` (world-space mm grid + labeled edge rulers), `--views front,side,iso`, `--focus <name>`, and `--param key=val` pose overrides.

- **Bundled AI Agent Skills & Type Stubs**:
  - Ships 6 installable agent skills (`cad-tool`, `cad-rigging`, `cad-macro-automator`, `cad-mesh-surgery`, `cad-slicer-sandbox`, `cad-visual-inspector`) via `cad --install-skill`.
  - PEP 561 typed (`py.typed` + `.pyi` stubs across all modules).

- **Cross-Platform & Headless Compatibility**:
  - Tested on Linux (including headless Xvfb and Android Termux/PRoot), Windows, and macOS, with an automated OpenGL driver probe and cache.

---

## Directory Structure

```text
cad/
├── pyproject.toml           # `sanchousf-ai-toolkit-cad` package metadata & console scripts
├── view.py                  # High-level viewer & unified CLI entrypoint (`cad`, `cad-view`)
├── viewer/                  # Modular interactive 3D CAD viewer package
│   ├── app.py               # `SceneViewerApp` composition & main frame loop
│   ├── cli.py               # Viewer CLI parser, subcommand dispatcher & launch resolution
│   ├── icons.py             # Scene Explorer object icons
│   ├── window/              # Main window layout, viewport, fonts, splitter, bridge popup, input & Win32 helpers
│   ├── panels/              # Left properties panel (one module per section: file manager, tree, inspector, rigging, slicing, etc.)
│   └── scene/               # Scene loading, async progress, hot-reload watcher & parameter tweaks
├── save/                    # Modular headless exporter & snapshot package (`cad-save`, `commands/`)
├── check/                   # Modular headless scene validator & printability package (`cad-check`, `commands/`)
├── mcp_server/              # Zero-dependency stdio MCP server (`cad-mcp`, `sanchousf-ai-toolkit-cad`)
├── server.json              # Official MCP Registry manifest (`io.github.sanchousf/ai-toolkit-cad`)
├── remesh.py                # Standalone mesh decimation & remeshing tool
├── view.sh / view.bat       # Repo-local launchers for the interactive viewer
├── run.sh / run.bat         # Repo-local launchers for bundled example scenes
├── save.sh / save.bat       # Repo-local launchers for headless export
├── check.sh / check.bat     # Repo-local launchers for headless validation
├── bridge.sh / bridge.bat   # Repo-local launchers for CollabBridge CLI
├── requirements.txt         # Core runtime dependencies
├── requirements-dev.txt     # Development and testing dependencies
├── pytest.ini               # Pytest configuration (90% coverage enforcement on `core/`)
│
├── core/                    # Core engine implementation
│   ├── analysis/            # Printability, printer presets, cavity topology, slice_center, scan_sections & verify_rig
│   ├── brep/                # Optional OpenCascade B-rep (BRepObject, entities, analytic converters)
│   ├── bridge/              # Modular CollabBridge server, CLI parser, actions, commands & requests
│   ├── common/              # Global constants, color normalization, capabilities & progress reporting
│   ├── config.py            # Workspace configuration loader & schema (`.cadrc`, `cad.config.json`)
│   ├── init.py              # Project scaffolder (`cad init` / `cad config`)
│   ├── introspection.py     # Schema introspection & scene template generator (`cad info` / `cad schema`)
│   ├── geometry/            # MeshObject, ObjectGroup, CADPart, FileModel, Bone, Skinning, transforms & vectors
│   ├── io/                  # Exporters & loaders (3MF, FBX, BLEND, STL, OBJ, PLY, GLB, DXF, SVG)
│   ├── modeling/            # CSG booleans, sketches, extrude/revolve/sweep/loft, subdivide/displace, assemblies & remesh
│   ├── noise_generator/     # Modular 2D/3D procedural noise generators (Perlin, Simplex, Value, Voronoi, RadialVoronoi, FBM, Composite)
│   ├── presets/             # High-level procedural presets (`TerrainModel`, `RockModel`)
│   ├── primitives/          # Parametric shapes, `HeightfieldModel`, extruded text & 3D polyline sweeps
│   ├── rendering/           # OpenGL FBO renderer, DPG viewport, camera, gizmo, grid, measure & snapshots
│   ├── rigging/             # Collaborative Guide-Pin auto-rigger, 5-finger/jaw/mouth detection & 2-bone/FABRIK IK
│   ├── scratchpad/          # Interactive 3D polyline annotation canvas
│   ├── sdf/                 # Analytical & triangle mesh SDF models, solidify ops & Marching Cubes mesher
│   └── spatial/             # Raycasting, BVH and screen-space object picking
│
├── scene/                   # Scene authoring, sandbox & packaging framework
│   ├── base.py              # `BaseScene` / `CadScene` lifecycle, live UI updates & hooks
│   ├── ui.py                # Declarative sandbox-safe `SceneUI`, `file_picker` & viewport HUDs
│   ├── sandbox/             # Out-of-process OS sandbox backends, binary IPC & proxy
│   ├── package.py           # `.cadpkg` packing/unpacking, `.cadignore` & SHA-256 integrity
│   ├── signing.py           # Zero-dependency RFC 8032 Ed25519 signing & verification
│   ├── inspect.py           # Zero-execution pre-flight AST & archive security scanner
│   ├── trust.py             # Host-owned Trusted Project Folders & signing keyring
│   ├── cache.py             # Geometry memoization cache (`@memoize_geometry`)
│   ├── loader.py            # Disk & in-memory (`load_scene_from_code`) scene loader
│   └── mock_ui.py           # Headless Dear PyGui mock context for `cad check`
│
├── scenes/                  # Ready-to-run demo scene definitions
│   ├── assembly_demo.py     # Multi-part mechanical assembly with exploded view
│   ├── hud_interactive_demo.py # Foldable screen/3D HUDs, same-key sync & draggable 3D handles
│   ├── parametric_demo.py   # Live slider-driven parametric model
│   ├── polyline.py          # Complex 3D swept path demonstrations
│   ├── skinning_demo.py     # Articulated skeletal rigging & DQS/LBS skinning demo
│   ├── terrain_diorama_demo.py # Procedural noise-driven terrain & faceted rocks diorama demo
│   ├── ui_showcase_demo.py  # Dynamic SceneUI v2 widgets, tabs, tree nodes & code-driven UI
│   └── test.py              # 3D primitives, text, and SDF CSG / Gyroid models
│
├── skills/                  # Bundled AI agent skills & installer (`cad --install-skill`)
│   ├── cad-tool/            # Core modeling, scene authoring & CLI skill
│   ├── cad-rigging/         # Skeletal rigging, DQS/LBS skinning & FBX skill
│   ├── cad-macro-automator/ # Headless macro & bridge automation skill
│   ├── cad-mesh-surgery/    # External mesh repair & healing sidecar skill
│   ├── cad-slicer-sandbox/  # Layer cross-section & printability audit skill
│   └── cad-visual-inspector/# Multi-view visual QA & clipping inspection skill
│
├── scripts/                 # Modular helper scripts
│   ├── env.sh / env.bat     # Dynamic virtual environment and path discovery
│   ├── setup_base.sh/.bat   # Unified installer backend
│   ├── check_gl.sh          # Self-testing OpenGL compatibility probe & cache
│   └── probe_gl.py          # Micro-probe for OpenGL rasterization validation
│
├── ci/                      # Continuous Integration
│   └── action.yml           # GitHub Actions composite action for CAD
│
└── tests/                   # Comprehensive unit & integration test suite (>=90% coverage)
```

---

## Installation & Setup

### Install via PyPI or `ai-toolkit` (Recommended for Users)

```bash
# Install directly from PyPI
pip install sanchousf-ai-toolkit-cad

# Optional extras:
pip install "sanchousf-ai-toolkit-cad[remesh]"   # PyVista / VTK mesh simplification
pip install "sanchousf-ai-toolkit-cad[blender]"  # Blender (.blend) support via bpy
pip install "sanchousf-ai-toolkit-cad[all]"      # All optional features

# Or via the AI-Toolkit manager CLI:
ai-toolkit install cad
ai-toolkit install "cad[all]"
```

This installs the console scripts `cad`, `cad-view`, `cad-save`, `cad-bridge`, `cad-check`, `cad-mcp`, and `sanchousf-ai-toolkit-cad` onto your `PATH`.

### Model Context Protocol (MCP) Server (`cad-mcp` / `uvx`)

Run the zero-dependency stdio MCP server (`io.github.sanchousf/ai-toolkit-cad`) in any MCP client via [`uvx`](https://docs.astral.sh/uv/getting-started/installation/) (requires `uv` installed):

```json
{
  "mcpServers": {
    "ai-toolkit-cad": {
      "command": "uvx",
      "args": ["sanchousf-ai-toolkit-cad"]
    }
  }
}
```

This exposes `cad_open_viewer` (launches the interactive viewer for human-AI collaboration), all CollabBridge commands (`cad_bridge_*`, `cad_bridge_cli`), headless export & preview rendering (`cad_save_*`), headless scene validation (`cad_check_*`), and all bundled `cad/skills/*/SKILL.md` guides as `skill://` MCP resources.

### Local Source Setup (Repository Checkout / Contributors)

Automated setup scripts create an isolated `.venv`, upgrade `pip`, install requirements, and verify core imports:

- **Runtime Setup**:
  - Linux / macOS / Termux: `./setup.sh`
  - Windows: `setup.bat`
- **Developer Setup (includes `pytest`, `pytest-cov`, and `pyvista`)**:
  - Linux / macOS / Termux: `./setup_dev.sh`
  - Windows: `setup_dev.bat`

> When working directly from a repository checkout without activating `.venv`, you can also use the wrapper scripts (`./view.sh`, `./run.sh`, `./save.sh`, `./bridge.sh`, `./check.sh` on Linux/macOS, or `.bat` equivalents on Windows).

---

## Quick Start

### 1. Project Initialization & Scaffolding (`cad init`)

Initialize a new CAD modeling workspace with auto-detected directories, configuration, starter scene, and convenience launchers:

```bash
# Initialize current directory with auto-detected scenes/ and output/
cad init

# Initialize a custom directory with a 300x300x400 mm bed and pre-installed agent skill
cad init path/to/project --bed 300x300x400 --install-skill

# Machine-readable JSON output for automated AI agent scaffolding
cad init path/to/project --bed voron350 --json
```

**Generated Project Artifacts:**
- `cad.config.json` & `.cadrc`: Workspace configuration defining `scenes_dir` (single path or list of paths, or plural `scenes_dirs`), `export_dir`, `default_scene`, and `printer_bed` (also supports `[tool.cad]` in `pyproject.toml`).
- `scenes/`: Dedicated scene folder with an auto-generated starter template (if empty).
- `output/`: Default target for headless exports.
- Convenience Launchers: `view`, `check`, `export`, `new_scene`, and `bridge` wrapper scripts.

---

### 2. Workspace Configuration, Introspection & Templates (`cad config`, `cad info`, `cad schema`, `cad new-scene`)

Inspect workspace settings, discover primitive/operation APIs, inspect external 3D meshes, or scaffold new scenes:

```bash
# Inspect and validate active workspace configuration
cad config show --json
cad config validate
cad schema config --json

# Introspect primitives, modeling operations, and class schemas
cad info --primitives
cad info --operations
cad info --mesh model.3mf --json
cad schema BoxModel

# Generate a ready-to-run scene template (parametric, basic, assembly, sdf, sketch)
cad new-scene --type parametric --output scenes/my_param_scene.py
```

---

### 3. Launching the Interactive 3D Viewer

```bash
# Launch viewer discovering scenes in the current workspace
cad
# (or repo-local wrappers: ./view.sh / view.bat, or ./run.sh / run.bat for bundled demos)

# Open a specific Python scene or 3D file directly (.3mf, .fbx, .stl, .obj, .ply, .glb, .blend)
cad scenes/assembly_demo.py
cad scenes/skinning_demo.py
cad assets/part.3mf

# Launch an in-memory scene with zero files written to disk (or pipe via stdin)
cad --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)"
cat my_scene.py | cad --code -

# Start with a live cross-section clipping plane or cavity solidification enabled
cad -s assembly_demo --slice --slice-axis X --slice-offset 0.0
cad -s housing --solidify

# Force hardware OpenGL or CPU software rendering
cad --opengl
cad --cpu
```

#### Viewport Navigation & Controls
- **Left Mouse Drag**: Orbit camera around active 3D pivot (or selected object's center); click to select meshes or **skeleton bones** (repeat-click cycles through overlapping bones and meshes).
- **Right Mouse Drag**: First-person look / pan-tilt in place (**WASD + Q/E** to fly with adaptive camera speed).
- **Middle Mouse Drag**: Pan camera laterally in the view plane.
- **Middle Click / Alt + Left Click / `P`**: Point at any 3D surface or bone joint to set it as the camera's **3D orbit & zoom pivot** (displayed with a crosshair reticle; press `Esc` or click **Reset Pivot** / **Reset Camera** to clear).
- **Mouse Wheel**: Zoom smoothly toward/away from the active orbit pivot.
- **`Q` / `W` / `E` / `R` / `M` / `P`**: Switch between Select, Move (Translate), Rotate, Scale, Caliper Measure, and Pick Orbit Pivot tools. Both `WORLD` and `LOCAL` gizmo spaces work directly on selected `Bone`s with live skinning deformation.
- **Nearby Bones Slider** (Display Settings): Hide skeleton bones farther than a chosen camera distance (`0 = All`) so distant bones never overlap nearby joints when zoomed in.
- **Ctrl + Left Mouse Drag**: Draw 3D polyline annotations onto surfaces or in 3D space (`C` cycles color, `1`–`8` quick-selects palette colors).
- **Ctrl + Right Mouse Click/Drag (or Eraser Mode)**: Erase individual 3D scratchpad strokes with hover highlight and adjustable pixel radius (`Esc` exits Eraser Mode).
- **`Ctrl + Z` / `Ctrl + Y` (or `Ctrl + Shift + Z`)**: Global **Undo / Redo** across all interactive edits (object & bone gizmo transforms, bone/rig pose resets, dynamic properties, visibility toggles, SDF operators, scratchpad draw/erase/recolor/clear, measurements, and orbit pivots).

---

### 4. Headless Scene Exporting & Snapshot Generation (`cad-save` / `cad save`)

```bash
# Exact 2-manifold CSG boolean merge to STL with post-boolean sliver/pinch cleanup
cad save -s scenes/assembly_demo.py -o output/assembly.stl --merge --cleanup

# Export to 3MF, FBX, GLB, OBJ, PLY, BLEND, DXF, or SVG (auto-detected from extension)
cad save -s scenes/parametric_demo.py -e output/model.glb
cad save -s scenes/skinning_demo.py -e output/rigged.fbx
cad save -s scenes/assembly_demo.py -e output/model.stl --ascii

# Export directly from an in-memory script to disk, stdout, or base64 JSON memory buffer
cad save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" -o output/box.stl
cad save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" --memory --format stl --json
cad save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" -o - --format stl > box.stl

# Volumetric SDF merge with smooth blending (Marching Cubes)
cad save -s scenes/assembly_demo.py --sdf-merge smooth_union --sdf-k 3.0 --voxel-size 0.2 -o output/merged.stl

# Detect and solidify internal hollow cavities before export
cad save -s hollow_part.stl -o output/solid_part.stl --solidify --cavity-algorithm manifold

# Generate a 4K anti-aliased isometric preview image or X-ray rig multi-view contact sheet
cad save -s scenes/assembly_demo.py -i preview.png --resolution 3840x2160 --cam-ori iso --supersample 4
cad save -s scenes/skinning_demo.py -i rig_check.png --views front,side,iso --xray-bones --bone-labels --param bend=45

# Analyze 3D printability and auto-orient for a printer preset
cad save -s scenes/assembly_demo.py --analyze-print --printer-bed bambu --auto-orient
```

---

### 5. AI Agent CollabBridge (`cad-bridge`)

When the viewer is running, it hosts an HTTP JSON API on port `8765` (additional GUI viewers automatically pick a free port, and `cad --headless` launches a windowless bridge session on an auto-picked free port). External processes and AI agents can discover, query, and manipulate live GUI or headless sessions using `cad-bridge` (or `./bridge.sh` / `bridge.bat`), including chaining multiple actions in a single invocation with `--then`:

```bash
# Discover all running GUI & headless CAD instances (ports, workspaces, active scenes)
cad-bridge instances

# Launch a windowless headless CAD bridge session on an auto-picked free port
cad --headless -f assets/model.fbx
cad-bridge --port <PORT> screenshot snap.png --views front,side,top,iso
cad-bridge --port <PORT> shutdown

# Inspect viewer status, scenes, hierarchy tree, or latest runtime error
cad-bridge status --json
cad-bridge scenes
cad-bridge tree --json
cad-bridge last-error

# Create an in-memory scene tab or hot-reload Python code directly (zero files on disk)
cad-bridge new-scene "Prototype Bracket"
cad-bridge push-code "from cad.scene import CylinderModel; model = CylinderModel(10, 30)" my_part
cat scene.py | cad-bridge push-code - my_part
cad-bridge push-project .

# Switch scenes, read active source code, or validate a script
cad-bridge scene parametric_demo
cad-bridge code
cad-bridge validate scenes/parametric_demo.py

# Select, transform, explode, and chain commands with --then
cad-bridge select "BasePlate" --then translate 10,0,5 --then camera reset
cad-bridge explode 0.5

# Live cross-section slicing, cavity solidification, anatomy & rig verification, and X-ray screenshots
cad-bridge section Z 5.0
cad-bridge section X 0.0 --flip
cad-bridge section clear
cad-bridge slice-center 15.0,-2.0,110.0 Z --json
cad-bridge scan-sections Z 24 --json
cad-bridge rig-check --json
cad-bridge snapshot preview.png --live --resolution 1280x720   # Instant live viewport grab (no scene rebuild)
cad-bridge screenshot rig_xray.png front,side,iso --xray-bones --bone-labels
cad-bridge screenshot hand_zoom.png front,side --xray-bones --focus Hand_L
cad-bridge solidify
cad-bridge plug "Housing" --plug-only --no-auto-cap --max-z 16.8
cad-bridge topology --json
cad-bridge print-check
cad-bridge print-check --details --json   # Exact defect edge coordinates, bounds & shell breakdown

# Query and convert 3D scratchpad annotations
cad-bridge drawings --json
cad-bridge color red
cad-bridge color green 0        # Recolor stroke #0 to green
cad-bridge sweep -1 2.5         # Sweep last stroke into a 3D solid tube
cad-bridge polyline -1 1.5      # Convert last stroke into a PolylineModel
cad-bridge clear-drawings

# Export active viewer model to disk or in-memory base64 JSON
cad-bridge export output/exported_model.stl
cad-bridge export memory --format stl --json
```

---

### 6. Headless Scene Validation & Health Analyzer (`cad check` / `cad-check`)

Validate scene scripts headlessly without opening a GUI window (import checks, instantiation, headless UI dry-run, geometry checks, cavity detection, and 3D printability diagnostics):

```bash
# Validate a single scene or all workspace scenes with JSON output
cad check scenes/parametric_demo.py --json
cad check --all --json

# Validate in-memory scene code (or piped stdin) with zero files created on disk
cad check --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)" --json
cat my_scene.py | cad check --code - --strict

# Override scene parameters, inspect cavities, and enforce strict printer bed checks
cad check scenes/parametric_demo.py --param length=120 --param width=80
cad check scenes/assembly_demo.py --cavities --strict --bed k1_max
cad check scenes/assembly_demo.py --details --strict --json   # Exact defect edge coordinates, shells & per-child topology
```

---

### 7. Installing Bundled AI Agent Skills

Install any or all of the 6 bundled CAD skills (`cad-tool`, `cad-rigging`, `cad-macro-automator`, `cad-mesh-surgery`, `cad-slicer-sandbox`, `cad-visual-inspector`) for your AI coding agent:

```bash
# List all bundled CAD skills
cad --list-skills

# Install all bundled CAD skills (including cad-tool & cad-rigging) into the active workspace (.agents/skills/)
cad --install-skills
# (or: cad --install-skill --all)

# Install a single skill (e.g. cad-rigging) or target another agent (antigravity, claude, cursor, windsurf, copilot)
cad --install-skill workspace --skill cad-rigging
cad --install-skills global --agent claude

# Or install skills across all installed AI-Toolkit subprojects via the manager CLI
ai-toolkit install-skills
```

---

### 8. Running Tests & Code Coverage

Execute the test suite from `cad/`:

```bash
./run_tests.sh
# Windows: run_tests.bat
# Or inside your activated environment: pytest
```

- **Enforced Coverage**: [pytest.ini](pytest.ini) enforces a minimum of **90% test coverage** across `core/`; test runs below this threshold fail automatically.
- **Coverage Reports**: HTML reports are generated at `cad/htmlcov/index.html` and XML reports at `cad/coverage.xml`.

---

## OpenGL Driver Compatibility & Probing

In virtualized, containerized, or headless environments (such as Android PRoot, headless CI runners, or systems without GPU drivers), default OpenGL drivers may lack hardware WGL/GLX support.

The toolkit includes an automated driver probe:
- **Automatic Fallback**: [scripts/check_gl.sh](scripts/check_gl.sh) tests OpenGL rasterization via [scripts/probe_gl.py](scripts/probe_gl.py) and caches the result in `.venv/.gallium_probe`. If default Mesa `llvmpipe` fails, it automatically selects `softpipe`.
- **Force Re-testing**: Pass `--retest-gl` to any shell launcher script to re-evaluate the host environment:
  ```bash
  ./run.sh --retest-gl
  ./run_tests.sh --retest-gl
  ./scripts/check_gl.sh --retest
  ```
- **Inspect Status**:
  ```bash
  ./scripts/check_gl.sh --status
  ```

---

## Continuous Integration

CI is configured in [`.github/workflows/cad.yml`](../.github/workflows/cad.yml) and runs on pushes and pull requests affecting `cad/` on `main`, `dev/**`, and `release/**`:
- **Matrix**: Runs on Ubuntu (`ubuntu-latest` with Xvfb) for branch pushes/PRs, adds Windows (`windows-latest`) on pull requests targeting `main`, and supports a full Linux + Windows + macOS matrix via manual `workflow_dispatch` (`run_full: true`) on Python 3.12.
- **Action**: Uses the self-contained composite action in [ci/action.yml](ci/action.yml).
- **Artifacts**: Uploads HTML coverage reports and submits `cad/coverage.xml` to Codecov.
