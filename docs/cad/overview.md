# 3D CAD Toolkit Overview

The **3D CAD Toolkit** (`sanchousf-ai-toolkit-cad`) is built for **human–AI collaborative 3D design**, combining a hardware-accelerated Dear PyGui 3D viewport, a live **3D Scratchpad** (draw directly on models instead of describing geometry in chat), parametric & procedural modeling, modular noise generators, optional **OpenCascade B-rep** (`cadquery-ocp` with STEP/IGES/BREP I/O), Manifold3D CSG booleans, SDF meshing, skeletal rigging, 3D printability diagnostics, an HTTP/CLI AI Agent CollabBridge, and a built-in **Model Context Protocol (MCP) server** (`cad-mcp` / `uvx sanchousf-ai-toolkit-cad`, see [MCP Servers](../getting-started/mcp.md)).

## Viewer Showcase

| Exploded Multi-Part Assembly & 3D Gizmos | Skeletal Rigging, Bone Gizmos & Weight Heatmap |
| :---: | :---: |
| ![Exploded Electronics Enclosure Assembly](../images/cad_viewer_assembly.png) | ![Skeletal Rigging & Skinning](../images/cad_viewer_rigging.png) |

| Live Cross-Section Slicing & Hollow Cavity Caps | Live Slider-Driven Parametric CAD |
| :---: | :---: |
| ![Live Cross-Section Slicing](../images/cad_viewer_slicing.png) | ![Parametric CAD Feature Explorer](../images/cad_viewer_parametric.png) |

## 3D Scratchpad: Draw on Models Instead of Chat

![3D Scratchpad annotations drawn on an electronics enclosure](../images/viewer/scratchpad_annotations.png)

Describing 3D locations and edits in plain text is slow and ambiguous. With the **[3D Scratchpad](viewer/scratchpad.md)**, you draw freehand 3D polylines directly onto model surfaces or cross-section caps (`Ctrl + Left Drag`) using semantic colors (`1`–`8`: e.g., Red for cuts, Green for additions, Cyan for edge chamfers). Your AI agent queries exact 3D millimeter coordinates, centroids, bounding boxes, closed-loop flags, and colors via `cad-bridge drawings --json` (`cad_bridge_drawings`), or converts strokes directly into solid geometry (`sweep` / `polyline`).

## Interactive Viewer Highlights

- **Instant Startup & Progress Feedback**: Opens immediately with an empty viewport and loads the initial scene asynchronously with a live progress bar (`BaseScene.report_progress()`), plus a centered popup progress bar for bridge-pushed updates and non-blocking Print Checks.
- **Modular Foldable Properties Panel (`cad/viewer/panels/`)**: Two-level auto-discovered **Panels → Sections** architecture with distinct uppercase accent Panel headers, compact inner Section headers, draggable splitter resizing, responsive widget widths, and persisted folded/expanded states (`panel_sections` in `.cad/settings.json` / Global settings).
- **3D Navigation & Editing**:
    - **Left Drag**: Orbit camera around active 3D pivot; click to select meshes or skeleton bones.
    - **Right Drag + WASD/Q/E**: First-person fly mode with adaptive camera speed.
    - **Middle Click / Alt+Left Click / `P`**: Pick exact 3D orbit pivot (`Esc` resets).
    - **`Q`/`W`/`E`/`R`/`M`/`P`**: Select, Move, Rotate, Scale, Caliper Measure, Pick Pivot (`WORLD`/`LOCAL` gizmo spaces).
    - **`Ctrl + Left Drag` / `Ctrl + Right Drag`**: Draw or erase 3D Scratchpad annotations (`C` / `1`–`8` for colors).
    - **`Ctrl + Z` / `Ctrl + Y`**: Global Undo / Redo across all interactive edits.

## Architecture

```text
cad/
├── view.py               # High-level CLI & viewer entrypoint (`cad`, `cad-view`)
├── viewer/               # Modular viewer package (`app`, `cli`, `window/`, `panels/`, `scene/`)
├── save/                 # Modular headless exporter & snapshot package (`cad-save`, `commands/`)
├── check/                # Modular headless scene validator & printability package (`cad-check`, `commands/`)
├── mcp_server/           # Zero-dependency stdio MCP server (`cad-mcp`, `sanchousf-ai-toolkit-cad`)
├── server.json           # Official MCP Registry manifest (`io.github.sanchousf/ai-toolkit-cad`)
├── core/
│   ├── primitives/       # Box, RoundedBox, Sphere, Cylinder, Cone, Torus, Heightfield, Text, Polyline
│   ├── presets/          # TerrainModel, RockModel
│   ├── noise_generator/  # Perlin, Simplex, Value, White, Voronoi, RadialVoronoi, FBM, Composite
│   ├── modeling/         # Sketches, Extrude/Revolve/Sweep/Loft, Subdivide, Displace, Modifiers, Assemblies
│   ├── geometry/         # MeshObject, ObjectGroup, CADPart, FileModel, Bone, Skinning
│   ├── brep/             # Optional OpenCascade B-rep (BRepObject, entities, analytic converters)
│   ├── sdf/              # Analytical & TriangleMeshSDF, Smooth CSG, Solidify/Plug ops
│   ├── rigging/          # Guide-Pin Auto-Rigger, DQS/LBS weights, 2-bone & FABRIK IK
│   ├── analysis/         # Printability, 30+ Printer Presets, Topology, Cavities, Rig QA
│   ├── io/               # STEP, IGES, BREP, 3MF, FBX, STL (bin/ASCII), OBJ, PLY, GLB, GLTF, BLEND, DXF, SVG
│   └── bridge/           # CollabBridge REST API & self-registering CLI commands
└── scene/                # BaseScene/CadScene, async buttons, progress reporting, loader & cache
```
