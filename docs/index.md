# AI Toolkit

A modular repository of specialized engineering and media tools, automation workflows, and AI agent skills designed for **human–AI collaboration** first, and autonomous automation where it shines.

![3D Scratchpad — Draw directly on a 3D model and let AI reshape it live](images/scratchpad_demo.webp)

![3D CAD & Scene Viewer — Exploded Electronics Enclosure Assembly](images/cad_viewer_assembly.png)

## Toolkits & Packages

| Module | PyPI Package | Summary |
| :--- | :--- | :--- |
| **AI-Toolkit Manager** (`ai_toolkit/`) | `sanchousf-ai-toolkit` | Unified CLI (`ai-toolkit`) to install, update, inspect, uninstall subprojects, and install bundled AI agent skills. |
| **[3D CAD Toolkit](cad/overview.md)** (`cad/`) | `sanchousf-ai-toolkit-cad` | Hardware-accelerated 3D CAD viewer with **3D Scratchpad** spatial annotations, procedural & parametric modeling, noise generators, Manifold3D CSG booleans, SDF meshing, cavity solidification, skeletal rigging & FBX I/O, 3D printability analysis, and AI Agent CollabBridge. |
| **[Video Toolkit](video/overview.md)** (`video/`) | `sanchousf-ai-toolkit-video` | Fast, lossless (**zero-reencode**) video container and audio/subtitle track manipulation CLI & Python API powered by MKVToolNix and FFmpeg. |

## Quick Install

```bash
# Install the manager CLI + all toolkits
pip install "sanchousf-ai-toolkit[all]"

# Or install individual packages
pip install sanchousf-ai-toolkit-cad
pip install sanchousf-ai-toolkit-video
```

See [Installation](getting-started/installation.md) for optional extras (`cad[remesh]`, `cad[blender]`, `cad[all]`), native backend setup, and contributor environments.

## Philosophy: Building *Together* With AI

- **3D Scratchpad — Draw on Models Instead of Chat**: Draw color-coded 3D polylines directly onto models or cross-section caps (`Ctrl+Left Drag`). AI agents inspect exact 3D millimeter coordinates, centroids, bounds, and colors via `cad-bridge drawings --json` (`cad_bridge_drawings`), or convert strokes straight into solid geometry (`sweep` / `polyline`).
- **Shared Live Workspace**: Open the interactive 3D viewer, sketch annotations with the **3D Scratchpad**, adjust **custom per-scene UI controls**, or drag **Auto-Rig Guide Pins** and bones — while an AI agent inspects the exact same state over **CollabBridge (`cad-bridge`)** and applies programmatic updates live.
- **Editable Pipelines, Not Black Boxes**: Auto-rigging, cavity solidification, and slicing expose transparent intermediate states so humans and agents can hand work back and forth effortlessly.
- **In-Memory First, Save When Ready**: Prototype, verify, and hot-reload scenes in memory (`--code`, `cad-bridge push-code`) with zero disk footprint until you decide to save.

## Try 3D Scratchpad in 60 Seconds

1. **Connect via [MCP](getting-started/mcp.md)** (`uvx sanchousf-ai-toolkit-cad`) or launch the viewer locally (`cad`).
2. **Draw directly on any 3D surface** with `Ctrl + Left Drag` (press `1`–`8` for semantic colors — e.g., **Red** for cuts, **Green** for additions, **Cyan** for chamfers; erase with `Ctrl + Right Drag`).
3. **Ask your AI agent**: *"Read the red and green 3D Scratchpad strokes I drew in the viewer and apply those cuts and additions to the model."* The agent fetches exact 3D millimeter coordinates via `cad_bridge_drawings` (`cad-bridge drawings --json`) and updates the scene live.

See the full **[3D Scratchpad Guide](cad/viewer/scratchpad.md)** for palette conventions, cross-section drawing, and stroke-to-solid (`sweep` / `polyline`) workflows.
