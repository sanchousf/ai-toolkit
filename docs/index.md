# AI Toolkit

A modular repository of specialized engineering and media tools, automation workflows, and AI agent skills designed for **human–AI collaboration** first, and autonomous automation where it shines.

![3D CAD & Scene Viewer — Exploded Electronics Enclosure Assembly](images/cad_viewer_assembly.png)

## Toolkits & Packages

| Module | PyPI Package | Summary |
| :--- | :--- | :--- |
| **AI-Toolkit Manager** (`ai_toolkit/`) | `sanchousf-ai-toolkit` | Unified CLI (`ai-toolkit`) to install, update, inspect, uninstall subprojects, and install bundled AI agent skills. |
| **[3D CAD Toolkit](cad/overview.md)** (`cad/`) | `sanchousf-ai-toolkit-cad` | Hardware-accelerated 3D CAD viewer, procedural & parametric modeling, noise generators, Manifold3D CSG booleans, SDF meshing, cavity solidification, skeletal rigging & FBX I/O, 3D printability analysis, and AI Agent CollabBridge. |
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

- **Shared Live Workspace**: Open the interactive 3D viewer, sketch annotations with the **3D Scratchpad**, adjust **custom per-scene UI controls**, or drag **Auto-Rig Guide Pins** and bones — while an AI agent inspects the exact same state over **CollabBridge (`cad-bridge`)** and applies programmatic updates live.
- **Editable Pipelines, Not Black Boxes**: Auto-rigging, cavity solidification, and slicing expose transparent intermediate states so humans and agents can hand work back and forth effortlessly.
- **In-Memory First, Save When Ready**: Prototype, verify, and hot-reload scenes in memory (`--code`, `cad-bridge push-code`) with zero disk footprint until you decide to save.
