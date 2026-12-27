# AI Toolkit

[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://sanchousf.github.io/ai-toolkit/)

A modular repository of specialized engineering and media tools, automation workflows, and AI agent skills designed for **human–AI collaboration** first, and autonomous automation where it shines.

> **Full Documentation & API Reference:** [sanchousf.github.io/ai-toolkit](https://sanchousf.github.io/ai-toolkit/) — [3D CAD Guide](https://sanchousf.github.io/ai-toolkit/cad/overview/) • [Interactive Viewer & 3D Scratchpad](https://sanchousf.github.io/ai-toolkit/cad/viewer/scratchpad/) • [Video Toolkit](https://sanchousf.github.io/ai-toolkit/video/overview/) • [API Reference](https://sanchousf.github.io/ai-toolkit/reference/)

![3D Scratchpad — Draw directly on a 3D model and let AI reshape it live](docs/images/scratchpad_demo.webp)

![3D CAD & Scene Viewer — Exploded Electronics Enclosure Assembly](docs/images/cad_viewer_assembly.png)

---

## Philosophy: Building *Together* With AI

The core idea behind **AI Toolkit** is that a person and an AI agent should be able to **work side-by-side on the same live artifact** — not treat AI as a black-box one-shot generator. Achieving full automation on a task is always a win, but real engineering and creative work is iterative: you want to inspect, sketch, tweak by hand, and hand control back and forth effortlessly.

That is why every tool in this repository pairs **first-class manual & visual interfaces** with **machine-readable agent interfaces** over the exact same state:

- **3D Scratchpad — Draw on the Model Instead of Explaining in Chat**: Instead of trying to describe 3D positions or cuts in text, draw freehand 3D strokes directly onto any model or cross-section (`Ctrl + Left Drag`) using color-coded strokes (e.g., red for cuts, green for additions, cyan for chamfers). The AI agent reads the exact 3D millimeter coordinates, bounds, centroids, and colors via `cad-bridge drawings --json` (`cad_bridge_drawings`) and can even convert strokes directly into solid geometry (`sweep` / `polyline`).
- **Shared Live Workspace**: An artist or engineer can open the interactive 3D viewer, annotate with the **3D Scratchpad**, expose **custom per-scene UI controls** (sliders, toggles, pose controls), or drag **Auto-Rig Guide Pins** and bones by hand — while an AI agent reads those exact strokes, parameters, and pins over **CollabBridge (`cad-bridge`)** and continues the work in real time.
- **Editable Pipelines, Not Black Boxes**: Automated steps (such as auto-rigging, cavity solidification, or mesh slicing) produce transparent, editable intermediate states (e.g., draggable 3D Guide Pins, parametric scene scripts, and in-memory previews) so either the human or the agent can refine any detail before committing to disk.
- **In-Memory First, Save When Ready**: Agents prototype, verify, and hot-reload changes in memory without touching your files until you review the result and ask to save.

### Try 3D Scratchpad in 60 Seconds

1. **Connect via MCP** (`uvx sanchousf-ai-toolkit-cad`) or launch the viewer locally (`cad`).
2. **Draw directly on any 3D surface** with `Ctrl + Left Drag` (press `1`–`8` to pick semantic colors — e.g., **Red** for cuts, **Green** for additions, **Cyan** for chamfers; erase with `Ctrl + Right Drag`).
3. **Ask your AI agent**: *"Read the red and green 3D Scratchpad strokes I drew in the viewer and apply those cuts and additions to the model."* The agent fetches exact 3D millimeter coordinates via `cad_bridge_drawings` (`cad-bridge drawings --json`) and updates the scene live.

---

## Toolkits & Modules

| Module | PyPI Package | Description | Quick Links |
|---|---|---|---|
| **AI-Toolkit Manager** (`ai_toolkit/`) | `sanchousf-ai-toolkit` | Unified CLI (`ai-toolkit`) to install, update, inspect, uninstall subprojects, and install bundled AI agent skills. | [Installation](#installation--quick-start) • [CLI Manager](#ai-toolkit-cli-manager) |
| **[3D CAD Toolkit](cad/README.md)** (`cad/`) | [`sanchousf-ai-toolkit-cad`](https://pypi.org/project/sanchousf-ai-toolkit-cad/) | Hardware-accelerated 3D CAD viewer with **3D Scratchpad** spatial annotations, OS-sandboxed scene isolation & `.cadpkg` packaging/signing, declarative & code-driven `SceneUI` + custom screen/3D viewport HUDs & draggable 3D handles, procedural & parametric modeling, Manifold3D CSG booleans, SDF meshing, cavity solidification, skeletal rigging & FBX I/O, 3D printability analysis, and AI Agent CollabBridge. | [Documentation](cad/README.md) • [3D Scratchpad](https://sanchousf.github.io/ai-toolkit/cad/viewer/scratchpad/) • [Interactive Viewer](cad/README.md#3-launching-the-interactive-3d-viewer) • [AI Bridge](cad/README.md#5-ai-agent-collabbridge-cad-bridge) |
| **[Video Toolkit](video/README.md)** (`video/`) | [`sanchousf-ai-toolkit-video`](https://pypi.org/project/sanchousf-ai-toolkit-video/) | Fast, lossless (**zero-reencode**) video container and audio/subtitle track manipulation CLI & Python API powered by MKVToolNix and FFmpeg. | [Documentation](video/README.md) • [Track Commands](video/README.md#quick-start) • [Backend Setup](video/README.md#installation--backend-setup) |

---

## Installation & Quick Start

Install the lightweight `ai-toolkit` manager CLI (or include toolkits directly via extras):

```bash
# Install only the manager CLI
pip install sanchousf-ai-toolkit

# Or install along with specific toolkits
pip install "sanchousf-ai-toolkit[cad]"
pip install "sanchousf-ai-toolkit[cad-all]"   # includes optional remesh (pyvista) & blender (bpy)
pip install "sanchousf-ai-toolkit[video]"
pip install "sanchousf-ai-toolkit[all]"       # installs both CAD and Video toolkits
```

### AI-Toolkit CLI Manager

Once installed, use the `ai-toolkit` command to manage subprojects and bundled AI agent skills:

```bash
# List available and installed subprojects (supports --installed and --json)
ai-toolkit list

# Install subprojects (supports extras such as cad[brep], cad[remesh], cad[all], or 'all')
ai-toolkit install cad video
ai-toolkit install all

# Update all installed subprojects (pass --self to also update sanchousf-ai-toolkit)
ai-toolkit update --self

# Install bundled AI agent skills for all installed subprojects
ai-toolkit install-skills                              # workspace scope, antigravity (default)
ai-toolkit install-skills --scope global --agent claude

# Preview any action without modifying packages or files
ai-toolkit install cad --dry-run

# Uninstall subprojects
ai-toolkit uninstall video -y
```

### Install Agent Skills (`skills.sh` / `npx skills`)

All 7 bundled AI agent skills (`cad-tool`, `cad-rigging`, `cad-macro-automator`, `cad-mesh-surgery`, `cad-slicer-sandbox`, `cad-visual-inspector`, and `video-tool`) are exposed under `.agents/skills/` for direct installation via [skills.sh](https://skills.sh) / `npx skills` (works with Antigravity, Claude Code, Cursor, Codex, and OpenCode):

```bash
# List all available skills in this repository
npx skills add sanchousf/ai-toolkit --list

# Install all skills, or pick specific ones
npx skills add sanchousf/ai-toolkit
npx skills add sanchousf/ai-toolkit --skill cad-tool --skill cad-rigging
npx skills add sanchousf/ai-toolkit --skill video-tool
```

### Model Context Protocol (MCP) Servers

Both toolkits ship zero-dependency stdio **MCP servers** published to the Official MCP Registry (`io.github.sanchousf/ai-toolkit-cad` and `io.github.sanchousf/ai-toolkit-video`). Any MCP client (Claude Desktop, Cursor, VS Code, Antigravity, etc.) can launch them directly via [`uvx`](https://docs.astral.sh/uv/getting-started/installation/) (install `uv` first if `uvx` is not on your `PATH`):

```json
{
  "mcpServers": {
    "ai-toolkit-cad": {
      "command": "uvx",
      "args": ["sanchousf-ai-toolkit-cad"]
    },
    "ai-toolkit-video": {
      "command": "uvx",
      "args": ["sanchousf-ai-toolkit-video"]
    }
  }
}
```

- **`ai-toolkit-cad`** (`cad-mcp` / `sanchousf-ai-toolkit-cad`): Exposes `cad_open_viewer`, all CollabBridge commands (`cad_bridge_*`, `cad_bridge_cli`), project/package & trust management (`cad_project_*`, `cad_trust_*`), headless export/rendering (`cad_save_*`), headless validation (`cad_check_*`), and all bundled `cad/skills/*/SKILL.md` guides as `skill://` MCP resources.
- **`ai-toolkit-video`** (`video-mcp` / `sanchousf-ai-toolkit-video`): Exposes lossless track & backend tools (`video_check_backends`, `video_tracks_info`, `video_tracks_cli`, `video_list_skills`) and `skill://video-tool` as an MCP resource.

---

## Highlights

### 3D CAD Toolkit (`cad/`)

The **[CAD Toolkit](cad/README.md)** provides an end-to-end 3D modeling, validation, and visualization suite built for autonomous AI agents and interactive engineering workflows:

- **3D Scratchpad (Visual Human–AI Collaboration)**: Draw color-coded 3D polyline annotations directly onto object surfaces, cross-section caps, or 3D space (`Ctrl+Left Drag`, `1`–`8` semantic colors, `Ctrl+Right Drag` stroke eraser). Agents inspect exact 3D millimeter coordinates, centroids, bounding boxes, closed loops, and colors via `cad-bridge drawings --json` (`cad_bridge_drawings`), or convert strokes straight into 3D geometry via `sweep` / `polyline`.
- **Interactive 3D Viewport**: Modular Dear PyGui UI (`cad/viewer/`) with hardware-accelerated OpenGL offscreen rendering (plus CPU fallback), resizable properties panel with draggable splitter, non-blocking scene/bridge/print-check progress indicators, adaptive camera navigation with pickable 3D orbit pivot (`P` / `Alt+Click` / Middle-Click), configurable selection highlight modes (`AABB Box`, `Silhouette`, `Corner Brackets`, `Origin Halo`, `None`), layered Workspace/Global editor settings (`cad config`), multi-folder `scenes_dir` / `scenes_dirs` workspace config, mouse bone & Guide Pin dragging with `Shift+Click` surface-midpoint placement, global Undo/Redo (`Ctrl+Z` / `Ctrl+Y`), live cross-section slicing planes, and measurement calipers.
- **In-Memory Authoring, Headless Workbench & AI Agent CollabBridge**: Zero-disk-footprint `--code` workflows (inheriting Trusted Project Folder scope when open in the viewer), windowless `cad --headless` bridge daemons on auto-picked free ports (`cad_open_viewer(headless=True)`), crash-safe multi-instance discovery (`cad-bridge instances`) and clean teardown (`cad-bridge shutdown`), plus an HTTP JSON API & modular `cad-bridge` CLI (default port `8765` with automatic free-port fallback) supporting `--then` command chaining, `push-code`, `new-scene`, `push-project`, instant live-framebuffer `snapshot`, live cross-section slicing, cavity solidification, `slice-center`, `scan-sections`, `rig-guides`, `auto-rig`, `rig-check`, X-ray `screenshot`, `drawings --json`, topology diagnostics, and export.
- **Procedural & Parametric Modeling + Exact OpenCascade B-rep**: Rich 3D primitives (including `HeightfieldModel`), procedural presets (`TerrainModel`, `RockModel`), modular `noise_generator` + mesh tessellation/displacement, 2D `Sketch2D` extrusions/revolves/sweeps/lofts, optional **OpenCascade B-rep** (`[brep]` / `cadquery-ocp`: `BRepObject`, `.to_brep()`, exact `.fillet()`/`.chamfer()`, `EvaluationPath.BREP`, hybrid B-rep ↔ SDF, and STEP/IGES/BREP export & import with full XCAF assembly hierarchy, names, and sRGB colors), exact Manifold3D CSG booleans with post-boolean STL cleanup (`--cleanup`), assemblies with exploded views, geometry memoization, and universal `FileModel` loading (STEP, IGES, BREP, 3MF, STL, OBJ, PLY, GLB, GLTF, FBX with per-material face groups & `split_by_material=True`, BLEND, and Python scenes) plus `mesh.split_islands()`.
- **Collaborative Auto-Rigging, Skinning & IK**: Guide-Pin Auto-Rig Pipeline (`cad.core.rigging`: auto-detects or seeds body, 5-finger, jaw/mouth, and eye pins from existing skeletons, with interactive `Aim Pin` volume-midpoint placement and L↔R branch mirroring), Dual Quaternion (DQS) & Linear Blend Skinning (LBS) with **Geodesic Voxel Binding** (`voxel`), **Bone Heat Diffusion** (`heat`), `geodesic`, and `distance` weights, 2-bone analytical & FABRIK IK, `Rig Edit Mode`, `verify_rig` diagnostics, X-ray multi-view contact sheets, and pure-Python Binary/ASCII FBX round-trip I/O.
- **Signed Distance Fields (SDF) & Cavity Solidification**: Exact `TriangleMeshSDF` evaluation, smooth polynomial CSG blending, Marching Cubes & Dual Contouring meshing, hollow cavity detection (`manifold`, `linear_slice`, `step_slice`), and declarative `SolidifyOp` / `CavitiesOp` / `PlugOp` operators.
- **3D Printability Analysis**: Watertight/manifold checks, overhang & support volume estimation, 30+ printer build-volume presets (Creality K/Ender/CR, Bambu Lab, Prusa, Voron, Elegoo, Anycubic, Qidi, Sovol, Flashforge, RatRig), and `--auto-orient` optimization.
- **Bundled AI Agent Skills**: Ships 6 installable agent skills (`cad-tool`, `cad-rigging`, `cad-macro-automator`, `cad-mesh-surgery`, `cad-slicer-sandbox`, `cad-visual-inspector`) and PEP 561 type stubs (`.pyi`).

| Skeletal Rigging, Bone Gizmos & Weight Heatmap | Live Cross-Section Slicing & Capped Cuts |
| :---: | :---: |
| ![Skeletal Rigging & Skinning](docs/images/cad_viewer_rigging.png) | ![Live Cross-Section Slicing](docs/images/cad_viewer_slicing.png) |

See **[cad/README.md](cad/README.md)** for full documentation, CLI flags, and setup guides.

### Video Toolkit (`video/`)

The **[Video Toolkit](video/README.md)** provides fast, lossless (**zero-reencode**) container and track editing for individual files or batch media libraries:

- **Zero Re-Encoding**: Copies video, audio, and subtitle bitstreams directly at disk I/O speed via **MKVToolNix** (`mkvmerge`, `mkvextract`, `mkvpropedit`) for Matroska containers and **FFmpeg** (`-c copy`, `ffprobe`, with `static-ffmpeg` bundled fallback) for universal containers (`.mp4`, `.mov`, `.ts`, etc.).
- **Complete Track Workflow**: `video tracks` supports `info` (`--json`), `add`, `extract`, `remove`, instant in-place MKV header edits via `set-flags` (including multi-track `--spec`), and short audio clipping via `sample`.
- **Smart Batch & Sidecar Automation**: Parallel worker execution (`-j/--jobs`), terminal progress bar with elapsed/ETA timing, `--dry-run` previews, atomic `--in-place` replacement, and `--auto-sidecars` with per-folder glob `--sidecar-dir`, `--sidecar-recursive`, `--sidecar-rule` glob/extension templates (`{parent}`, `{tag}`, `charset=`), `--sub-charset`, and automatic legacy subtitle charset & script-based language detection.
- **Bundled Agent Skill & Setup Helper**: Includes `video setup` to verify or install MKVToolNix and `video --install-skills` for the bundled `video-tool` skill.

See **[video/README.md](video/README.md)** for full CLI and Python API usage.

---

## Repository Structure

```text
ai-toolkit/
├── .github/
│   └── workflows/
│       ├── ai-toolkit.yml    # CI for root manager CLI & meta-package
│       ├── cad.yml           # CI for 3D CAD Toolkit
│       ├── video.yml         # CI for Video Toolkit
│       └── release.yml       # Build & PyPI Trusted Publishing for all packages
├── ai_toolkit/               # Root `ai-toolkit` manager CLI & subproject registry
│   ├── cli.py                # CLI entry point (`list`, `install`, `update`, `uninstall`, `install-skills`)
│   └── registry.py           # Subproject metadata & package resolution
├── cad/                      # 3D Computer-Aided Design & Procedural Modeling Toolkit
│   ├── README.md             # In-depth CAD documentation & CLI reference
│   ├── pyproject.toml        # `sanchousf-ai-toolkit-cad` package definition
│   ├── view.py               # High-level 3D CAD viewer & unified CLI entrypoint (`cad`, `cad-view`)
│   ├── viewer/               # Modular viewer package (`app`, `cli`, `window/`, `panels/`, `scene/`)
│   ├── save/                 # Modular headless exporter & snapshot package (`cad-save`, `commands/`)
│   ├── check/                # Modular headless scene validator & printability package (`cad-check`, `commands/`)
│   ├── mcp_server/           # Zero-dependency stdio MCP server (`cad-mcp`, `sanchousf-ai-toolkit-cad`)
│   ├── server.json           # Official MCP Registry manifest (`io.github.sanchousf/ai-toolkit-cad`)
│   ├── remesh.py             # Standalone mesh decimation & remeshing tool
│   ├── core/                 # Modeling, noise_generator, presets, rendering, SDF, rigging, I/O, analysis & CollabBridge
│   ├── scene/                # BaseScene, geometry caching, in-memory loader & mock UI
│   ├── scenes/               # Demo scenes (assembly, parametric, polyline, skinning, terrain diorama, SDF)
│   ├── skills/               # Bundled CAD AI agent skills & installer
│   ├── scripts/              # Cross-platform environment & OpenGL probe helpers
│   ├── ci/                   # CAD CI composite action
│   └── tests/                # Unit & integration test suite (>=90% coverage enforced)
├── video/                    # Lossless Video Container & Track Manipulation Toolkit
│   ├── README.md             # Video toolkit documentation & CLI reference
│   ├── pyproject.toml        # `sanchousf-ai-toolkit-video` package definition
│   ├── cli.py                # Unified `video` CLI entrypoint (`tracks`, `setup`, `install-skills`)
│   ├── tracks.py             # `video-tracks` CLI entrypoint
│   ├── mcp_server.py         # Zero-dependency stdio MCP server (`video-mcp`, `sanchousf-ai-toolkit-video`)
│   ├── server.json           # Official MCP Registry manifest (`io.github.sanchousf/ai-toolkit-video`)
│   ├── core/                 # MKVToolNix/FFmpeg backends, discovery, models & operations
│   ├── skills/               # Bundled `video-tool` AI agent skill & installer
│   ├── ci/                   # Video CI composite action
│   └── tests/                # Unit & CLI tests with coverage
├── tests/                    # Unit tests for root `ai-toolkit` manager CLI
├── setup.py                  # Root `sanchousf-ai-toolkit` package configuration
├── pyproject.toml            # Build backend specification
└── LICENSE                   # MIT License
```

---

## Contributing & Development

1. Clone the repository:
   ```bash
   git clone https://github.com/sanchousf/ai-toolkit.git
   cd ai-toolkit
   ```
2. Install and test any package locally:
   - **Root CLI (`ai-toolkit`)**:
     ```bash
     pip install -e ".[dev]"
     pytest tests/ -v
     ```
   - **3D CAD Toolkit (`cad/`)**:
     - Linux / macOS / Termux: `cd cad && ./setup_dev.sh && ./run_tests.sh`
     - Windows: `cd cad && setup_dev.bat && run_tests.bat`
   - **Video Toolkit (`video/`)**:
     ```bash
     cd video
     pip install -e ".[dev]"
     pytest -v --cov=core
     ```

### Continuous Integration & Releases

- Path-scoped GitHub Actions workflows validate `ai_toolkit/`, `cad/`, and `video/` independently on pushes and pull requests to `main`, `dev/**`, and `release/**`.
- Pull requests targeting `main` run on both Ubuntu and Windows; manual `workflow_dispatch` supports a `run_full` toggle to test across Linux, Windows, and macOS.
- Publishing a GitHub Release triggers [`.github/workflows/release.yml`](.github/workflows/release.yml), which builds, verifies (`twine check`), attaches artifacts, and publishes `sanchousf-ai-toolkit-cad`, `sanchousf-ai-toolkit-video`, and `sanchousf-ai-toolkit` to PyPI.
