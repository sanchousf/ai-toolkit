# Model Context Protocol (MCP) Servers

Both the **3D CAD Toolkit** and the **Video Toolkit** ship zero-dependency stdio **Model Context Protocol (MCP)** servers published on the Official MCP Registry:

| Server | Official Registry Name | PyPI Package | Local CLI Alias |
| :--- | :--- | :--- | :--- |
| **3D CAD Toolkit** | `io.github.sanchousf/ai-toolkit-cad` | `sanchousf-ai-toolkit-cad` | `cad-mcp` |
| **Video Toolkit** | `io.github.sanchousf/ai-toolkit-video` | `sanchousf-ai-toolkit-video` | `video-mcp` |

---

## Prerequisites (`uv` / `uvx`)

MCP clients launch Python servers using [`uvx`](https://docs.astral.sh/uv/getting-started/installation/) (bundled with `uv`). If `uvx` is not installed yet:

- **macOS / Linux:**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- **Windows (winget):**
  ```powershell
  winget install --id=astral-sh.uv -e
  ```
- **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- **pip:**
  ```bash
  pip install uv
  ```
- **Homebrew:**
  ```bash
  brew install uv
  ```

---

## Client Configuration (`uvx`)

Add either or both servers to your MCP client configuration (Claude Desktop, Cursor, VS Code, Antigravity, etc.):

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

If you already have the packages installed in a local environment, you can also invoke `cad mcp` / `cad-mcp` or `video mcp` / `video-mcp` directly (or `python -m cad.mcp_server` / `python -m video.mcp_server`).

### Antigravity Plugin Support

This repository also ships native Antigravity plugin manifests:

- **Direct install from GitHub** (`.antigravity-plugin/plugin.json` + `mcp_config.json`):
  ```bash
  agy plugin install https://github.com/sanchousf/ai-toolkit
  ```
- **Workspace auto-discovery** (`.agents/plugins/ai-toolkit/`): Opening this repository in Antigravity automatically discovers and enables both `ai-toolkit-cad` and `ai-toolkit-video` MCP servers as a single toggleable plugin.

---

## Exposed Capabilities

### 3D CAD MCP Server (`ai-toolkit-cad`)

- **Interactive Viewer Launch (`cad_open_viewer`)**: Launches the interactive Dear PyGui 3D viewer (`cad-view`) detached in the background with CollabBridge enabled so MCP-only agents can collaborate live with a human (reuses an already-running viewer by default).
- **3D Scratchpad & Spatial Markup (`cad_bridge_drawings`, `cad_bridge_color`, `cad_bridge_sweep`, `cad_bridge_polyline`, `cad_bridge_clear_drawings`)**: Lets a human draw color-coded 3D strokes directly onto models in the viewport instead of describing 3D edits in chat. The agent reads exact 3D millimeter coordinates, centroids, bounds, closed loops, and colors, and can convert strokes straight into swept solids or polylines.
- **Live CollabBridge Commands (`cad_bridge_*`, `cad_bridge_cli`)**: Dynamically discovered at runtime from `cad.core.bridge.commands.get_command_map()` and dispatched via `run_commands()` — includes scene injection (`push-code`, `new-scene`), live snapshots/X-ray screenshots, cross-section slicing, cavity solidification, auto-rigging, and `--then` command chaining.
- **Headless Export & Rendering (`cad_save_*`)**: Dynamically discovered from `cad.save.commands.get_command_map()` (`cad_save_scenes`, `cad_save_export`, `cad_save_preview`, `cad_save_analyze`) for exporting STL/OBJ/3MF/GLB/FBX/DXF/SVG meshes and rendering single/multi-view PNG previews without opening a GUI window.
- **Headless Scene Validation (`cad_check_*`)**: Dynamically discovered from `cad.check.commands.get_command_map()` (`cad_check_validate`, `cad_check_all`, `cad_check_capabilities`) for watertightness, manifold integrity, cavity analysis, and 3D printer bed fit checks.
- **Bundled Skill Resources (`skill://<name>`)**: Exposes all bundled `cad/skills/*/SKILL.md` guides as readable MCP Markdown resources (`cad-tool`, `cad-rigging`, `cad-macro-automator`, `cad-mesh-surgery`, `cad-slicer-sandbox`, `cad-visual-inspector`).

### Video MCP Server (`ai-toolkit-video`)

- **Backend Discovery (`video_check_backends`)**: Inspects available MKVToolNix (`mkvmerge`, `mkvextract`, `mkvpropedit`) and FFmpeg (`ffmpeg`, `ffprobe`) executables.
- **Track Inspection & Editing (`video_tracks_info`, `video_tracks_cli`)**: Losslessly inspects, adds, extracts, removes, or edits audio and subtitle tracks (`--dry-run`, `--in-place`, `--auto-sidecars`) without re-encoding.
- **Bundled Skill Resource (`skill://video-tool`)**: Exposes `video/skills/video-tool/SKILL.md` as an MCP Markdown resource.
