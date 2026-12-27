# CLI & CollabBridge Reference

## Core CLI Commands

### Interactive Viewer (`cad` / `cad-view`)

```bash
cad                                         # Launch viewer discovering workspace scenes
cad scenes/assembly_demo.py                 # Open a specific scene or 3D/B-rep file (.step, .iges, .brep, .3mf, .fbx, .stl, .glb, ...)
cad --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)"
cad -s assembly_demo --slice --slice-axis X --slice-offset 0.0
cad -s housing --solidify
cad --opengl                                # or --cpu for software fallback
cad --headless -f assets/model.fbx          # Windowless CollabBridge daemon on an auto-picked free port
cad --headless --idle-timeout 300           # Headless mode with custom 5-minute idle auto-exit (0 disables)
```

### Headless Exporter & Snapshots (`cad save` / `cad-save`)

```bash
# Exact 2-manifold CSG boolean union + post-boolean sliver/pinch STL cleanup
cad save -s scenes/assembly_demo.py -o output/assembly.stl --merge --cleanup

# Export to STEP, IGES, BREP (with [brep] extra), 3MF, FBX, GLB, OBJ, PLY, BLEND, DXF, SVG, or ASCII STL
cad save -s scenes/assembly_demo.py -e output/assembly.step
cad save -s scenes/parametric_demo.py -e output/model.glb
cad save -s scenes/assembly_demo.py -e output/model.stl --ascii

# Zero-disk in-memory or stdout export
cad save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" --memory --format stl --json
cad save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" -o - --format stl > box.stl

# High-resolution anti-aliased snapshot or X-ray rig contact sheet
cad save -s scenes/assembly_demo.py -i preview.png --resolution 3840x2160 --supersample 4
cad save -s scenes/skinning_demo.py -i rig.png --views front,side,iso --xray-bones --bone-labels
```

### Headless Validator (`cad check` / `cad-check`)

```bash
cad check scenes/parametric_demo.py --json
cad check --all --json
cad check scenes/assembly_demo.py --details --strict --json
cat my_scene.py | cad check --code - --strict
```

### Project Scaffolding & Config (`cad init` / `cad config`)

```bash
cad init path/to/project --bed 300x300x400 --install-skill
cad config show --json
cad config validate
cad config set selection_highlight_mode Silhouette --global
```

---

## AI Agent CollabBridge (`cad-bridge`)

When the viewer is running, it hosts an HTTP JSON API on port `8765` by default (if `8765` is busy, additional GUI viewers automatically fall back to a free port; `--headless` instances always auto-pick a free port unless `--bridge-port` is specified).

```bash
# Discover all running GUI & headless viewers (auto-prunes crashed/stale instances)
cad-bridge instances

# Status, scenes, tree, and async error check
cad-bridge status --json
cad-bridge scenes
cad-bridge tree --json
cad-bridge last-error

# Live in-memory code & project injection
cad-bridge new-scene "Prototype Bracket"
cat scene.py | cad-bridge push-code - my_part
cad-bridge push-project .

# Instant live-framebuffer snapshot (no scene rebuild)
cad-bridge snapshot preview.png --live --resolution 1280x720

# Chained transforms, slicing, solidification & printability
cad-bridge select "BasePlate" --then translate 10,0,5 --then camera reset
cad-bridge section Z 5.0
cad-bridge solidify
cad-bridge print-check --details --json
cad-bridge export output/model.stl

# Cleanly stop a headless (or GUI) viewer session
cad-bridge --port <PORT> shutdown
```

### Headless CAD Workbench & Multi-Instance Discovery

AI agents can launch a persistent, windowless CAD session on an isolated auto-picked port — either via CLI (`cad --headless -f model.fbx`) or MCP (`cad_open_viewer(headless=True, scene_file="model.fbx")`) — without disturbing the user's interactive GUI viewer:

- **Inspect existing 3D files visually:** Open any `.fbx`, `.stl`, `.glb`, `.obj`, `.step`, `.blend`, `.cadpkg`, or `.py` file headlessly, inspect its hierarchy (`tree`), measure dimensions (`measure`), slice cross-sections (`section` / `scan-sections`), check rigs (`rig-check`), and capture multi-view or focused PNG screenshots (`screenshot`).
- **Iterative 3D asset construction:** Build meshes using high-level CAD primitives, `Sketch2D`, extrusions, revolves, sweeps, lofts, B-rep, or SDF CSG via `push-code`, visually inspect screenshots in the same warm session, verify `print-check` / `topology`, and `export` to `.stl`/`.glb`/`.obj`/`.fbx`/`.step` — without manipulating raw triangles.
- **Zero-config multi-viewer discovery:** Every running viewer writes an atomic, owner-only per-instance descriptor (`~/.cad/bridge_token_<port>.json`). `cad-bridge instances` (`cad_bridge_instances`) lists all live GUI and headless sessions with their `port`, `mode`, `workspace`, `active_scene`, and `selected_object`, while automatically pruning dead PIDs and corrupt files.
- **Trusted project inheritance for in-memory scenes:** When a Trusted Project Folder is open in the viewer, in-memory scenes created via `push-code` or `+ New In-Memory Scene` automatically inherit its scoped project sandbox (accessing project assets, sibling modules, and `.cad/cache` while staying isolated from the rest of the host). Untrusted folders and `.cadpkg` archives always fall back to zero-FS mode.

!!! warning "Checking Bridge Output & Async Errors"
    Always inspect `cad-bridge` exit codes (`0` = ok, `1` = client error, `2` = connection refused or CLI usage error) and JSON `"error"` / `"status"` fields. Mutating commands (`push-code`, `push-project`, `scene`, `reload`, `solidify`, `export`, `auto-rig`) run asynchronously on the viewer's main thread — follow up with `cad-bridge last-error` to verify no Python or geometry exception occurred.


---

## Sandboxed Projects, `.cadpkg` Packaging & Trust (`cad project`, `cad trust`)

Every scene execution across `cad`, `cad save`, `cad check`, and `cad-bridge` runs inside an isolated OS-sandboxed worker process by default:

```bash
# Create a new Trusted Project Folder (safe for users & AI agents on empty directories)
cad project init ./my_robot [--name "My Robot"] [--no-trust]

# Bundle a project into a shareable .cadpkg archive (optionally prepacking .cad/cache)
cad project pack ./my_robot -o my_robot.cadpkg [--include-cache]

# Unpack a .cadpkg archive into an empty folder for code editing
cad project unpack my_robot.cadpkg ./my_robot_edit [--trust]

# Manage host-owned Trusted Project Folders
cad trust list
cad trust add ./my_project --yes
cad trust remove ./my_project
```

#### `cad project` & `cad trust` Arguments

| Command | Argument | What it does | If omitted |
| :--- | :--- | :--- | :--- |
| `project init` | `directory` *(required)* | New or empty project directory (`cad_project.json`, `scenes/main.py`, `assets/`). | Error. |
| `project init` | `--name NAME` | Sets `"name"` in `cad_project.json` and `MainScene.name`. | Uses the folder name. |
| `project init` | `--no-trust` | Skips registering `<directory>` in the host trust registry. | Auto-registers as trusted. |
| `project pack` | `directory` *(required)* | Source project folder to bundle (skips `__pycache__`, `.git`, `.venv`, `.cad/tmp`). | Error. |
| `project pack` | `-o` / `--output PATH` | Destination `.cadpkg` path (`.cadpkg` appended if missing). | Creates `<parent>/<folder_name>.cadpkg`. |
| `project pack` | `--include-cache` | Bundles `.cad/cache/*.npz` for instant loading on other machines. | Cache is excluded. |
| `project pack` | `--entry REL_PATH` | Default entry scene `.py` recorded in `manifest.json`. | Picks the first `.py` scene alphabetically (`scenes/` first, then root). |
| `project pack` | `--name NAME` | Package display name stored in `manifest.json`. | Uses the source folder name. |
| `project unpack` | `package`, `directory` *(required)* | Source `.cadpkg` file and empty destination directory. | Error. |
| `project unpack` | `--trust` | Registers `<directory>` as a Trusted Project Folder after extraction. | Extracted folder remains untrusted. |
| `trust add` | `directory` *(required)*, `-y` / `--yes` | Registers an existing folder (rejects broad/sensitive dirs). `--yes` skips confirmation on non-empty folders. | Prompts `[y/N]` interactively; errors in non-interactive shells. |
| `trust remove` | `directory` *(required)* | Removes `<directory>` from the host trust registry. | Error. |

### Shared Sandbox Flags (`cad`, `cad save`, `cad check`)

| Flag | Description |
| :--- | :--- |
| `--sandbox-config <file>` | Host-owned JSON/TOML sandbox limits file (overrides global app-data `sandbox.json`; supports per-profile `trusted`, `untrusted`, and `strict` sections). |
| `--sandbox-strict` | Confine all temp/env/cache files inside `.cad/tmp/run_<pid>_*/` (auto-cleaned + stale-swept), mount project dirs read-only, and apply strict limits (12.5% RAM, 5 min timeout). |
| `--sandbox-timeout <sec>` | Wall-clock timeout in seconds (`0` = unlimited; defaults: `trusted` = unlimited, `untrusted` = `1800s`, `strict` = `300s`). |
| `--sandbox-max-memory <MiB>` | Worker memory limit in MiB (`0` = unlimited; defaults: `trusted` = 100% / unlimited, `untrusted` = 25% RAM, `strict` = 12.5% RAM). |
| `--sandbox-max-cpu-percent <pct>` | Worker CPU utilization cap (`100` or `0` = unlimited; defaults: `trusted` = 100%, `untrusted` = 50%, `strict` = 25%). |
| `--sandbox-max-cpu-count <n>` | Worker logical CPU / thread count cap (`0` = unlimited; takes priority over `--sandbox-max-cpu-percent`). |
| `--sandbox-max-cpu-time <sec>` | Worker CPU time limit in seconds (`0` = unlimited). |
| `--sandbox-max-package-size <MiB>` | Maximum uncompressed `.cadpkg` size in MiB (`0` = unlimited; default `4096` MiB). |
| `--unsafe-no-sandbox` | Explicitly opt out of OS sandboxing and run in-process (unsafe). |
