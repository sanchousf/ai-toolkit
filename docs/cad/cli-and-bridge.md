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

When the viewer is running, it hosts an HTTP JSON API on port `8765` (configurable via `bridge_port`).

```bash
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
```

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
| `--unsafe-no-sandbox` | Explicitly opt out of OS sandboxing and run in-process (unsafe). |
