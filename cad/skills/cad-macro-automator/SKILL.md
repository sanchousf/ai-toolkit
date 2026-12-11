---
name: cad-macro-automator
description: >-
  Headless automation driver for blackbox and external CAD systems. Formulates robust, parameterized macro scripts, controls headless CLI/IPC/REST bridge daemons, parses machine-readable telemetry and error hints, handles execution timeouts and retries, solidifies meshes, creates plugs, and inspects layer cross-sections via slicing tools without source code access.
license: MIT
metadata:
  version: v2
---

# CAD Macro Automator & Blackbox Driver Skill

When a CAD engine is a closed binary, external CLI tool, or headless service without accessible source code, agents must interact with it through **idempotent macro automation**, **standardized CLI flags**, **IPC/REST bridge daemons**, and **external slice-inspection tools**.

---

## Prerequisites & Installation

Before running `cad`, `cad-save`, `cad-check`, or `cad-bridge`, verify the CLI is installed on `PATH`:

```bash
cad --version
```

If `cad` is not found (for example, when this skill was installed standalone via `npx skills add sanchousf/ai-toolkit`), install the package first:

```bash
pip install sanchousf-ai-toolkit-cad
# Upgrade an existing installation if a command or flag is missing:
pip install -U sanchousf-ai-toolkit-cad
# (or if managed via ai-toolkit: ai-toolkit update)
```

---

## 🛠 Core Responsibilities & Three-Tier Blackbox Architecture

Agents operate across three distinct integration tiers when interacting with a blackbox CAD system:

```mermaid
flowchart TD
    subgraph Tier 1: Headless CLI Pipeline
        CLI["cad / cad-save / cad-check CLI"] -->|--solidify / --plug-only| ExportedSTL["Watertight STL / OBJ"]
        CLI -->|--code stdin| InMemModel["In-Memory Mesh"]
    end

    subgraph Tier 2: Live IPC Bridge Daemon
        Daemon["CAD Bridge Daemon (:8765)"] -->|POST /section| LiveClipper["Cross-Section Clipping Plane"]
        Daemon -->|POST /model/fill_cavity| PlugExtractor["Solidify / Cavity Plug"]
        Client["scripts/bridge_client.py"] --> Daemon
    end

    subgraph Tier 3: Independent Audit & Verification
        ExternalAuditor["audit_printability.py / Slicer"] -->|Layer Polygon Contours| Verification["Watertight & Void Inspection"]
        ExportedSTL --> ExternalAuditor
    end
```

1. **Tier 1: Headless CLI Pipelines**: Direct invocation of binary executables (`cad save`, `cad check`) with machine-readable `--json` flags.
2. **Tier 2: Live IPC Bridge Daemon**: Real-time inspection and parametric manipulation over REST/WebSocket endpoints (`:8765`) using `bridge_client.py`.
3. **Tier 3: Independent Blackbox Auditing**: Verifying geometry (zero interior voids, socket clearances, watertight manifolds) using standalone slicers (`audit_printability.py`) completely outside the CAD engine.

---

## 🚀 Tier 1: Blackbox CLI Automation

### 1. Mesh Solidification (Sealing Hollow Cavities)
Solidify hollow bodies or cavities into fully dense parts without touching CAD internals:
```powershell
# Manifold decomposition (exact negative B-Rep shell detection)
cad save -s model.stl -o solid_model.stl --solidify --cavity-algorithm manifold

# Solidify open-bottom shells with targeted boundaries (no auto-cap)
cad save -s model.stl -o solid_model.stl --solidify --cavity-algorithm manifold --no-auto-cap

# Organic / non-manifold meshes via smooth ruled layer lofts
cad save -s organic.stl -o solid_organic.stl --solidify --cavity-algorithm linear_slice --cavity-step 0.4

# Staircase step extrusion for rapid prototypes
cad save -s draft.stl -o solid_draft.stl --solidify --cavity-algorithm step_slice --cavity-step 0.5
```

### 2. Extracting Isolated Cavity Plugs
Extract watertight positive plugs of interior voids (for casting cores, separate multi-material printing, or buoyancy calculations):
```powershell
# Extract all interior cavity plugs into a separate STL
cad save -s model.stl -o cavity_plug.stl --solidify --plug-only

# Extract specific cavity index (e.g. cavity 1 only, minimum volume 50 mm³)
cad save -s model.stl -o plug_1.stl --solidify --plug-only --plug-indices 1 --cavity-min-vol 50.0
```

### 3. Headless Printability & Void Telemetry
Audit watertightness, genus, and detect hollow cavities headlessly:
```powershell
# Check topology and printability with machine-readable JSON
cad check model.stl --json

# Strict bed boundary and manifold audit
cad check model.stl --strict --json
```

---

## 🛰️ Tier 2: IPC Daemon Driver (`scripts/bridge_client.py`)

When the CAD viewer or background daemon is running, control it headlessly via `bridge_client.py`.

### 1. Viewport & Topology Telemetry
```powershell
# Query active scene, selection, and bounding box
python scripts/bridge_client.py --port 8765 status

# Deep topological diagnostics (watertight, manifold shells, genus, volume)
python scripts/bridge_client.py --port 8765 topology

# List all open scenes (on-disk and in-memory)
python scripts/bridge_client.py --port 8765 scenes
```

### 2. Interactive Cross-Section Slicing
Inspect internal walls and cavities by driving the section clipping plane:
```powershell
# Slice along Z axis (Horizontal layers) at +5.0 mm
python scripts/bridge_client.py --port 8765 section Z 5.0

# Slice along X axis (Sagittal / Side) at 0.0 mm with flipped normal
python scripts/bridge_client.py --port 8765 section X 0.0 --flip

# Reset and clear clipping plane
python scripts/bridge_client.py --port 8765 section clear
```

### 3. Solidifying & Extracting Plugs via Daemon
```powershell
# Solidify active model using default manifold decomposition
python scripts/bridge_client.py --port 8765 solidify

# Solidify specific target object using smooth ruled layer lofts
python scripts/bridge_client.py --port 8765 solidify "Base_Group" --algorithm linear_slice --step 0.4

# Solidify with custom bounds and no boundary auto-capping
python scripts/bridge_client.py --port 8765 solidify "Base" --no-auto-cap --min-z 0.0 --max-z 16.8

# Extract isolated cavity plug only (without fusing to base)
python scripts/bridge_client.py --port 8765 plug "Housing" --plug-only
```

### 4. Dynamic Code Injection & Headless Export
```powershell
# Hot-reload in-memory Python scene code into running viewer
python scripts/bridge_client.py --port 8765 push-code scene_patch.py "PatchedScene"

# Trigger headless export directly from running daemon
python scripts/bridge_client.py --port 8765 export "output/solidified.stl" --format stl

# Always check async viewer errors after mutating bridge commands
cad-bridge last-error
```

> **Always inspect bridge output**: Check exit codes, stdout/stderr (`[CollabBridge Client ...]`, `[CollabBridge CLI]`), and JSON `"error"` / `"status"` fields on every call. Because mutating actions (`push-code`, `push-project`, `scene`, `solidify`, `export`) run asynchronously on the viewer's main thread, always poll `cad-bridge last-error` (or `GET /status`) afterward to confirm no script or geometry error occurred.

---

## 🔬 Tier 3: Independent Slicing Verification (`audit_printability.py`)

Even if the blackbox CAD engine claims a model is solidified, verify it independently by slicing layer polygons.

```powershell
# 1. Single-layer cross-section check at Z = 5.0 mm (outputs interior_hole_loops)
python ../cad-slicer-sandbox/scripts/audit_printability.py model.stl --slice-z 5.0

# 2. Layer range scan across cavity height (e.g. Z = 1.0 mm to 16.0 mm, step = 1.0 mm)
python ../cad-slicer-sandbox/scripts/audit_printability.py model.stl --scan-z-min 1.0 --scan-z-max 16.0 --scan-step 1.0

# 3. Export SVG cross-section layer for visual inspection
python ../cad-slicer-sandbox/scripts/audit_printability.py model.stl --slice-z 5.0 --export-svg layer_5mm.svg
```

### Verification Criteria for Blackbox Solidification:
- **Inside Sealed Cavity ($Z \in [Z_{min}, Z_{max}]$)**: `interior_hole_loops == 0` (or purely solid exterior shells).
- **At Functional Sockets ($Z \ge Z_{socket\_floor}$)**: Expected mounting socket perimeter holes **must remain present** and unobstructed.

---

## 🕳️ Universal Blackbox Recipe: Socket Preservation & Cavity Sealing

When a model has intentional functional sockets (e.g. feet slots) open to the outside, but leak holes connect the socket floors to a hollow internal cavity:

```mermaid
sequenceDiagram
    autonumber
    participant Agent as Agent
    participant CAD as Blackbox CAD Engine
    participant Slicer as Slicer / Audit Tool

    Agent->>CAD: 1. Apply Positive Seal Patch flush at socket floor (Z <= Z_floor)
    Agent->>CAD: 2. Solidify Cavity (--solidify --no-auto-cap)
    Agent->>CAD: 3. Subtract Negative Cutter (Z >= Z_floor - epsilon, +0.35mm buffer)
    CAD-->>Agent: Output Watertight Solidified STL
    Agent->>Slicer: 4. Scan Layers (Z_min to Z_floor): interior_holes == 0?
    Slicer-->>Agent: Verification Passed (100% Solid & Sockets Clear)
```

1. **Step 1: Positive Seal Patch**:
   - Create a thin seal plate overlapping the leak hole boundaries.
   - Stop flush at the socket floor level ($Z \le Z_{floor}$).
2. **Step 2: Solidify with `--no-auto-cap`**:
   - Run cavity solidification. Because the leak holes are sealed, the entire interior cavity solidifies solid.
3. **Step 3: Negative Cutter Trimming (`DifferenceOp`)**:
   - If any seal patch material protrudes upward into the socket, subtract a negative cutter extruded from the socket footprint.
   - Start the cutter strictly at or above the socket floor ($Z \ge Z_{floor} - \epsilon$) with a small wall clearance buffer ($\approx 0.35\text{ mm}$).
   - This cleanly restores functional socket depth while preserving the seal below.
4. **Step 4: Blackbox Slicing Audit**:
   - Run `audit_printability.py --scan-z-min ... --scan-z-max ...` to guarantee zero internal voids below the socket floor.

---

## 🛡️ Error Translation & Self-Healing Matrix

When blackbox CAD commands fail, follow this automated recovery matrix:

| Blackbox Error Hint | Root Cause | Automated Self-Healing Action |
| :--- | :--- | :--- |
| `Boolean non-manifold input` | Self-intersecting or open boundaries in input mesh | Run `cad-mesh-surgery/scripts/repair_mesh.py --manifold` before booleans |
| `Cavity count: 0` (expected voids) | Air leak through unsealed holes or boundary | Add positive seal patch across boundary; check winding order (`CCW`) |
| `Coplanar face intersection` | Two cut faces share identical coordinate plane | Apply $+0.02\text{ mm}$ micro-offset or jitter before subtraction |
| `Inverted normals / degenerate shell` | Clockwise (CW) polygon winding in 2D sketch | Enforce CCW winding: `shapely.geometry.polygon.orient(poly, sign=1.0)` |
| `Command timed out (> 60s)` | Mesh polygon count too high for exact CSG | Decimate mesh to $\le 100\text{k}$ triangles before cavity decomposition |
| `[CollabBridge Client] ... (Connection Refused)` *(exit 2)* | Viewer/bridge daemon is not running on the target port or was started with `--no-bridge` | Launch `cad` viewer, check active port in `cad.config.json`, or pass `--port <P>` |
| `{"error": "No active model"}` / `{"error": "No model active"}` *(HTTP 404)* | No scene is currently loaded, or the previous scene crashed during build | Run `cad-bridge last-error` to diagnose, then reload or push a valid scene |
| `{"error": "Object '...' not found"}` / `Missing '...' parameter` *(HTTP 404 / 400)* | Target name does not exist in scene tree, or required payload/flag is missing/malformed | Query `cad-bridge tree --json` / `cad-bridge scenes` and fix the argument or JSON body |
| `[CollabBridge CLI] Skipping conflicting argument ...` *(stderr)* | Incompatible CLI flag registration conflict across bridge commands (non-fatal; flag skipped) | Avoid the skipped flag (use an alternative alias, positional arg, or direct REST endpoint), and upgrade `sanchousf-ai-toolkit-cad` or report the conflict |
| `cad-bridge last-error` reports `Error loading in-memory scene` / `Error executing action` | Async failure in pushed scene code or queued viewer action | Fix the reported Python/geometry exception and re-push via `push-code` |
