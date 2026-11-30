---
name: cad-slicer-sandbox
description: >-
  Slicer-grade printability validation, cross-section slicing, and blackbox toolpath auditing skill. Headlessly slices 3D models or evaluates layer geometry to detect trapped interior cavities, zero-thickness walls, internal perimeters, overhang violations, and infill integrity. Operates either via native CAD commands or as a completely blackbox external sidecar (using Trimesh, Shapely, or Manifold3D) without needing CAD source code.
license: MIT
metadata:
  version: v2
---

# Slicer Sandbox & Printability Auditor Skill

When preparing 3D models for physical FDM/SLA 3D printing from a **blackbox CAD engine or closed binary**, geometry meshes can contain defects that 3D renderers gloss over but slicers choke on:
- **Zero-thickness internal walls**: Caused by unmerged or coincident CSG remnants. The slicer generates redundant toolpath perimeters inside the solid infill.
- **Trapped air cavities & leak holes**: Internal hollow pockets that fail to fill because boundary orifices leak into external features (like mounting sockets).
- **Steep overhang islands & depressions**: Overhangs and socket floor carvings created by aggressive negative cutters.

This skill provides **two operational tiers**:
1. **Blackbox CLI & IPC Mode**: Control the CAD engine via CLI flags (`cad-check --cavities`, `cad-save --solidify`, `cad-bridge section`) without touching engine source code.
2. **External Sidecar Mode**: Run standalone headless Python slicing pipelines directly on any `.stl`, `.obj`, or `.3mf` file using Trimesh and Shapely to audit cross-sections, verify solidification, detect voids, and inspect layer contours.

---

## Prerequisites & Installation

Before running `cad-check`, `cad-save`, `cad-bridge`, or the bundled `scripts/audit_printability.py` sidecar, verify the toolkit is installed:

```bash
cad --version
```

If `cad` is not found (for example, when this skill was installed standalone via `npx skills add sanchousf/ai-toolkit`), install `sanchousf-ai-toolkit-cad` (which bundles `trimesh`, `shapely`, `manifold3d`, `numpy`, and `scipy`):

```bash
pip install sanchousf-ai-toolkit-cad
# Upgrade an existing installation if a command or flag is missing:
pip install -U sanchousf-ai-toolkit-cad
# (or if managed via ai-toolkit: ai-toolkit update)
```

---

## 🛠 Tier 1: Blackbox CAD Engine Interaction

When the CAD tool is treated as a compiled binary or external daemon:

### 1. Solidification & Cavity Export via CLI
```powershell
# Check for cavities and hollow voids headlessly
cad-check model.py --cavities --json

# Export fully solidified model (automatically plugs internal cavities)
cad-save -s my_scene -o output/solid_model.stl --solidify

# Solidify with custom bounds, custom step, and targeted hole seals (no auto-cap)
cad-save -d "scenes" -s hornet_base -o output/solid.stl --solidify --no-auto-cap --cavity-max-z 16.0 --cavity-step 0.4
```

### 2. Live Cross-Section Slicing via IPC Bridge (`cad-bridge`)
Inspect internal layers and verify void filling in a running CAD viewer:
```powershell
# Move clipping plane through Z axis to inspect cavity fill
cad-bridge section Z 10.0
cad-bridge section Z 16.5 --flip

# Toggle slicing on/off
cad-bridge section off
```

---

## 🔬 Tier 2: Pure Blackbox Python Slicing & Verification

If the CAD engine has **zero accessible source code**, you can inspect, slice, and audit any exported or intermediate mesh file using this standalone Python methodology.

### 1. Layer-by-Layer Cross-Section Audit (Void & Internal Perimeter Detection)
Every solid slice should contain **outer boundaries with zero interior hole loops** (unless functional through-holes were designed):

```python
import trimesh
import numpy as np

def audit_solid_fill(mesh_path: str, z_min: float = None, z_max: float = None, step: float = 0.2):
    mesh = trimesh.load(mesh_path, force="mesh")
    bounds = mesh.bounds
    z_start = bounds[0][2] + 0.1 if z_min is None else z_min
    z_end = bounds[1][2] - 0.1 if z_max is None else z_max
    
    z_levels = np.arange(z_start, z_end, step)
    leaks_found = []
    
    for z in z_levels:
        sec = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
        if sec is None:
            continue
        planar, _ = sec.to_planar()
        for poly in planar.polygons_full:
            if len(poly.interiors) > 0:
                leaks_found.append((round(z, 3), len(poly.interiors), poly.area))
                
    if leaks_found:
        print(f"⚠️ Trapped voids or hollow walls detected on {len(leaks_found)} layers!")
        for z, holes, area in leaks_found[:5]:
            print(f"   Layer Z = {z} mm: {holes} interior hole(s), boundary area = {area:.2f} mm²")
    else:
        print("✅ 100% Solid: No internal void perimeters found across any sliced layer.")

# Run audit
audit_solid_fill("output/hornet_base_solid.stl", z_min=1.0, z_max=16.0)
```

---

## 🧩 Blackbox Plug Extraction & Hole Sealing Guide

When a hollow model has holes connecting an internal void to external features (e.g., foot sockets):

```
       [ External Socket ]         Z = 16.58 mm (Socket Floor)
              |  |
     =====================         Z = 16.00 mm - 16.60 mm: Feet_Seal patch closes leak
              |  |
     ---------------------         Z = 16.00 mm: Cavity ceiling cutoff
     |                   |
     |   Internal Void   |         Z = 0.50 mm -> 16.00 mm: Plug fills void
     |   (To Solidify)   |
     =====================         Z = 0.00 mm -> 0.50 mm: Bottom_Seal closes bottom opening
```

### The 4-Step Blackbox Workflow:
1. **Seal Ingress & Egress Boundaries**:
   - Create precision geometric patches (`Bottom_Seal` cylinder, `Feet_Seal` extruded polygon) that overlap the opening boundaries.
   - Use `orient(poly, sign=1.0)` to ensure normal consistency.
   - Match vertical height strictly to the hole region so patches do not intrude into functional spaces.
2. **Execute Solidification**:
   - `SolidifyOp` / `detect_hollow_spaces`: With holes sealed and `--no-auto-cap`, the engine identifies the sealed void volume.
3. **Subtract Negative Cutters**:
   - If a seal patch slightly protrudes into an open socket, apply a `DifferenceOp` / `negative cutter` starting strictly at the floor reference ($Z = 16.58\text{ mm}$) with a small wall margin ($\approx 0.35\text{ mm}$).
4. **Audit via Slicer Tool**:
   - Run `audit_printability.py` to confirm zero interior holes and 100% watertightness.

---

## 🚀 Bundled Tool: `audit_printability.py`

```powershell
python scripts/audit_printability.py --input model.stl [options]
```

### Options:
* `--layer-height <mm>`: Layer slice increment (default: `0.2` mm).
* `--detect-internal-walls`: Scans all layers for redundant inner perimeter boundaries.
* `--max-overhang <deg>`: Maximum self-supporting overhang angle (default: `45.0`°).
* `--slice-z <mm>`: Inspect a specific layer cross-section in detail (reports perimeter and interior hole count).
* `--export-svg <path>`: Export cross-section layer contours to SVG for 2D visual inspection.
* `--json`: Output structured printability report.
