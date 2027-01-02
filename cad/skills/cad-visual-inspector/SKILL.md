---
name: cad-visual-inspector
description: >-
  Automated visual quality auditor for 3D CAD models. Generates headless multi-view orthographic renders, cross-section clipping planes, and contour slices to detect hidden internal walls, trapped voids, coplanar artifacts, and stray geometry without requiring human GUI supervision.
license: MIT
metadata:
  version: v1
---

# Visual CAD Inspector & Cross-Section Auditor Skill

When a CAD engine is a blackbox, it rarely reports whether an internal cavity is properly filled or if redundant double walls were generated inside a solid. This skill provides **autonomous visual inspection**: headlessly rendering cross-sections and multi-angle orthographic projections, enabling agents to inspect the interior of a part without human GUI interaction.

---

## Prerequisites & Installation

Before running `cad-save`, `cad-bridge`, or the bundled `scripts/inspect_visuals.py` sidecar, verify the toolkit is installed:

```bash
cad --version
```

If `cad` is not found (for example, when this skill was installed standalone via `npx skills add sanchousf/ai-toolkit`), install `sanchousf-ai-toolkit-cad` (which bundles `trimesh`, `shapely`, `matplotlib`, `pillow`, and `numpy`):

```bash
pip install sanchousf-ai-toolkit-cad
# Upgrade an existing installation if a command or flag is missing:
pip install -U sanchousf-ai-toolkit-cad
# (or if managed via ai-toolkit: ai-toolkit update)
```

---

## 🛠 Core Inspection Protocols

### 1. Cross-Section Planar Slicing
To verify that an interior cavity has been plugged solid:
- Cut cross-sections along the principal axis (usually $Z$ for 3D printing base models) at $25\%$, $50\%$, and $75\%$ height.
- Inspect the resulting 2D cut face:
  - **Clean solid**: Single uninterrupted hatch/perimeter with no interior void boundaries.
  - **Defective / Hollow**: Internal secondary boundary loops or trapped air pockets.

### 2. Multi-View Orthographic Projections
- Render 4 standard views: **Isometric**, **Front ($+Y$)**, **Side ($+X$)**, and **Top ($+Z$)**.
- Enable wireframe or edge overlay to spot coincident coplanar face flickering or non-manifold edges.

---

## 🚀 Bundled Tool: `inspect_visuals.py`

```powershell
python scripts/inspect_visuals.py --input model.stl --output-dir ./renders [options]
```

### Options:
* `--views iso,front,side,top`: Render standard orthographic view images.
* `--section-axis <X|Y|Z>`: Specify cross-section slicing axis.
* `--section-offsets <comma-separated mm>`: Slicing offsets (e.g. `2.0,5.0,10.0`).
* `--wireframe`: Render wireframe mesh lines on top of shaded faces.
* `--resolution <WxH>`: Image dimensions (default: `800x600`).
* `--json`: Print JSON report with rendered file paths and bounding box dimensions.

### Native Multi-View, X-Ray Bone & Anatomy Commands:
* Multi-view contact sheet + X-ray bones + parameter override:
  `cad save -s my_scene.py -i check.png --views front,side,iso --xray-bones --bone-labels --param bend=45`
* Focused multi-view screenshot from running viewer:
  `cad-bridge screenshot hand_check.png front,side --xray-bones --focus Hand_L`
* Sweep cross-sections for loop transitions, pinches & islands:
  `cad-bridge scan-sections Z 24 --json`
* Project a surface point onto its enclosing cross-section centroid:
  `cad-bridge slice-center 15.0,-2.0,110.0 Z --json`
* Launch viewer with active slice: `cad -s model.py --slice --slice-axis X --slice-offset 0.0`
* Control running viewer via bridge: `cad-bridge section Z 5.0` or `cad-bridge section X 0.0 --flip`

### Native SDF Field Inspection & Visual Audits (`cad-bridge sdf` / MCP `cad_bridge_sdf`):
* Render a 2D SDF heatmap + iso-contours with Hessian local minima markers (slicing cap renders in black with hardware polygon offset to avoid Z-fighting):
  `cad-bridge sdf screenshot sdf_slice.png --sdf-mode 2d_slice --slice-axis Z --slice-offset 0.0 --hessian --view iso`
* Render 3D SDF heatmaps, streamlines, or isosurfaces:
  `cad-bridge sdf screenshot sdf_flow.png --sdf-mode streamlines --hide-mesh --stride 2.5 --view iso`
* Probe exact SDF distance, gradient, Laplacian, and Hessian curvature (`sphere`/`cylinder`/`plane`/`saddle`) at specific points:
  `cad-bridge sdf probe "0,0,10;15,0,10" --json`
* Extract interior medial minima, trapped cavity local maxima, saddles, and gradient flow trajectories:
  `cad-bridge sdf extrema --sdf-res 32 --json` and `cad-bridge sdf flows --direction descent --json`

---

## 📋 Python Inspection Example

```python
from pathlib import Path
import trimesh

mesh = trimesh.load("plugged_part.stl")

# 1. Take a 2D cross-section planar slice at Z=5.0 mm
slice_2d = mesh.section(plane_origin=[0, 0, 5.0], plane_normal=[0, 0, 1.0])

if slice_2d is None:
    print("Section is empty at this height.")
else:
    # 2. Check if the cross-section has internal holes
    planar_polygon, _ = slice_2d.to_planar()
    polygons = planar_polygon.polygons_full
    total_interiors = sum(len(p.interiors) for p in polygons)
    if total_interiors > 0:
        print(f"⚠️ Internal voids detected: {total_interiors} interior cavity loops found!")
    else:
        print("✅ Cross-section is 100% solid.")
```
