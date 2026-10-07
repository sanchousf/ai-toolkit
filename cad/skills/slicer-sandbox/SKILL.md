---
name: slicer-sandbox
description: >-
  Slicer-grade printability validation and toolpath auditing skill. Headlessly slices 3D models or evaluates layer geometry to detect trapped interior cavities, zero-thickness walls, internal perimeters, overhang violations, and infill integrity before physical manufacturing.
license: MIT
metadata:
  version: v1
---

# Slicer Sandbox & Printability Auditor Skill

When preparing 3D models for physical FDM/SLA 3D printing from a blackbox CAD engine, geometric meshes may contain defects that normal CAD viewers ignore but slicers choke on:
- **Zero-thickness internal walls**: Caused by coincident CSG union remnants. The slicer will generate redundant toolpath perimeters inside the solid infill.
- **Trapped air cavities**: Internal hollow pockets that cannot drain resin (SLA) or cause weak points (FDM).
- **Steep overhang islands**: Unprintable disconnected floating geometry.

This skill audits layer-by-layer slice geometries to ensure the model behaves like a true solid part in real manufacturing slicers (Bambu Studio, PrusaSlicer, OrcaSlicer, Cura).

---

## 🛠 Core Verification Rules

1. **Internal Perimeters Check**:
   - In a solid part, each slice contour should consist of **one or more outer boundaries and zero interior holes** (unless deliberate functional through-holes were designed).
   - If an interior hole loop is found within a region that was supposed to be filled, the plug or boolean failed.

2. **Overhang Angle Rule**:
   - Faces with normal pointing downwards more than $45^\circ$ from horizontal require support unless bridged across small distances ($< 5\text{ mm}$).

3. **Bed Contact Adhesion**:
   - At $Z = 0$, verify that the base contact footprint area is sufficiently large (typically $> 50\text{ mm}^2$) to adhere to the print bed without warping.

---

## 🚀 Bundled Tool: `audit_printability.py`

```powershell
python scripts/audit_printability.py --input model.stl [options]
```

### Options:
* `--layer-height <mm>`: Layer slice increment (default: `0.2` mm).
* `--detect-internal-walls`: Scans all layers for redundant inner perimeter boundaries.
* `--max-overhang <deg>`: Maximum self-supporting overhang angle (default: `45.0`°).
* `--json`: Output structured printability report.

---

## 📋 Python Slicing Verification Example

```python
import trimesh
import numpy as np

mesh = trimesh.load("hornet_base.stl")
layer_height = 0.2
z_levels = np.arange(mesh.bounds[0][2] + 0.1, mesh.bounds[1][2], layer_height)

defective_layers = []
for z in z_levels:
    sec = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
    if sec is not None:
        planar, _ = sec.to_planar()
        for poly in planar.polygons_full:
            if len(poly.interiors) > 0:
                defective_layers.append((z, len(poly.interiors)))

if defective_layers:
    print(f"⚠️ Internal hollow walls found across {len(defective_layers)} layers!")
else:
    print("✅ Model is 100% solid through all sliced layers.")
```
