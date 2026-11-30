---
name: cad-mesh-surgery
description: >-
  External sidecar toolkit for headless mesh healing, topological defect repair, floating sliver pruning, micro-buffering coincident faces, cavity extraction, and watertight hole filling outside closed-source or blackbox CAD engines. Activate whenever working with broken, non-manifold, degenerate, or hollow STL/OBJ/3MF files where the CAD kernel fails at CSG booleans or produces internal artifacts.
license: MIT
metadata:
  version: v1
---

# Mesh Surgery & Sidecar Pre/Post-Processor Skill

When working with a closed-source or blackbox CAD engine, you cannot modify the internal boolean solver or geometric kernel. If a boolean union creates degenerate coplanar seams, or if an import has non-manifold geometry, you must use **sidecar mesh surgery** before passing geometry into the CAD engine, or after exporting from it.

---

## Prerequisites & Installation

Before running `cad` CLI tools or the bundled `scripts/repair_mesh.py` sidecar, verify the toolkit is installed:

```bash
cad --version
```

If `cad` is not found (for example, when this skill was installed standalone via `npx skills add sanchousf/ai-toolkit`), install `sanchousf-ai-toolkit-cad` (which bundles `trimesh`, `manifold3d`, `shapely`, `numpy`, and `scipy`):

```bash
pip install sanchousf-ai-toolkit-cad
# Upgrade an existing installation if a command or flag is missing:
pip install -U sanchousf-ai-toolkit-cad
# (or if managed via ai-toolkit: ai-toolkit update)
```

---

## 🛠 Core Capabilities

1. **Pre-Boolean Micro-Buffering**: Dilating mating tools by +0.02 mm to prevent zero-tolerance coincident face failures.
2. **Post-Boolean Debris Pruning**: Isolating disconnected topological shells and pruning sub-millimeter sliver debris.
3. **Cavity Extraction & Plug Synthesis**: Converting hollow pockets into solid plugs without relying on internal CAD features.
4. **Non-Manifold Boundary Stitching**: Fixing duplicate vertices, self-intersections, and unclosed boundary holes.

---

## 🚀 Bundled Tool: `repair_mesh.py`

This skill includes an automated Python repair script in `scripts/repair_mesh.py`:

```powershell
python scripts/repair_mesh.py --input model.stl --output cleaned.stl [options]
```

### Options:
* `--prune-debris`: Decomposes mesh into connected shells and discards fragments smaller than `--min-volume` (default: 1.0 mm³).
* `--fill-cavity`: Automatically finds underside void cavities and seals them solid.
* `--extract-plug`: Generates and exports only the plug mating solid.
* `--close-holes`: Caps flat planar boundary holes at the base bed.
* `--micro-buffer <mm>`: Dilates or contracts mesh by a small offset to resolve zero-tolerance coplanar seams.
* `--json`: Outputs machine-readable diagnostic telemetry.

---

## 📋 Typical Workflows

### 1. Cleaning Internal Floating Triangles & Boolean Slivers
```python
import trimesh
import numpy as np

# Load raw output from blackbox CAD tool
mesh = trimesh.load("blackbox_output.stl")

# 1. Split into disconnected bodies
components = mesh.split(only_watertight=False)

# 2. Filter out debris smaller than 1.0 mm³ or 0.1% of max body volume
max_vol = max(c.volume for c in components if c.is_watertight) if any(c.is_watertight for c in components) else 1000.0
clean_parts = [
    c for c in components
    if c.is_watertight and c.volume >= max(1.0, max_vol * 0.001)
]

# 3. Recombine clean components
if clean_parts:
    final_mesh = trimesh.util.concatenate(clean_parts)
    final_mesh.export("cleaned_output.stl")
```

### 2. Pre-Buffering Mating Tools for Blackbox CSG Union
When a blackbox CAD tool produces internal walls or fails during `union(A, B)` because face A and face B lie on the exact same plane:
```python
# Expansion to force a penetrating intersection
mating_tool = trimesh.load("mating_plug.stl")
mating_tool.vertices += mating_tool.vertex_normals * 0.05
mating_tool.export("buffered_plug.stl")

# Now feed buffered_plug.stl to the blackbox CAD tool for union!
```

### 3. Multi-Cavity Detection & Plug Synthesis
```python
from cad.core.analysis.topology import detect_cavities

# Detect internal enclosed hollow spaces
cavities = detect_cavities(mesh, axis="Z", step=0.5, min_volume=20.0)
for cav in cavities:
    print(f"Cavity #{cav.index}: volume = {cav.volume:.1f} mm³, bounds = {cav.bounds}")
    # Export individual plug mesh
    cav.part.export(f"cavity_plug_{cav.index}.stl")
```
