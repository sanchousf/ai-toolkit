---
name: cad-tool
description: >-
  Expert guide for using the AI-Toolkit 3D CAD modeling engine, parametric scene authoring, CSG booleans, 2D sketch-to-extrusion pipelines, procedural synthesis, and CLI commands (cad-view, cad-save, cad-bridge). Activate this skill whenever the user asks to create 3D models, write CAD scenes, generate 3D assets (STL, OBJ, GLB, DXF, SVG), perform mesh decimation/analysis, or launch/control the interactive CAD viewer.
license: MIT
metadata:
  version: v1
---

# CAD Modeling & Scene Authoring Skill (`ai-toolkit`)

This skill teaches agents how to design 3D parts, write parametric scenes, perform exact boolean operations, analyze meshes for 3D printing, and use the CLI tools (`cad-view`, `cad-save`, `cad-bridge`) provided by `sanchousf-ai-toolkit-cad` / `sanchousf-ai-toolkit`.

---

## 🚀 Quick Reference: Core Capabilities

| Capability | Primary Class / Function | Module |
| :--- | :--- | :--- |
| **Standard 3D Primitives** | `BoxModel`, `CylinderModel`, `SphereModel`, `ConeModel`, `TorusModel`, `WedgeModel`, `RegularPrismModel`, `TextModel` | `cad.scene` or `cad.core.primitives` |
| **2D Sketching** | `Sketch2D` (`rectangle`, `circle`, `polygon`, `fillet`, `chamfer`, `offset`, booleans) | `cad.scene` or `cad.core.modeling.sketch` |
| **3D Modeling Operations** | `ExtrusionModel`, `RevolveModel`, `SweepModel`, `LoftModel` | `cad.scene` or `cad.core.modeling.operations` |
| **Solid Modifiers & Patterns** | `linear_pattern`, `circular_pattern`, `mirror_object`, `align_objects` | `cad.scene` or `cad.core.modeling.modifiers` |
| **Exact Manifold Booleans** | `obj.union(other)`, `obj.difference(other)`, `obj.intersection(other)` | `MeshObject` (via `manifold3d`) |
| **Assemblies & Constraints** | `CADAssembly`, `CADPart`, mate constraints | `cad.scene` or `cad.core.modeling.assembly` |
| **Procedural SDF Meshing** | `SDFModel`, `SDFGroup`, `SDFOps`, `SDFMesher` | `cad.scene` or `cad.core.sdf` |
| **File Export** | `CADExporter.export(model, path, format="stl"\|"obj"\|"glb"...)` | `cad.core.io.exporter` |
| **Mesh Simplification** | `MeshSimplifier` (PyVista VTK & Custom fallback) | `cad.core.modeling.remesh` |
| **Printability Inspection** | `PrintabilityAnalyzer.analyze(mesh, max_overhang=45.0)` | `cad.core.analysis.printability` |

---

## 🛠️ CLI Tools Cheat Sheet

### 1. Interactive Viewer (`cad` or `cad-view`)
Launch interactive Dear PyGui 3D CAD viewer:
```bash
# Launch default viewer scanning current directory for scenes
cad

# Launch specific scene file
cad -f path/to/my_scene.py

# Launch directory with auto-refresh
cad -d path/to/scenes/

# Force rendering mode (use --cpu for PRoot/Termux/software rendering without GPU)
cad --opengl
cad --cpu
```

### 2. Dedicated Headless Validator (`cad check` or `cad-check`)
Verify scenes headlessly without opening any GUI window:
```bash
# Validate single scene file with machine-readable JSON output
cad check scenes/gsp03s.py --json

# Validate all scenes in workspace with strict watertight/bed check
cad check --all --strict

# Test parameter overrides headlessly
cad check scenes/parametric_demo.py --param "plate_length=120" --json
```

### 3. Headless Exporter (`cad-save`)
Generate 3D files headlessly from scenes without opening any GUI window:
```bash
# List all scenes as JSON
cad-save -l --json

# Analyze 3D printability (watertight, manifold, bed fit, support vol) as JSON
cad-save -s gsp03s --analyze-print --json

# Export active scene to binary STL
cad-save -f path/to/my_scene.py -o output/model.stl --json

# Export scene to GLB with high-resolution SDF meshing & progress bar
cad-save -f path/to/my_scene.py -o output/model.glb --sdf-res 128 --progress

# Export with automatic mesh decimation (simplification)
cad-save -f path/to/my_scene.py -o output/model.stl --decimate-ratio 0.5
```

### 4. Collab Bridge (`cad-bridge`)
REST/WebSocket IPC bridge for programmatic control of a running viewer instance:
```bash
cad-bridge status --json
cad-bridge selected --json
cad-bridge --port 8765
```

### 5. Workspace Configuration (`.cadrc` or `cad.config.json`)
Configure workspace defaults in the repository root:
```json
{
  "scenes_dir": "scenes",
  "default_scene": "gsp03s",
  "printer_bed": "bambu",
  "units": "mm"
}
```

---

## 📐 Modeling Recipes & Patterns

### Recipe 1: 2D Sketch to 3D Extrusion with Holes
The most robust approach for mechanical CAD parts:
```python
from cad.scene import Sketch2D, ExtrusionModel, CADExporter

# 1. Base 2D sketch with rounded corners
base_sketch = (
    Sketch2D.rectangle(length=100.0, width=60.0)
    .fillet(radius=5.0)
)

# 2. Mounting holes sketch (subtracted in 2D before extrusion)
hole1 = Sketch2D.circle(radius=4.0, center=(-35.0, -15.0))
hole2 = Sketch2D.circle(radius=4.0, center=(35.0, -15.0))
hole3 = Sketch2D.circle(radius=4.0, center=(-35.0, 15.0))
hole4 = Sketch2D.circle(radius=4.0, center=(35.0, 15.0))

sketch_with_holes = base_sketch.difference(hole1).difference(hole2).difference(hole3).difference(hole4)

# 3. Extrude into solid 3D mesh
part = ExtrusionModel(sketch=sketch_with_holes, height=12.0)

# 4. Save to STL
CADExporter.export(part, "bracket.stl")
```

### Recipe 2: Manifold 3D CSG Booleans
Combine solid 3D models with watertight boolean operations backed by `manifold3d`:
```python
from cad.scene import BoxModel, CylinderModel, OriginMode, CADExporter

# Create main housing body
body = BoxModel(length=50.0, width=50.0, height=30.0, origin_mode=OriginMode.CENTER)

# Create bore hole cylinder along Z axis
cutter = CylinderModel(radius=15.0, height=40.0, origin_mode=OriginMode.CENTER)

# Perform exact boolean subtraction
result = body.difference(cutter)

# Export watertight manifold mesh
CADExporter.export(result, "bored_block.stl")
```

### Recipe 3: Authoring an Interactive Scene for the Viewer
Create a standalone scene script inheriting from `BaseScene` so the user can interactively tune parameters via Dear PyGui sliders:
```python
from __future__ import annotations
from typing import Callable
import dearpygui.dearpygui as dpg
from cad.scene import BaseScene, BoxModel, CylinderModel, OriginMode, MeshObject

class ParametricHousingScene(BaseScene):
    name: str = "Parametric Housing"

    def __init__(self):
        super().__init__()
        self.length = 60.0
        self.width = 40.0
        self.height = 25.0
        self.hole_radius = 8.0
        self.model: MeshObject = self.construct_model()

    def construct_model(self) -> MeshObject:
        body = BoxModel(length=self.length, width=self.width, height=self.height, origin_mode=OriginMode.CENTER)
        hole = CylinderModel(radius=self.hole_radius, height=self.height + 4.0, origin_mode=OriginMode.CENTER)
        return body.difference(hole)

    def get_model(self) -> MeshObject:
        return self.model

    def setup_ui(self, parent_tag: str, on_change_callback: Callable[[], None]) -> None:
        def on_param_change(sender, app_data):
            self.length = dpg.get_value("housing_len")
            self.width = dpg.get_value("housing_width")
            self.height = dpg.get_value("housing_height")
            self.hole_radius = dpg.get_value("housing_radius")
            self.model = self.construct_model()
            on_change_callback()

        dpg.add_text("Housing Parameters", parent=parent_tag)
        dpg.add_slider_float(label="Length", tag="housing_len", default_value=self.length, min_value=20.0, max_value=120.0, callback=on_param_change, parent=parent_tag)
        dpg.add_slider_float(label="Width", tag="housing_width", default_value=self.width, min_value=20.0, max_value=80.0, callback=on_param_change, parent=parent_tag)
        dpg.add_slider_float(label="Height", tag="housing_height", default_value=self.height, min_value=10.0, max_value=50.0, callback=on_param_change, parent=parent_tag)
        dpg.add_slider_float(label="Hole Radius", tag="housing_radius", default_value=self.hole_radius, min_value=2.0, max_value=18.0, callback=on_param_change, parent=parent_tag)
```

---

## 📚 Detailed References

Read the corresponding reference files for exhaustive documentation:
- [API Reference](./references/api_reference.md) — Comprehensive signatures, arguments, and return types for modeling primitives, operations, booleans, modifiers, constraints, and exporters.
- [CLI Reference](./references/cli_reference.md) — Complete manual for `cad`, `cad-view`, `cad-save`, and `cad-bridge`.
- [Scene Authoring Guide](./references/scene_authoring_guide.md) — Standard protocols, Dear PyGui UI architecture, and dynamic rebuild triggers.

---

## 📂 Executable Examples

Refer to runnable scripts in the `examples/` folder:
- [`examples/basic_parametric_bracket.py`](./examples/basic_parametric_bracket.py) — 2D sketch, extrusion, linear pattern, and STL export.
- [`examples/assembly_with_mates.py`](./examples/assembly_with_mates.py) — Multi-part assembly using mate constraints.
- [`examples/interactive_scene_template.py`](./examples/interactive_scene_template.py) — Interactive `BaseScene` template with Dear PyGui parameter sliders.

