# Scene Authoring Guide (`ai-toolkit`)

This guide explains how to write modular, interactive 3D scenes for the `ai-toolkit` CAD viewer.

---

> [!IMPORTANT]
> **Agent Operating Directive**:
> **Unless instructed otherwise you need to do all changes in memory and then ask if you should store latest changes to the file.**
> Prototyping and scene editing should first be evaluated in memory (via `load_scene_from_code`, `cad check --code`, or `cad-bridge push-code`). Once verified, ask the user before writing the scene to disk.

---

## 1. Anatomy of a Scene File

Every scene is a Python module defining a class that inherits from `cad.scene.BaseScene`.

```python
from __future__ import annotations
from typing import Callable, Optional
import numpy as np

# Defensive DPG import for headless environments
try:
    import dearpygui.dearpygui as dpg
except ImportError:
    dpg = None

from cad.scene import (
    BaseScene,
    MeshObject,
    BoxModel,
    CylinderModel,
    Sketch2D,
    ExtrusionModel,
    OriginMode,
)


class MyCustomScene(BaseScene):
    """Human-readable description displayed in the scene selector dropdown."""
    name: str = "My Custom Parametric Part"

    def __init__(self):
        super().__init__()
        # 1. Initialize parametric dimensions
        self.length: float = 80.0
        self.width: float = 40.0
        self.height: float = 20.0
        self.hole_dia: float = 8.0

        # 2. Build initial model
        self.model: MeshObject = self.construct_model()

    def construct_model(self) -> MeshObject:
        """
        Evaluate and return the 3D mesh based on current parameters.
        Must be pure-Python/C-extension logic that executes safely WITHOUT any GUI dependencies.
        """
        # 2D profile with rounded corners
        profile = (
            Sketch2D.rectangle(length=self.length, width=self.width)
            .fillet(radius=4.0)
        )
        base = ExtrusionModel(sketch=profile, height=self.height)

        # Bore hole cutter
        cutter = CylinderModel(
            radius=self.hole_dia / 2.0,
            height=self.height + 4.0,
            origin_mode=OriginMode.CENTER,
        )

        return base.difference(cutter)

    def get_model(self) -> MeshObject:
        """Return the active pre-computed model for the viewport."""
        return self.model

    def setup_ui(self, parent_tag: str, on_change_callback: Callable[[], None]) -> None:
        """
        Populate the control sidebar with Dear PyGui widgets.
        Only called when running in interactive GUI mode.
        """
        if dpg is None:
            return

        # DPG always calls callbacks as (sender, app_data, user_data).
        # Pass the attribute name as user_data= so the callback knows which
        # parameter to update. This also allows cad check --param to work correctly.
        def _on_param_change(sender, app_data, user_data):
            setattr(self, user_data, float(app_data))

            # Reconstruct mesh
            self.model = self.construct_model()

            # Trigger viewport redraw
            on_change_callback()

        dpg.add_text("Part Dimensions", parent=parent_tag)
        dpg.add_slider_float(
            label="Length (mm)",
            tag="param_len",
            default_value=self.length,
            min_value=30.0,
            max_value=150.0,
            callback=_on_param_change,
            user_data="length",
            parent=parent_tag,
        )
        dpg.add_slider_float(
            label="Width (mm)",
            tag="param_width",
            default_value=self.width,
            min_value=20.0,
            max_value=100.0,
            callback=_on_param_change,
            user_data="width",
            parent=parent_tag,
        )
        dpg.add_slider_float(
            label="Height (mm)",
            tag="param_height",
            default_value=self.height,
            min_value=5.0,
            max_value=60.0,
            callback=_on_param_change,
            user_data="height",
            parent=parent_tag,
        )
        dpg.add_slider_float(
            label="Hole Diameter (mm)",
            tag="param_hole",
            default_value=self.hole_dia,
            min_value=2.0,
            max_value=min(self.width, self.length) / 2.0,
            callback=_on_param_change,
            user_data="hole_dia",
            parent=parent_tag,
        )
```

---

## 2. Best Practices for Scene Authors

1. **Keep `construct_model()` Independent of DPG**:
   The `construct_model()` method is called by `cad-save` in headless CLI pipelines where `dearpygui` may not even be active. Never read from `dpg.get_value()` inside `construct_model()`. Store parameters as instance attributes on `self` and update them inside the UI callback.

2. **Use `user_data` dispatch in callbacks — never `dpg.get_value()`**:
   DPG invokes all widget callbacks as `(sender, app_data, user_data)`. Pass the attribute name as `user_data=` when adding the widget, and update the attribute with `setattr(self, user_data, float(app_data))`. Avoid calling `dpg.get_value(tag)` inside callbacks — this pattern breaks when running headlessly through `cad check --param` because the mock context does not maintain shared widget state.

3. **Use Unique Tags for DPG Items**:
   Dear PyGui requires item tags to be unique across the entire application context. Prefix your tag names with your scene identifier (e.g. `param_len` or `bracket_fillet_radius`).

4. **Performance on Slider Drags**:
   - For fast, interactive updates, keep triangle counts modest (< 50,000 faces) during interactive editing.
   - For complex models, construct a lower-resolution preview during dragging, or provide a separate "Recompute" button / "Boolean Fuse" checkbox for heavy operations (like high-resolution Marching Cubes SDFs or large CSG unions).

5. **Report Real Loading Progress for Heavy Scenes**:
   The viewer loads scenes asynchronously with a left-panel spinner and progress bar (indeterminate by default, with no fake percentages). For scenes that take > 0.5 s to build, call `self.report_progress(fraction, stage)` (where `fraction` is `0.0..1.0`, or `None` for stage-only indeterminate updates) inside `__init__()` or `construct_model()`, or call `cad.scene.report_scene_progress(fraction, stage)` from helper functions:
   ```python
   def construct_model(self):
       self.report_progress(0.15, "Building terrain deck...")
       deck = ...
       self.report_progress(0.55, "Detailing cleaved rocks...")
       rocks = ...
       self.report_progress(0.90, "Boolean union & STL cleanup...")
       return ...
   ```

6. **Design Readable Custom UIs That Fit the Properties Panel**:
   The left sidebar defaults to **380 px wide** (resizable via its right-edge splitter down to 220 px, with a horizontal scrollbar at the bottom if content overflows). Follow these layout guidelines so your scene UI looks clean at default width without horizontal scrolling:
   - **Set explicit widget widths (`width=170..190`)** on `add_slider_float`, `add_slider_int`, `add_input_float`, and `add_combo` because Dear PyGui draws `label` to the **right** of the control.
   - **Use concise labels (1–3 words)** like `"Crack Depth"` or `"Rock Count"`; move longer explanations into `with dpg.tooltip(tag): dpg.add_text("...", wrap=260)`.
   - **Wrap descriptive text** using `wrap=340` (or `wrap=0` to wrap to container width) on `dpg.add_text(...)`.
   - **Organize controls into `dpg.collapsing_header` sections** whenever a scene has more than ~6 parameters (`default_open=True` for primary controls, `default_open=False` for advanced settings).
   - **Keep `dpg.group(horizontal=True)` rows compact** (at most 2 buttons of `width=165`, or 2 short checkboxes per row).

7. **Watertight Manifold Meshes**:
   Always verify that booleans produce valid solid geometry. The `manifold3d` CSG engine ensures that combining solid primitives yields clean, 3D-printable meshes.

---

## 3. Programmatic Parameter Control & Headless Testing

All `BaseScene` instances support programmatic parameter updates and dry-run execution without opening a Dear PyGui window:

### `scene.set_param(name, value, trigger_callback=True)`
Updates a parameter attribute or registered UI control, invokes its change callback, and returns the newly reconstructed `MeshObject`:
```python
scene = MyCustomScene()
# Update length to 120mm and recompute
mesh = scene.set_param("length", 120.0)
assert mesh.is_watertight
```

### `scene.get_params()`
Returns a dictionary of all registered UI controls, current values, types, and min/max ranges.

### Headless Mock Testing with `headless_ui`
Use the `headless_ui` context manager to simulate `setup_ui()` and exercise Dear PyGui callbacks headlessly:
```python
from cad.scene import headless_ui

scene = MyCustomScene()
with headless_ui(scene=scene) as mock_dpg:
    # Safely executes setup_ui() with MockDearPyGui context
    scene.setup_ui("test_parent", on_change_callback=lambda: None)

    # Inspect registered controls (keyed by tag)
    controls = mock_dpg.controls
    assert "param_len" in controls

    # Simulate user changing a slider (triggers the callback with user_data)
    mock_dpg.set_value("param_len", 95.0, trigger_callback=True)
    assert scene.length == 95.0
```

---

## 4. Live 60 FPS Viewport Animation (`is_animated = True`)

Scenes that change dynamically over time (oscillating robotic arms, rotating fans, animated animals) can declare `is_animated = True`:

```python
import time
import numpy as np
from cad.scene import BaseScene, BoxModel, CylinderModel, ObjectGroup, OriginMode

class PendulumScene(BaseScene):
    name = "Animated Pendulum"
    is_animated = True  # Activates continuous 60 FPS evaluation in the viewer

    def __init__(self):
        super().__init__()
        self.pivot = SphereModel(radius=4.0, origin_mode=OriginMode.CENTER)
        self.rod = CylinderModel(radius=1.5, height=40.0, origin_mode=OriginMode.CENTER)
        self.bob = SphereModel(radius=8.0, origin_mode=OriginMode.CENTER)
        self.bob.translate([0, 0, -20.0])
        # Always initialize ObjectGroup with (name, objects_list)
        self.arm_assembly = ObjectGroup("Arm", [self.rod, self.bob])
        self.model = ObjectGroup("Pendulum", [self.pivot, self.arm_assembly])

    def construct_model(self):
        t = time.perf_counter()
        angle = np.sin(t * 3.5) * 35.0  # Oscillate +/- 35 degrees
        self.arm_assembly.rotate_y(angle)
        return self.model

    # In animated scenes (is_animated = True), re-evaluating each frame is intended:
    def get_model(self):
        return self.construct_model()
```

### Animation Execution Mechanics
1. **Frame Loop**: When `is_animated` is `True`, the Dear PyGui render loop calls `get_model()` every frame (~60 FPS) without requiring user slider input.
2. **GPU VBO Invalidation**: The OpenGL renderer invalidates and updates GPU vertex buffer objects (`reload_geometry=True`), guaranteeing that translated or rotated vertices appear immediately on screen.
3. **Compound Object Groups**: When transforming sub-parts of an `ObjectGroup`, ensure you return the group from `construct_model()`.

---

## 5. In-Memory Scene Authoring & Zero-Disk Workflows

Scenes do not need to exist as `.py` files on disk. You can create, evaluate, export, and animate scenes entirely in memory:

### 1. In-Memory Validator
```bash
cad check --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" --json
```

### 2. In-Memory Exporter
```bash
cad save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" -o box.stl
```

### 3. Piped Stdin Execution
```bash
cat my_script.py | cad save --code - -o output/piped.stl --merge
```

### 4. Live Bridge Injection & Multi-Scene Management
When the CAD viewer is running:
```bash
# Create a fresh isolated in-memory scene tab (preserves existing open files)
cad-bridge new-scene "Fox Model"

# Push in-memory scene code directly into the active scene tab
cat fox.py | cad-bridge push-code - in_memory_fox

# Switch between on-disk and in-memory scenes at will
cad-bridge scene "in_memory_fox"
cad-bridge scene "parametric_demo"

# Read back active scene's Python source code
cad-bridge code
```
In the viewer GUI, in-memory scenes appear in the scene dropdown tagged as `[Memory] SceneName` and can be switched back and forth seamlessly.

---

### 5. Incorporating External 3D Files into Scenes (`FileModel`)
Scenes can directly incorporate external CAD assets (STL, OBJ, 3MF, PLY, GLB, GLTF, BLEND, or other Python scenes):

```python
from cad.scene import CadScene, FileModel, BoxModel, CylinderModel, ObjectGroup

class AssembledEnclosureScene(CadScene):
    name = "Enclosure with Imported PCB"

    def __init__(self):
        super().__init__()
        # 1. Load external 3D model (relative path resolves from script dir or workspace root)
        # Multi-object files (like 3MF or GLB) load as a FileGroupModel preserving all parts.
        self.pcb = FileModel("assets/pcb.3mf", position=(0.0, 0.0, 5.0))
        
        # 2. Add procedural enclosure base
        self.housing = BoxModel(120.0, 90.0, 25.0)
        
        # 3. Cut mounting holes with parametric cylinder
        standoff_cutter = CylinderModel(radius=2.5, height=30.0).translate(x=45, y=30)
        self.housing = self.housing.difference(standoff_cutter)

        # 4. Group all entities
        self.root = ObjectGroup("Assembly", objects=[self.housing, self.pcb])

    def construct_model(self):
        return self.root
```

#### Key Rules for File Models:
- **Automatic Grouping**: If the file contains multiple objects (e.g. 3MF files with multiple parts), `FileModel` returns a `FileGroupModel` with all child meshes in `.children`.
- **Exact SDF Support**: External meshes support exact Euclidean signed distance calculation (`.signed_distance()`), watertight sign detection (negative inside), and CSG boolean combinations.
- **Both `CadScene` and `BaseScene`**: Either name can be imported from `cad.scene`.
- **Model Caching & `get_model()`**: `BaseScene.get_model()` automatically caches and returns `self.model`. Always set `self.model = self.construct_model()` in `__init__` (after `super().__init__()`) and avoid overriding `get_model()` with `return self.construct_model()`. If `self.model` is unset or `get_model()` bypasses it, the viewport falls back to running `construct_model()` on every frame (1–3 FPS for procedural/CSG scenes). `get_model()` can be overridden if necessary, but in this case caching the model must be done manually.

---

## 6. Multi-Part Assembly, Hole Sealing, Cutter Trimming & Solidify Patterns

When authoring complex print-prep scenes (such as sealing hollow bases while keeping mounting sockets functional and clean), structure the scene with configurable visual modes so users can inspect, solidify, or extract plugs with a single dropdown, combined with a negative cutter to trim any seal protrusions flush with socket floors:

```python
from cad.scene import (
    BaseScene,
    FileModel,
    CylinderModel,
    ExtrusionModel,
    CADPart,
    SDFGroup,
    ObjectGroup,
    UnionOp,
    SolidifyOp,
    PlugOp,
    DifferenceOp,
    Axis,
)
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

class MultiPartSolidifyScene(BaseScene):
    name = "Multi-Part Solidify Demo"

    def __init__(self):
        super().__init__()
        self.mode = "Solidified Base (SDF Solidify)"  # "Inspection", "Solidified", "Cavity Plug Only", "Multi-Part"

        # 1. Base mesh
        self.base = FileModel("housing.stl")

        # 2. Flush bottom seal
        self.bottom_seal = CylinderModel(radius=78.0, height=0.5).translate(374.0, 110.0, 0.0)
        self.bottom_seal.name = "Bottom_Seal"

        # 3. Custom perimeter patch sealing internal connection leak holes
        # Height is calibrated to stop flush with socket floor (Z=16.0 to 16.71)
        hole_poly = orient(Polygon([(348, 102), (354, 102), (354, 114), (348, 114)]).buffer(2.0), sign=1.0)
        raw_patch = ExtrusionModel(sketch=hole_poly, height=0.71).translate(z=16.0)
        self.feet_seal = CADPart(raw_patch.vertices, raw_patch.faces, name="Feet_Seal")

        # 4. Negative cutter: Starts at socket floor (Z=16.58) and extends slightly outside socket walls
        cutter_poly = orient(Polygon([(348, 102), (354, 102), (354, 114), (348, 114)]).buffer(0.35), sign=1.0)
        raw_cutter = ExtrusionModel(sketch=cutter_poly, height=1.0).translate(z=16.58)
        self.feet_cutter = CADPart(raw_cutter.vertices, raw_cutter.faces, name="Feet_Cutter")

        self.model = self.construct_model()

    def construct_model(self):
        base, bottom_seal, feet_seal, cutter = self.base, self.bottom_seal, self.feet_seal, self.feet_cutter
        components = [base, bottom_seal, feet_seal]

        if self.mode == "Multi-Part Inspection (Base + Plug)":
            # Transparent / distinct parts to inspect alignment in viewer
            plug_raw = SDFGroup("Plug_Raw", objects=components, op=UnionOp() + PlugOp(axis=Axis.Z, max_z=16.0, auto_cap=False))
            clean_plug = SDFGroup("Plug_Clean", objects=[plug_raw, cutter], op=DifferenceOp())
            return ObjectGroup("Inspection_Assembly", objects=[base, bottom_seal, feet_seal, clean_plug])
            
        elif self.mode == "Cavity Plug Only (SDF Cavities)":
            # Extract cavity plug and trim flush with socket floor
            plug_raw = SDFGroup("Plug_Raw", objects=components, op=UnionOp() + PlugOp(axis=Axis.Z, max_z=16.0, auto_cap=False))
            return SDFGroup("Cavity_Plug", objects=[plug_raw, cutter], op=DifferenceOp())
            
        else: # "Solidified Base (SDF Solidify)"
            # Solidify cavity then trim any bumps flush with socket floor via DifferenceOp
            solid_raw = SDFGroup("Solid_Raw", objects=components, op=UnionOp() + SolidifyOp(axis=Axis.Z, max_z=16.0, auto_cap=False))
            return SDFGroup("Solidified_Base", objects=[solid_raw, cutter], op=DifferenceOp())
```

### 7. Blackbox Model Verification with Slicing Tools
Even if the CAD tool is treated as a black box without source code, verify printability and solid filling using `audit_printability.py`:
```powershell
python skills/cad-slicer-sandbox/scripts/audit_printability.py --input output/solid_base.stl --slice-z 16.5 --export-svg section_16_5.svg
```
- If `interior_hole_loops == 0`, the cavity is 100% filled and the slice is fully solid.
- If holes are detected, inspect the SVG or slice layers to adjust the hole seal buffer and height.

---

## 8. Multi-Scene Projects, Primitives, Local Origins & Assembly Optimization

When building multi-part parametric projects:

1. **Project Structure & Initialization**:
   - Place each standalone part scene and the assembled scene in `scenes/*.py`.
   - Run `cad init [dir] --json` so `cad.config.json` / `.cadrc` are created and the viewer discovers all scenes automatically.
   - Use `cad-bridge push-code - <scene_name>` to hot-reload scenes into an already-running viewer without restarting it.

2. **Primitives + Named `SDFGroup` / `ObjectGroup` Hierarchy**:
   - Prefer composing parts from 3D primitives (`BoxModel`, `CylinderModel`, `ConeModel`, `SphereModel`, `TorusModel`) via `SDFGroup(name=..., objects=[...], op=UnionOp() | DifferenceOp())`.
   - Group assembled parts with `ObjectGroup(name=..., objects=[...])` using clear, descriptive names for every part and sub-assembly.
   - Note: `name` is the **first** positional parameter of both `ObjectGroup` and `CADPart` (`CADPart(name="Part", vertices=v, faces=f)`).

3. **Local Origin & View Switching (Assembled vs. Slicer View)**:
   - Construct each part at its own local origin `(0, 0, 0)` (centered in XY, `Z = 0` at bottom).
   - Position parts in the assembly or on a flat `Z = 0` print bed (slicer view) purely through `.translate(...)` and `.rotate_*()` transforms.

4. **Caching & Performance**:
   - Materialize and cache each part's `CADPart` keyed by geometry-affecting parameters so toggling view-only checkboxes (e.g. `slicer_view`) or cloning repeated parts (`pot_proto.copy().translate(...)`) avoids re-running CSG booleans.
   - Add `CADExporter.export(part, path, file_format="stl" | "3mf")` callbacks to UI buttons when per-part export is needed.




