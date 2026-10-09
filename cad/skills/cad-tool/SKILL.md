---
name: cad-tool
description: >-
  Expert guide for using the AI-Toolkit 3D CAD modeling engine, parametric scene authoring, CSG booleans, 2D sketch-to-extrusion pipelines, procedural synthesis, and CLI commands (cad-view, cad-save, cad-bridge, cad-check). Activate this skill whenever the user asks to create 3D models, write CAD scenes, generate 3D assets (STL, OBJ, GLB, 3MF, DXF, SVG), perform mesh decimation/analysis, or launch/control the interactive CAD viewer. CRITICAL DIRECTIVE: Unless instructed otherwise, you must do all changes in memory and then ask if you should store latest changes to the file.
license: MIT
metadata:
  version: v2
---

# CAD Modeling & Scene Authoring Skill (`ai-toolkit`)

This skill teaches agents how to design 3D parts, write parametric scenes, perform exact boolean operations, analyze meshes for 3D printing, introspect APIs and schemas on demand, and operate the CLI tools (`cad`, `cad-view`, `cad-save`, `cad-check`, `cad-bridge`) provided by `sanchousf-ai-toolkit-cad` / `sanchousf-ai-toolkit`.

---

## ⚠️ CRITICAL AGENT DIRECTIVE: In-Memory Changes First

> [!IMPORTANT]
> **Mandatory Rule**:
> **Unless instructed otherwise you need to do all changes in memory and then ask if you should store latest changes to the file.**
>
> ### Protocol:
> 1. **Do not write to scene files on disk upfront**:
>    Unless the user explicitly instructed to write/modify a file directly, all prototyping, scene creation, and editing must be executed and verified **in memory**.
> 2. **In-memory authoring & testing tools**:
>    - **Headless validation**: Test scripts using `cad check --code "<code>" --json` or `cad.scene.loader.load_scene_from_code(code, name)`.
>    - **Live viewer hot-reloading**: Send updates via `cad-bridge push-code "<code>" [scene_name]` or create in-memory scenes via `cad-bridge new-scene [name]` and `cad --code "<code>"`.
>    - **In-memory export & geometry check**: Validate exports using `cad save --code "<code>" --memory --format stl` or `cad-bridge export memory`.
> 3. **Explicit confirmation before disk write**:
>    Once changes are completed and verified in memory, present the proposed changes/diff to the user and ask:
>    > *"I have verified the changes in memory. Would you like me to store these latest changes to `<filename>`?"*
>    Only save or write to the file after the user confirms.

---

## 🚀 Quick Reference: Core Capabilities

| Capability | Primary Class / Function | Module |
| :--- | :--- | :--- |
| **Standard 3D Primitives** | `BoxModel`, `CylinderModel`, `SphereModel`, `ConeModel`, `TorusModel`, `WedgeModel`, `RegularPrismModel`, `TextModel`, `PolylineModel` | `cad.scene` or `cad.core.primitives` |
| **2D Sketching** | `Sketch2D` (`rectangle`, `circle`, `polygon`, `fillet`, `chamfer`, `offset`, booleans) | `cad.scene` or `cad.core.modeling.sketch` |
| **3D Modeling Operations** | `ExtrusionModel`, `RevolveModel`, `SweepModel`, `LoftModel` | `cad.scene` or `cad.core.modeling.operations` |
| **Solid Modifiers & Patterns** | `linear_pattern`, `circular_pattern`, `mirror_object`, `align_objects` | `cad.scene` or `cad.core.modeling.modifiers` |
| **Exact Manifold Booleans** | `obj.union(other)`, `obj.difference(other)`, `obj.intersection(other)` | `MeshObject` (via `manifold3d`) |
| **Fuzzy / Penetrating Union** | `obj.fuse(other, overlap=0.5)`, `fuzzy_union()`, `obj.remove_slivers()` | `MeshObject` / `cad.core.modeling` |
| **Cavity Detection & Plugs** | `detect_cavities()`, `CavityInfo`, `cad-check --cavities` | `cad.core.analysis.topology` |
| **Cavity Fill & Solidification** | `obj.fill_cavity()`, `obj.extract_cavity()`, `cad-save --solidify`, `cad-bridge solidify` | `MeshObject` / `cad.core.modeling` |
| **Live Slicing & Cross-Section** | `cad --slice`, `cad-bridge section [axis] [offset]`, `set_clip_plane()` | `cad.view` / `cad.core.rendering` |
| **Topology & Defect Diagnostics** | `obj.inspect_topology()`, `analyze_topology()`, `cad-bridge topology` | `cad.core.analysis.topology` |
| **Geometry Memoization & Caching**| `@memoize_geometry()`, `self.memoize()`, `GeometryCache` | `cad.scene.cache` |
| **Assemblies & Constraints** | `CADAssembly`, `CADPart`, mate constraints | `cad.scene` or `cad.core.modeling.assembly` |
| **Procedural SDF Meshing** | `SDFModel`, `SDFGroup`, `SDFOps`, `SDFMesher` | `cad.scene` or `cad.core.sdf` |
| **In-Memory Scene Evaluation** | `load_scene_from_code(code, name)` | `cad.scene` or `cad.scene.loader` |
| **Live 60 FPS Animation** | `is_animated = True`, dynamic VBO invalidation | `cad.scene.BaseScene` |
| **Multi-Scene Management** | `register_in_memory_scene`, `switch_scene` | `cad.view` / `CollabBridge` |
| **File Export** | `CADExporter.export(model, path, format="stl"\|"obj"\|"glb"\|"blend"...)` | `cad.core.io.exporter` |
| **Model & Scene Loading** | `FileModel(path)`, `MeshFileModel`, `SceneFileModel`, `CADLoader.load(path)` | `cad.scene` / `cad.core.geometry` / `cad.core.io` |
| **In-Memory CAD Export** | `save_to_memory(scene=..., code=..., format="stl"\|"blend")`, `cad save --memory` | `cad.save` or `cad` / `cad.scene` |
| **Mesh Simplification** | `MeshSimplifier` (PyVista VTK & Custom fallback) | `cad.core.modeling.remesh` |
| **Printability Inspection** | `PrintabilityAnalyzer.analyze(mesh, max_overhang=45.0)` | `cad.core.analysis.printability` |
| **Runtime Introspection** | `get_primitives_schema()`, `get_operations_schema()`, `get_schema_for_type()` | `cad.core.introspection` |

---

## 🛠️ CLI Tools & Introspection Cheat Sheet

### 1. Project Scaffolder & Configuration (`cad init`, `cad config`, `cad schema config`)
Initialize projects atomically, inspect workspace config, or dump schema contracts:
```bash
# Initialize a CAD project with auto-detected folders, config, and launchers
cad init [dir] [--bed 300x300x300] [--json]

# Validate active workspace configuration
cad config validate

# Inspect active workspace settings
cad config show --json

# Dump workspace configuration schema (supported keys, types, defaults)
cad schema config --json
```

### 2. Introspection & Template Generator (`cad info`, `cad schema`, `cad new-scene`)
Discover API parameters, primitive capabilities, or scaffold starter scenes:
```bash
# List all 10 primitives and their required/optional parameters
cad info --primitives

# List all CAD modeling operations (Extrusion, Revolve, Loft, Sweep, CSG, SDF)
cad info --operations

# Dump full JSON schema & types for a specific primitive or operation
cad schema BoxModel
cad schema ExtrusionModel

# Generate ready-to-run scene template (types: parametric, basic, assembly, sdf, sketch)
cad new-scene --type parametric --output scenes/my_param_scene.py
cad new-scene --type assembly --output scenes/my_assembly.py
```

### 2. Dedicated Headless Validator (`cad check` or `cad-check`)
Verify scenes headlessly without opening any GUI window:
```bash
# Validate single scene file with machine-readable JSON output
cad check scenes/parametric_demo.py --json

# Validate with verbose step-by-step diagnostic tracing & call stacks
cad check scenes/parametric_demo.py --debug

# Validate all scenes in workspace with strict watertight/bed check
cad check --all --strict

# Validate in-memory Python script string without creating any file on disk
cad check --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)" --json

# Read in-memory scene from standard input pipeline
cat my_scene.py | cad check --code - --strict

# Test parameter overrides headlessly
cad check scenes/parametric_demo.py --param "plate_length=120" --json
```

> **Windows speed note**: Always prefer `cad check <scene>` (subcommand via `cad.exe`) over
> `cad-check <scene>` (separate executable). The dedicated `cad-check.exe` incurs an extra
> Python interpreter startup cost per invocation – on Windows this adds ~0.5–1 s to every
> check. The `cad check` subcommand reuses the already-loaded interpreter and is noticeably
> faster in tight agent validation loops.

### 3. Interactive Viewer (`cad` or `cad-view`)
Launch interactive Dear PyGui 3D CAD viewer:
```bash
# Launch default viewer scanning current directory for scenes
cad

# Launch viewer with an in-memory scene script (zero files created on disk)
cad --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)"

# Pipe in-memory scene script via standard input
cat my_script.py | cad --code -

# Launch specific scene file
cad -f scenes/my_scene.py

# Launch directory with auto-refresh
cad -d scenes/

# Launch viewer with live cross-section slicing along X axis at offset 0.0 mm
cad -s assembly_demo --slice --slice-axis X --slice-offset 0.0

# Launch viewer with inverted slice normal
cad -s housing --slice --slice-axis Z --slice-offset 15.0 --slice-flip

# Automatically detect internal hollow cavities and plug on startup
cad -s hornet_base --solidify

# Enable debug logging and full tracebacks on scene errors
cad --debug

# Force rendering mode (use --cpu for PRoot/Termux/software rendering without GPU)
cad --opengl
cad --cpu
```

**Live Slicing & Cavity Solidify Inspector**:
- **Cross-Section Clipping Plane**: The sidebar provides an interactive slice controller across 3 axes: `Z (Horizontal / Layers)`, `X (Side / Sagittal)`, and `Y (Front / Coronal)` with real-time slider controls and step buttons.
- **Capped Cross-Section Cuts**: Generates closed polygon caps over cut surfaces with hollow cavity awareness. Trapped internal air pockets and hollow voids remain visible and un-capped.
- **Relative Bounding-Box Centering**: When an object or sub-assembly is selected, slice offset `0.0 mm` centers precisely at the selected object's bounding-box center.
- **Cavity Solidify / Plug Workflow**:
  * For open shells (e.g. hollow bases open at the bottom), place the shell and a thin closure plate/cylinder into an `ObjectGroup`.
  * Select the group and click **Solidify** in the viewer (or run `cad-bridge solidify`).
  * The algorithm detects internal enclosed void cavities, extracts watertight solid plugs, and wraps the group and plug into an `SDFGroup` with boolean union (`CSGOperation.UNION`), preserving all unselected scene objects (screws, lids, fasteners).

**Multi-Scene Coexistence & In-Memory Tabs in Viewer**:
- The viewer displays all scenes in a single synchronized dropdown selector (`combo_scene_select`).
- In-memory scenes are tagged as `[Memory] SceneName` and coexist peacefully with on-disk scenes (`scenes/*.py`). Switching between them retains all states.
- Click **`+ New In-Memory Scene`** in the control panel to create a new blank in-memory scene without altering any files on disk.

**Interactive 3D Scratchpad & Drawing Annotations**:
- `Ctrl + Left Drag`: Draw 3D polyline annotations directly onto object surfaces or in 3D view space.
- `C`: Cycle active stroke color (`Yellow`, `Red`, `Green`, `Blue`, `Cyan`, `Purple`, `Orange`, `White`).
- `1` – `8`: Quick-select preset stroke colors (1: Yellow, 2: Red, 3: Green, 4: Blue, 5: Cyan, 6: Purple, 7: Orange, 8: White).
- `Ctrl + Z`: Undo the last drawn stroke.
- Scratchpad panel: Live color preview swatch, `0..255` RGBA color picker, `Recolor Last Stroke`, `Sweep to Solid`, and `Stroke to Polyline`.

### 4. Headless Exporter (`cad-save` or `cad save`)
Generate 3D files headlessly from scenes without opening any GUI window:
```bash
# Export STL directly from an in-memory Python script (zero files created on disk)
cad save --code "from cad.scene import BoxModel, CylinderModel; model = BoxModel(30, 20, 10).difference(CylinderModel(4, 14))" -o output/model.stl

# Export STL from standard input pipeline
cat my_script.py | cad save --code - -o output/piped.stl --merge

# Exact 2-Manifold CSG Boolean Merge (lossless precision, crisp faces, instant via Manifold3D)
cad save -s assembly_demo -e output/model.stl --merge

# Volumetric SDF Mesh Merge (for smooth organic fillets / blends via Marching Cubes)
cad save -s assembly_demo -e output/model.stl --sdf-merge smooth_union --sdf-k 2.0 --voxel-size 0.2

# Universal Export (auto-detects .stl, .obj, .glb, .ply, .dxf, .svg)
cad save -s my_scene -e output/model.glb --progress

# Export STL in human-readable ASCII format instead of default binary
cad save -s my_scene -e output/model.stl --ascii

# Detect internal hollow cavities and plug them solid before export
cad save -s hornet_base -o output/solid_base.stl --solidify

# Plug specific 1-based cavity indices (e.g. cavity 1 only)
cad save -s enclosure -o output/plugged.stl --solidify --plug-indices 1 --cavity-min-vol 20.0

# In-Memory Direct Export (zero files written to disk; returns raw bytes or base64 JSON)
cad save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)" --memory --format stl --json

# Pipe raw binary/text export stream directly to standard output
cad save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)" -o - --format stl > output.stl

# Enable debug mode to print full tracebacks if a scene crashes
cad save -s my_scene -e output/model.stl --debug
```

> **Unified CLI Options**:
> - **Scene Selection**: `-s`, `-f`, `--scene`, `--scene-file` (accepts scene stem name, display name, or direct `.py` path).
> - **In-Memory Scene**: `--code "<code>"` or `--code -` (stdin).
> - **In-Memory & Stdout Export**: `--memory` / `--bytes` / `--to-bytes` (serializes geometry to memory without disk write; returns raw bytes programmatically or base64 in `--json`); `-o -` / `--stdout` (pipes raw bytes to stdout).
> - **ASCII STL Output**: `--ascii` / `--ascii-stl` (or format `stl_ascii` / `stla`) exports STL as human-readable ASCII text (`solid ... facet normal ... vertex ... endfacet ... endsolid`) instead of default binary.
> - **Unified Export Target**: `-e`, `-o`, `--export`, `--output` (auto-detects format from `.stl`, `.obj`, `.glb`, `.ply`, `.dxf`, `.svg`).
> - **Solidify / Cavity Plugging**:
>   - `--solidify` (aliases: `--fill-cavity`, `--plug-cavity`): Scans for enclosed cavities and plugs them with boolean union before export.
>   - `--plug-indices`: Comma-separated list of 1-based cavity indices to plug (e.g. `1` or `1,3`). Omit to plug all.
>   - `--cavity-min-vol`: Minimum cavity volume in mm³ (default: `50.0`).
>   - `--cavity-axis`: Slicing axis for layer-based cavity detection (`Z`, `X`, `Y`).
> - **Merging Strategy**:
>   - Use `--merge` (or `-m`, `--boolean-merge`) for mechanical assemblies and solid CAD models. It performs an exact 2-manifold CSG boolean union using `manifold3d` with **zero voxelization**, zero precision loss, crisp edges, and near-instant execution.
>   - Use `--sdf-merge [op]` (aliases: `--merge-sdf`, `--sdf-op`) for organic shapes or procedural smooth blending (e.g. `smooth_union`, `smooth_difference`) with `--sdf-k` blend radius. Set `--voxel-size` (e.g. `0.2` or `0.08`) for fine features.


### 5. Collab Bridge (`cad-bridge`)
REST/WebSocket IPC bridge for programmatic inspection and control of a running viewer instance:
```bash
# Query active scene, selection, and viewport stats
cad-bridge status --json

# List active scene and all available scenes (on-disk and in-memory)
cad-bridge scenes

# Switch between scenes in the running viewer
cad-bridge scene "in_memory_fox"
cad-bridge scene "parametric_demo"

# Create a brand new isolated in-memory scene without modifying on-disk scenes
cad-bridge new-scene "Minecraft Fox"

# Inject or hot-reload in-memory Python script code into running viewer (zero files created)
cad-bridge push-code "from cad.scene import CylinderModel; model = CylinderModel(10, 30)" my_part

# Pipe Python scene code directly from stdin into running viewer
cat scene.py | cad-bridge push-code - my_part

# Fetch and inspect the active scene's Python source code
cad-bridge code

# Inspect object hierarchy tree
cad-bridge tree --json

# Inspect primitives/operations schema via running viewer
cad-bridge schema BoxModel

# Check latest domain or runtime error
cad-bridge last-error

# Validate a scene change or transform before execution
cad-bridge validate scenes/my_scene.py

# Export active model directly from running viewer to STL/GLB (file or memory)
cad-bridge export output/model.stl
cad-bridge export memory --format stl --json

# Query scratchpad 3D annotations with colors, lengths, and bounds (JSON)
cad-bridge drawings --json

# Query or set active scratchpad drawing color
cad-bridge color
cad-bridge color red
cad-bridge color green 1   # Recolor stroke #1 to green

# Clear all scratchpad drawings
cad-bridge clear-drawings

# Convert last stroke to a 3D swept solid CADPart (or specify index and radius)
cad-bridge sweep -1 2.5

# Convert stroke to a PolylineModel
cad-bridge polyline -1 1.5

# Interactive cross-section slicing plane
cad-bridge section Z 5.0          # Set horizontal slice at +5.0 mm
cad-bridge section X 0.0 --flip   # Set sagittal slice at 0.0 mm with inverted normal
cad-bridge section clear          # Disable clipping plane

# Cavity solidification & plug creation
cad-bridge solidify               # Solidify active model/group with boolean union
cad-bridge plug "Housing" --plug-only # Extract cavity plug only without merging

# Deep topology & defect diagnostics
cad-bridge topology --json
```

### 6. File Objects & External 3D Asset Loading (`FileModel`)
Seamlessly import existing 3D assets (3MF, STL, OBJ, PLY, GLB, GLTF, BLEND) and external Python scenes (`.py`) into CAD scenes with full spatial transformations, multi-part grouping, and exact Signed Distance Field (SDF) evaluation:
```python
from cad.scene import CadScene, FileModel, BoxModel, CylinderModel, ObjectGroup

class CombinedEnclosureScene(CadScene):
    name = "Enclosure with Imported 3D Asset"

    def __init__(self):
        super().__init__()
        # 1. Universal polymorphic loading:
        # - Single-mesh files return MeshFileModel.
        # - Multi-part files (e.g. 3MF with multiple parts, GLTF with nodes) load as FileGroupModel.
        # - External Python scripts (.py) load as SceneFileModel.
        self.part = FileModel(
            "assets/bracket.3mf",
            position=(0.0, 0.0, 10.0),       # [X, Y, Z] translation in mm
            rotation=(0.0, 0.0, 45.0),       # Euler rotation [rx, ry, rz] in degrees
            scale=1.0,                       # Uniform float or [sx, sy, sz]
            color=(70, 140, 220, 255),       # RGBA color tuple (0-255)
        )

        # 2. Add procedural elements and CSG booleans:
        # File models support exact Euclidean SDF & Manifold3D booleans
        self.base = BoxModel(100.0, 80.0, 10.0)
        self.model = self.part.union(self.base)

    def construct_model(self):
        return self.model

    def get_model(self):
        return self.construct_model()
```

**Key Capabilities**:
- **Automatic Multi-Object Grouping**: If a file contains multiple objects (such as 3MF files with multiple items/components), `FileModel` returns `FileGroupModel` (subclass of `ObjectGroup`). Children are preserved in `.children` with their relative transforms and names intact.
- **Exact Triangle Mesh Signed Distance Field (SDF)**: Evaluates exact Euclidean distance to triangle surfaces via 7-region Voronoi projection accelerated with `scipy.spatial.cKDTree`. Watertight meshes accurately determine interior points ($< 0$) vs exterior points ($> 0$). Open meshes evaluate unsigned distance ($\ge 0$).
- **Path Resolution**: Relative paths resolve automatically relative to the caller script directory (`__file__`), the current working directory, or the workspace root.
- **Direct CLI Opening & Conversion**: Open 3D files directly into the interactive viewer (`cad part.3mf` or `cad -f part.stl`) or convert formats headlessly (`cad save -s part.3mf -e output/part.stl`).

### 7. PEP 484/561 Type Stubs (`.pyi`) & Static Autocompletion
The package is PEP 561 typed (`py.typed` marker and `.pyi` stubs across all modules). Scene authors and AI coding assistants have full typed access, parameter tooltips, and static validation for all primitives, CSG booleans, parametric sketches, assemblies, SDF meshing, and exporters:
```python
from cad.scene import BaseScene, CadScene, FileModel, BoxModel, CylinderModel, OriginMode, MeshObject
from cad.core.modeling import Sketch2D, ExtrusionModel, Assembly, MateConstraint, MateType
from cad.core.sdf import SDFModel, SDFUnion, SDFBlend, TriangleMeshSDF
from cad.core.io import CADExporter, CADLoader
```

---

## 🏛️ Engine Lifecycle & Architectural Contracts

When writing scenes that inherit from `BaseScene`, adhere to the 3 distinct engine execution phases:

### Phase 1: Instantiation (`__init__`)
- **Responsibility**: Initialize instance attributes, assign default parameter values, and evaluate the initial model (`self.model = self.construct_model()`).
- **Contract**: **Never invoke Dear PyGui functions (`dpg.*`) during `__init__`**. Instantiation must remain purely headless, safe for batch validation, CLI inspection, and automated unit testing without a display context.

### Phase 2: UI Setup (`setup_ui`)
- **Responsibility**: Invoked exclusively by the interactive viewer (or simulated in `headless_ui` during `cad check`).
- **Contract**:
  - Always parent widgets under `parent_tag`.
  - Use unique tags (e.g. prefixing with scene or part name) to avoid collisions when switching scenes.
  - In widget callbacks, re-assign `self.model = self.construct_model()` and invoke `on_change_callback()` to signal the renderer to rebuild the GPU mesh buffers.
  - **DPG callback signature is always `(sender, app_data, user_data)`** — always declare all three parameters. Pass the attribute name as `user_data=` when adding widgets and use `setattr(self, user_data, app_data)` to dispatch. This is the only pattern that works both interactively and through `cad check --param`.

### Phase 3: Model Evaluation (`construct_model` & `get_model`)
- **Responsibility**: Pure function of the scene parameters that returns a watertight 3D entity (`MeshObject`, `ObjectGroup`, or `CSGNode`).
- **Contract**:
  - Must return a valid non-`None` object.
  - Must handle parameter edge cases cleanly (e.g. clamp negative dimensions).

---

## 🌐 Coordinate Standards & Units

| Property | Rule / Standard | Notes |
| :--- | :--- | :--- |
| **Units** | **Millimeters (mm)** | 1.0 unit = 1.0 mm across all primitives, sketches, and exports. |
| **Axes Orientation** | **+Z is Up**, Right-handed | +X: Right, +Y: Forward/Depth, +Z: Elevation/Height. |
| **OriginMode** | `OriginMode.GROUND` vs `CENTER` | `OriginMode.GROUND`: Z=0 is bottom plane (flush on print bed).<br>`OriginMode.CENTER`: Bounding box centered at (0, 0, 0). |
| **Polygon Rotation** | Right-Hand Rule | Positive rotation angles rotate counter-clockwise around the positive axis. |

---

## ⚠️ Known Anti-Patterns & Pitfalls

1. **Mutating `ObjectGroup.objects` during iteration**:
   * *Anti-pattern*: Iterating over `group.objects` and appending or deleting children in place.
   * *Fix*: Create a copy list `for obj in list(group.objects):` or instantiate a new `ObjectGroup`.
2. **Hardcoded Global DPG Tags**:
   * *Anti-pattern*: Using generic tags like `dpg.add_slider_float(tag="length")`. If another scene uses `"length"`, Dear PyGui will crash or duplicate tags.
   * *Fix*: Prefix tags with scene stem or use `dpg.generate_uuid()`.
3. **Non-Manifold / Coincident CSG Booleans**:
   * *Anti-pattern*: Cutting a hole with a cylinder that has the exact same height and flush coplanar faces as the box. Coincident planar faces cause mathematical ambiguity in polygon clipping.
   * *Fix*: Extend cutting cylinders slightly past both surfaces (e.g. `height = box_height + 2.0`, positioned at `z = -1.0`).
4. **Zero-Thickness / Infinitesimal Geometry**:
   * *Anti-pattern*: Extrusions with height <= 0 or sketch offsets that collapse geometry to zero area.
   * *Fix*: Enforce minimum feature size: `height = max(0.1, requested_height)`.
5. **`ObjectGroup` Constructor Signature**:
   * *Anti-pattern*: Calling `ObjectGroup(body, head, name="Fox")`. The first positional parameter of `ObjectGroup` is `name`, so passing `body` positionally and `name="Fox"` as a keyword argument causes Python to raise `TypeError: ObjectGroup.__init__() got multiple values for argument 'name'`.
   * *Fix*: Always initialize with `ObjectGroup("Fox", [body, head])` or `group = ObjectGroup("Fox")` followed by `group.add(child)`.
6. **Animated Scenes Without `is_animated` Flag**:
   * *Anti-pattern*: Updating child transforms in a loop without setting `is_animated = True`. The CAD viewer caches OpenGL VBO vertex buffers for stationary scenes and will not re-upload geometry.
   * *Fix*: Declare `is_animated: bool = True` on the `BaseScene` class. The viewer then queries `get_model()` every frame and forces GPU VBO buffer recreation (`reload_geometry=True`).
7. **`BaseScene` vs `CadScene` & Interchangeable Model Evaluation**:
   * *Anti-pattern*: Assuming scenes only support `construct_model` or only `get_model`.
   * *Fix*: Both `CadScene` and `BaseScene` are exported from `cad.scene`. Subclasses can define `construct_model()`, `get_model()`, or initialize `self.model` in `__init__`; the engine provides automatic bidirectional fallback and error-proof delegation.
8. **Accessing Children in Multi-Mesh `FileModel` Containers**:
   * *Anti-pattern*: Expecting `FileModel("multi.3mf").vertices` to contain all vertices directly without checking children.
   * *Fix*: Multi-object files return a `FileGroupModel`. Access individual sub-components via `model.children` (e.g. `[c.name for c in model.children]`).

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

# Create bore hole cylinder along Z axis (extended by 4mm to prevent coincident coplanar faces)
cutter = CylinderModel(radius=15.0, height=34.0, origin_mode=OriginMode.CENTER)

# Perform exact boolean subtraction
result = body.difference(cutter)

# Export watertight manifold mesh
CADExporter.export(result, "bored_block.stl")
```

### Recipe 3: Parametric Scene for Interactive Viewer & Headless Validator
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
        # Phase 1: Pure headless initialization
        self.model: MeshObject = self.construct_model()

    def construct_model(self) -> MeshObject:
        body = BoxModel(length=self.length, width=self.width, height=self.height, origin_mode=OriginMode.CENTER)
        hole = CylinderModel(radius=self.hole_radius, height=self.height + 4.0, origin_mode=OriginMode.CENTER)
        return body.difference(hole)

    def get_model(self) -> MeshObject:
        return self.model

    def setup_ui(self, parent_tag: str, on_change_callback: Callable[[], None]) -> None:
        # Phase 2: GUI widgets registered exclusively under parent_tag
        # DPG callbacks always receive (sender, app_data, user_data) — use user_data to
        # dispatch which attribute to update. This also makes cad check --param work correctly.
        def on_param_change(sender, app_data, user_data):
            setattr(self, user_data, float(app_data))
            self.model = self.construct_model()
            on_change_callback()

        dpg.add_text("Housing Parameters", parent=parent_tag)
        dpg.add_slider_float(label="Length", tag="housing_len", default_value=self.length, min_value=20.0, max_value=120.0, callback=on_param_change, user_data="length", parent=parent_tag)
        dpg.add_slider_float(label="Width", tag="housing_width", default_value=self.width, min_value=20.0, max_value=80.0, callback=on_param_change, user_data="width", parent=parent_tag)
        dpg.add_slider_float(label="Height", tag="housing_height", default_value=self.height, min_value=10.0, max_value=50.0, callback=on_param_change, user_data="height", parent=parent_tag)
        dpg.add_slider_float(label="Hole Radius", tag="housing_radius", default_value=self.hole_radius, min_value=2.0, max_value=18.0, callback=on_param_change, user_data="hole_radius", parent=parent_tag)
```

### Recipe 4: Dynamic 60 FPS Animated Scene & In-Memory Bridge Control
Scenes declare `is_animated = True` to enable smooth 60 FPS live animation in the viewer. The rendering loop evaluates `get_model()` every frame and invalidates the OpenGL VBO geometry cache:
```python
import time
import numpy as np
from cad.scene import BaseScene, BoxModel, CylinderModel, ObjectGroup, OriginMode

class AnimatedRobotScene(BaseScene):
    name: str = "Animated Robot"
    is_animated: bool = True  # Tells viewport renderer to refresh geometry at 60 FPS

    def __init__(self):
        super().__init__()
        self.base = CylinderModel(radius=15, height=6, origin_mode=OriginMode.GROUND)
        self.base.color = (0.2, 0.4, 0.8, 1.0)
        self.arm = BoxModel(length=30, width=6, height=6, origin_mode=OriginMode.CENTER)
        self.arm.color = (0.9, 0.5, 0.1, 1.0)
        self.model = ObjectGroup("RobotArm", [self.base, self.arm])

    def construct_model(self):
        t = time.perf_counter()
        angle = np.sin(t * 3.0) * 45.0  # Oscillate between -45 and +45 deg
        self.arm.rotate_z(angle)
        return self.model

    def get_model(self):
        return self.construct_model()
```
Load directly into the running viewer with zero disk footprint:
```bash
cad-bridge push-code - my_robot << 'EOF'
# (Paste scene Python code here)
EOF
```

### Recipe 5: Loading & Combining External File Assets (3MF, STL, OBJ)
Import an external CAD asset and perform CSG booleans or spatial alignment:
```python
from cad.scene import CadScene, FileModel, CylinderModel

class MountedPartScene(CadScene):
    name = "Mounted 3MF Part"

    def __init__(self):
        super().__init__()
        # Load external asset (e.g. 3MF with multi-body components)
        self.part = FileModel("bracket.3mf", position=(0.0, 0.0, 10.0))

        # Carve mounting hole directly through the imported mesh
        hole_cutter = CylinderModel(radius=3.0, height=50.0).translate(x=20.0, y=0.0)
        self.model = self.part.difference(hole_cutter)

    def construct_model(self):
        return self.model

    def get_model(self):
        return self.construct_model()
```

### Recipe 6: First-Class Cavity Detection & Solidify Plugging Workflow
Detect hollow interior cavities or solidify open shells declaratively using first-class `SolidifyOp` and `CavitiesOp` / `PlugOp`:
```python
from cad.scene import (
    CadScene,
    FileModel,
    CylinderModel,
    SDFGroup,
    SolidifyOp,
    CavitiesOp,
    PlugOp,
    UnionOp,
    Axis,
    Vector3,
)

# 1. Load an open-bottom hollow model (e.g. hornet_base.stl)
base = FileModel("hornet_base.stl")

# 2. Cover opening with a thin flush seal cylinder
cx, cy = 374.0, 110.0
bottom_seal = CylinderModel(radius=78.34, height=0.3).translate(cx, cy, -0.3)

# 3. Declarative Solidify: automatically detects enclosed cavity voids and fuses the solid plug
solidified_base = SDFGroup(
    name="Hornet_Base_Solidified",
    objects=[base, bottom_seal],
    op=SolidifyOp(axis=Axis.Z, max_z=16.8, min_volume=500.0, step=0.4),
)

# 4. Or extract solely the solid cavity plug
cavity_plug = SDFGroup(
    name="Hornet_Cavity_Plug",
    objects=[base, bottom_seal],
    op=CavitiesOp(axis=Axis.Z, max_z=16.8, min_volume=500.0, step=0.4),
)

# 5. Multi-part composition via standard UnionOp
multi_part = SDFGroup(
    name="Composed_Base",
    objects=[base, cavity_plug],
    op=UnionOp(),
)
```

---

## 📚 Detailed References

Read the corresponding reference files for exhaustive documentation:
- [API Reference](./references/api_reference.md) — Comprehensive signatures, arguments, and return types for modeling primitives, operations, booleans, modifiers, constraints, and exporters.
- [CLI Reference](./references/cli_reference.md) — Complete manual for `cad`, `cad-view`, `cad-save`, `cad-check`, and `cad-bridge`.
- [Scene Authoring Guide](./references/scene_authoring_guide.md) — Standard protocols, Dear PyGui UI architecture, and dynamic rebuild triggers.
