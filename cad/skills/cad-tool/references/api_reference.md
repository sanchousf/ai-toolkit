# CAD Python API Reference (`ai-toolkit`)

This document provides a comprehensive technical reference for the modeling API exposed by `sanchousf-ai-toolkit-cad` / `ai-toolkit`.

Import path:
```python
from cad.scene import (
    MeshObject, ObjectGroup, CADPart, CADAssembly, OriginMode,
    BoxModel, CylinderModel, SphereModel, ConeModel, TorusModel,
    CapsuleModel, WedgeModel, RegularPrismModel, TextModel, PolylineModel,
    Sketch2D, ExtrusionModel, RevolveModel, SweepModel, LoftModel,
    linear_pattern, circular_pattern, mirror_object, align_objects,
    CADExporter,
)
# or from cad.core directly
```

---

## 1. Core Geometry & MeshObject

### `MeshObject(name="MeshObject", vertices=None, faces=None)`
The fundamental 3D representation in the toolkit. Represents an indexed triangle mesh.

#### Properties
- `vertices: np.ndarray` — float32 array of shape `(N, 3)`.
- `faces: np.ndarray` — int32 array of shape `(M, 3)`.
- `normals: np.ndarray` — float32 array of shape `(N, 3)` or `(M, 3)`.
- `bounds: Tuple[np.ndarray, np.ndarray]` — Min and max coordinates `(min_xyz, max_xyz)`.
- `dimensions: np.ndarray` — Array `[dx, dy, dz]`.
- `volume: float` — Total enclosed volume (for manifold closed meshes).
- `surface_area: float` — Total surface area.
- `is_watertight: bool` — True if mesh has no open boundary edges or non-manifold vertices.

#### Transformations (in-place or chained)
```python
obj.translate([dx, dy, dz])
obj.rotate_x(angle_degrees)
obj.rotate_y(angle_degrees)
obj.rotate_z(angle_degrees)
obj.rotate_axis(axis=[x, y, z], angle_degrees=45.0)
obj.scale([sx, sy, sz])
```

#### CSG Booleans (`manifold3d`)
Watertight solid booleans performed via C++ Manifold3D engine:
```python
result_union = obj_a.union(obj_b)
result_diff  = obj_a.difference(obj_b)
result_inter = obj_a.intersection(obj_b)
```

#### Alignment & Origin Mode
```python
from cad.scene import OriginMode

# Align options: OriginMode.CENTER (0,0,0 at center) or OriginMode.GROUND (Z_min at 0)
obj.set_origin(OriginMode.GROUND)
```

#### Mesh Refinement & Selective Edge Smoothing
```python
# Adaptive or uniform mesh subdivision
hi = obj.tessellate(max_edge_length=2.0)  # or iterations=2, method="loop"

# Procedural 3D/2D/triplanar surface displacement
detailed = hi.displace(noise, amplitude=1.0, mapping="local", keep_flat_bottom=True)

# Selective sharp-edge smoothing (preserves flat faces; cos_ramp_width tunes transition ramp)
smoothed = detailed.smooth_edges(
    passes=3,
    angle_deg=14.0,
    cos_ramp_width=0.15,
    band_rings=1,
    strength=0.45,
    ring_decay=0.75,
    keep_flat_bottom=False,
    flat_bottom_margin=0.3,
    flat_bottom_fade=1.0,
    copy_object=True,
    name=None,
)
```

---

## 2. Standard 3D Primitives

### `BoxModel(length=10.0, width=10.0, height=10.0, origin_mode=OriginMode.CENTER)`
Constructs a rectangular cuboid.
- `length`: Dimension along X.
- `width`: Dimension along Y.
- `height`: Dimension along Z.

### `CylinderModel(radius=5.0, height=10.0, radial_segments=64, origin_mode=OriginMode.CENTER)`
Constructs a cylinder oriented along the Z-axis.
- `radius`: Cylinder radius.
- `height`: Height along Z.
- `radial_segments`: Circumference tessellation density (default: 64).

### `SphereModel(radius=5.0, segments=32, rings=16, origin_mode=OriginMode.CENTER)`
Constructs a UV sphere.

### `ConeModel(radius=5.0, height=10.0, segments=64, origin_mode=OriginMode.CENTER)`
Constructs a circular cone tapering to an apex at `+Z`.

### `TorusModel(major_radius=10.0, minor_radius=2.0, major_segments=48, minor_segments=24)`
Constructs a doughnut-shaped torus lying in the XY plane.

### `WedgeModel(length=10.0, width=10.0, height=10.0, origin_mode=OriginMode.GROUND)`
Constructs an inclined right-angled triangular prism/wedge.

### `RegularPrismModel(radius=5.0, sides=6, height=10.0, origin_mode=OriginMode.GROUND)`
Constructs a regular polygonal prism (e.g. `sides=6` for a hexagonal bolt shaft).

### `TextModel(text="Hello", font_size=12.0, extrude_depth=3.0, font_name="Arial")`
Rasterizes TrueType/OpenType vector text into 2D polygon contours and extrudes them into 3D geometry.

---

## 3. 2D Sketching Engine (`Sketch2D`)

Fluent 2D contour authoring built on Shapely geometries.

### Constructors
```python
# Rectangle centered or from min corner
s1 = Sketch2D.rectangle(length=80.0, width=40.0)

# Circle
s2 = Sketch2D.circle(radius=15.0, center=(0.0, 0.0), segments=64)

# Polygon from arbitrary 2D points [(x, y), ...]
s3 = Sketch2D.polygon([(0, 0), (50, 0), (25, 40)])
```

### 2D Transformations & Corner Modifiers
```python
# Round corners with fillets
s_fillet = s1.fillet(radius=4.0)

# Chamfer corners
s_chamfer = s1.chamfer(distance=3.0)

# Inward/outward contour offset
s_offset = s1.offset(distance=2.0)

# Transform sketch in 2D
s_moved = s1.translate(dx=10.0, dy=-5.0).rotate(angle_degrees=30.0)
```

### 2D Booleans
```python
# Subtract holes from base face
plate = s1.difference(s2)

# Merge multiple shapes
union_profile = s1.union(s2)
```

---

## 4. 3D Modeling Operations

### `ExtrusionModel(sketch: Sketch2D, height: float, taper_angle: float = 0.0, both_directions: bool = False)`
Extrudes a 2D sketch along normal vector into a 3D solid.
- `height`: Extrusion height along Z.
- `taper_angle`: Draft angle in degrees (positive expands outward, negative drafts inward).
- `both_directions`: If True, extrudes symmetrically by `height / 2` in `+Z` and `-Z`.

### `RevolveModel(sketch: Sketch2D, angle: float = 360.0, axis: Tuple[float, float, float] = (0, 1, 0), origin: Tuple[float, float, float] = (0, 0, 0), segments: int = 64)`
Revolves a 2D planar profile sketch around a rotational axis.
- `angle`: Sweep angle in degrees (default 360° for full rotation).
- `axis`: 3D vector defining the axis of revolution.

### `SweepModel(profile: Sketch2D, path: List[Tuple[float, float, float]], segments: int = 64)`
Sweeps a 2D cross-section profile along an arbitrary 3D polyline path with Frenet-Serret frame alignment.

### `LoftModel(profiles: List[Sketch2D], elevations: List[float], closed: bool = False)`
Lofts across two or more cross-sectional sketches positioned at successive elevations.

---

## 5. Solid Modifiers & Patterns

```python
from cad.scene import (
    linear_pattern,
    circular_pattern,
    radial_tilt,
    radial_pattern,
    relax_sdf_tangential,
    snuggle_radial_layer,
    mirror_object,
    align_objects,
)

# 1. Linear Pattern
# Creates count copies spaced along direction vector
bolts = linear_pattern(base_object=bolt, count=5, spacing=15.0, direction=(1, 0, 0))

# 2. Circular Pattern
# Creates radial copies arranged around a central axis
fins = circular_pattern(base_object=fin, count=6, axis=(0, 0, 1), center=(0, 0, 0))

# 3. Radial Tilt & Radial Pattern (local radial/tangent/up frames)
tilted = radial_tilt(rock, angle_deg=0.0, radius=72.0, z=4.0, tilt_out_deg=24.0, roll_deg=-6.0)
ring = radial_pattern(rocks, radius=72.0, z=4.0, tilt_out_deg=24.0, roll_deg=[-8.0, 6.0])

# 4. SDF-Aware Ring Packing (supports lightweight `proxies` meshes)
relax_sdf_tangential(ring.children, center=(0, 0, 0), target_overlap=-0.5, iterations=4, max_step=2.0, damping=0.35)
snuggle_radial_layer(inner_ring.children, ring.children, min_radius=50.0, max_radius=70.0, min_overlap=0.3, max_overlap=1.1)

# 5. Mirror
# Mirrors geometry across plane defined by normal and point
mirrored_bracket = mirror_object(bracket, plane_normal=(1, 0, 0), plane_point=(0, 0, 0))

# 6. Align
# Aligns target object with respect to reference object along specified axes
align_objects(source=bolt, target=plate, alignment="center", axes=["x", "y"])
```

---

## 6. Assemblies & Mate Constraints

Assemble multiple independent `CADPart` bodies into a coordinated hierarchy.

```python
from cad.scene import CADPart, CADAssembly
from cad.core.modeling.assembly import CoincidentConstraint, DistanceConstraint

part_base = CADPart(name="Base", mesh_object=base_mesh)
part_slider = CADPart(name="Slider", mesh_object=slider_mesh)

assembly = CADAssembly(name="Mechanism")
assembly.add_part(part_base)
assembly.add_part(part_slider)

# Apply mate constraint
assembly.add_constraint(CoincidentConstraint(part_base, "top_face", part_slider, "bottom_face"))
assembly.solve() # Solves rigid transformations satisfying all mates
```

---

## 7. File Exporter, Loader & Format Registry (`CADExporter`, `CADLoader`, `SUPPORTED_FORMATS`)

Export and import meshes, assemblies, and exact B-rep solids across standard CAD and 3D printing interchange formats.

```python
from cad.core.io.exporter import CADExporter
from cad.core.io.loader import CADLoader
from cad.core.io.formats import SUPPORTED_FORMATS, get_supported_formats, get_supported_extensions

# Supported formats (single source of truth in cad.core.io.formats):
# Mesh: "stl", "stl_ascii", "obj", "glb", "gltf", "ply", "3mf", "fbx", "fbx_ascii", "blend" (optional)
# B-rep (requires optional cadquery-ocp): "step" / "stp", "iges" / "igs", "brep"
# 2D drawings: "dxf", "svg"
CADExporter.export(model=my_mesh, output_path="output/part.stl")
CADExporter.export(model=my_assembly, output_path="output/assembly.step")

# Binary in-memory bytes
stl_bytes = CADExporter.to_bytes(model=my_mesh, format="stl")
step_bytes = CADExporter.export_to_bytes(model=my_assembly, file_format="step")

# ASCII STL export (human-readable text)
CADExporter.export(model=my_mesh, output_path="output/part.stl", ascii=True)
stl_ascii_bytes = CADExporter.export_to_bytes(model=my_mesh, file_format="stl", ascii=True)

# Unified loader (returns MeshObject, BRepObject, or hierarchical ObjectGroup)
loaded = CADLoader.load("output/assembly.step")
loaded_mem = CADLoader.load_from_bytes(step_bytes, "step", name="assembly")
```

---

## 8. Mesh Simplification (`MeshSimplifier`)

Decimates dense triangle meshes (e.g. from Marching Cubes SDF meshing) to lightweight, clean meshes while preserving sharp geometric edges and topology.

```python
from cad.core.modeling.remesh import MeshSimplifier, SimplifierBackend

# Backend: SimplifierBackend.AUTO (uses PyVista VTK if present, else Custom fallback)
simplifier = MeshSimplifier(backend=SimplifierBackend.AUTO, target_reduction=0.6)
reduced_v, reduced_f = simplifier.simplify(my_mesh.vertices, my_mesh.faces)
```

---

## 9. 3D Printability Analysis

```python
from cad.core.analysis.printability import PrintabilityAnalyzer

report = PrintabilityAnalyzer.analyze(
    my_mesh,
    max_overhang_angle=45.0,  # degrees from vertical
    min_wall_thickness=1.2,   # mm
)

print("Watertight:", report.is_watertight)
print("Volume (cm3):", report.volume_cm3)
print("Overhang face count:", len(report.overhang_faces))
print("Overhang area %:", report.overhang_area_percent)
```

---

## 10. Scratchpad & 3D Drawing Annotations API

Provides 3D spatial stroke capture, surface raycasting, multi-color palette management, and CAD geometry conversions.

```python
from cad.core.scratchpad import (
    DrawStroke,
    SceneScratchpad,
    DEFAULT_STROKE_PALETTE,
    parse_stroke_color,
    color_to_name,
)

# 1. Palette and Color Parsing
print(list(DEFAULT_STROKE_PALETTE.keys()))
# ['yellow', 'red', 'green', 'blue', 'cyan', 'purple', 'orange', 'white']

rgba = parse_stroke_color("red")         # (255, 69, 58, 255)
rgba = parse_stroke_color("#00FFCC")      # (0, 255, 204, 255)
rgba = parse_stroke_color([1.0, 0.0, 0])  # (255, 0, 0, 255)
name = color_to_name((255, 69, 58, 255)) # "red"

# 2. Scratchpad Instance
sp = SceneScratchpad(ground_z=1.0)
sp.set_color("blue")                      # Set active stroke color
color_name, rgba = sp.cycle_color()       # Cycle to next palette color

# 3. Stroke Lifecycle & Surface Raycasting
# (Handled automatically by the viewer on Ctrl + Left Mouse Drag)
sp.on_mouse_down(screen_pos=(100, 200), camera=cam, view_width=800, view_height=600, model=scene_model)
sp.on_mouse_drag(screen_pos=(110, 215), camera=cam, view_width=800, view_height=600, model=scene_model)
sp.on_mouse_up()

# 4. Stroke Operations & Conversions
sp.recolor_stroke(stroke_idx_or_id=-1, color="purple") # Recolor last stroke
poly_model = sp.stroke_to_polyline(stroke_idx_or_id=-1, thickness=2.0)
cad_solid = sp.stroke_to_sweep(stroke_idx_or_id=-1, radius=2.5, segments=16)

# 5. Inspection Summary (JSON-serializable)
summary = sp.get_annotations_summary()
# Returns dict with stroke_count, active_color_name, available_palette, and stroke details
```

---

## 11. In-Memory Scene Evaluation, Multi-Scene Management & Animation API

### In-Memory Scene Loader
```python
from cad.scene import load_scene_from_code, load_scene_from_file, SceneEntry

# 1. Evaluate scene directly from Python source string (zero disk files)
code_str = """
from cad.scene import BaseScene, BoxModel, OriginMode
class MyBox(BaseScene):
    name = "Direct Memory Box"
    def construct_model(self):
        return BoxModel(20, 20, 10, origin_mode=OriginMode.CENTER)
"""
entry: SceneEntry = load_scene_from_code(code_str, name="memory_box")
assert entry.is_in_memory is True
assert entry.code == code_str
scene_instance = entry.instantiate()
model = scene_instance.get_model()
```

### SceneEntry Attributes
| Attribute | Type | Description |
| :--- | :--- | :--- |
| `name` | `str` | Internal identifier stem. |
| `display_name` | `str` | Human-readable name displayed in the viewer UI dropdown. |
| `file_path` | `Optional[Path]` | File path on disk, or `None` if in-memory. |
| `scene_class` | `Type[BaseScene]` | The loaded Python subclass of `BaseScene`. |
| `is_in_memory` | `bool` | `True` for in-memory scenes, `False` for file-backed scenes. |
| `code` | `Optional[str]` | Python source code string for in-memory scenes. |

### Live 60 FPS Viewport Animation Protocol
To animate geometry smoothly in the viewer without restarting:
```python
class AnimatedScene(BaseScene):
    name = "Wagging Fox"
    is_animated = True  # Required: flags renderer to update geometry at 60 FPS

    def __init__(self):
        super().__init__()
        # Initialize sub-parts and ObjectGroup
        # IMPORTANT: name is first argument to ObjectGroup: ObjectGroup("Fox", [...])
        self.body = ...
        self.tail = ...
        self.model = ObjectGroup("Fox", [self.body, self.tail])

    def construct_model(self):
        # Update vertex transforms or child orientations dynamically
        t = time.perf_counter()
        self.tail.rotate_z(np.sin(t * 4.0) * 20.0)
        return self.model

    def get_model(self):
        return self.construct_model()
```
When `is_animated = True`, the CAD viewer rendering loop executes `get_model()` every frame and forces OpenGL VBO invalidation (`reload_geometry=True`), pushing transformed vertex buffers directly to the GPU in real time.

---

## 12. In-Memory CAD Export API (`save_to_memory`, `save_scene`)

Serializes CAD geometry or scenes directly into raw `bytes` in memory without writing any files to disk.

```python
from cad import save_to_memory, save_scene, BoxModel

# 1. Direct model export to in-memory bytes
box = BoxModel(20, 20, 20)
stl_bytes: bytes = save_to_memory(scene=box, format="stl")
stl_ascii_bytes: bytes = save_to_memory(scene=box, format="stl", ascii=True)
obj_bytes: bytes = save_to_memory(scene=box, format="obj")

# 2. Export from Python source code string (zero disk footprints)
code = "from cad.scene import CylinderModel; model = CylinderModel(10, 30)"
glb_bytes: bytes = save_to_memory(code=code, format="glb")

# 3. Flexible save_scene wrapper (in_memory=True or output_path=None / "-")
ply_bytes: bytes = save_scene(
    scene=box,
    output_path=None,
    in_memory=True,
    format="ply",
    boolean_merge=True,
)
```

### Signature
```python
def save_to_memory(
    scene: Union[BaseScene, MeshObject, str, Path, None] = None,
    *,
    code: Optional[str] = None,
    format: str = "stl",
    boolean_merge: bool = False,
    sdf_merge_op: Optional[str] = None,
    voxel_size: float = 0.5,
    sdf_k: float = 4.0,
    printer_bed: Optional[str] = None,
    auto_orient: bool = False,
    explode_ratio: Optional[float] = None,
) -> bytes:
    ...


## 9. File Objects & Asset Loading (`FileModel`, `MeshFileModel`, `SceneFileModel`, `FileGroupModel`)

Universal file loading entities to import 3D meshes (STL, OBJ, 3MF, FBX, PLY, GLB, GLTF, BLEND) and external Python scenes (.py) into CAD scenes with full spatial transformations, hierarchy grouping, skeletal rigs (`Bone`/`SkinBinding` in FBX), and Signed Distance Field (SDF) evaluation.

### Import
```python
from cad.scene import (
    FileModel,         # Universal polymorphic loader (MeshFileModel or FileGroupModel)
    MeshFileModel,     # Direct 3D triangle mesh file model
    SceneFileModel,    # External Python CAD scene loader
    FileGroupModel,    # Container for multi-object files (e.g. 3MF, FBX, GLB, BLEND)
    TriangleMeshSDF,   # Exact triangle mesh signed distance evaluator
    compute_mesh_sdf,  # Function to compute SDF on any mesh
)
```

### 9.1 `FileModel`
Polymorphic factory that detects file extension and contents:
- Returns `FileGroupModel` if the file contains multiple objects (e.g. 3MF with multiple parts, GLTF with multiple nodes, Blender collections).
- Returns `MeshFileModel` if the file contains a single 3D mesh.
- Returns `SceneFileModel` if the file is a Python CAD script (`.py`).

#### Constructor Signature
```python
FileModel(
    file_path: Union[str, Path],
    position: Optional[Union[Sequence[float], np.ndarray]] = None,
    rotation: Optional[Union[Sequence[float], np.ndarray]] = None,
    scale: Optional[Union[float, Sequence[float], np.ndarray]] = None,
    color: Optional[Tuple[int, int, int, int]] = None,
    visible: bool = True,
    name: Optional[str] = None,
    is_watertight: Optional[bool] = None,
    user_data: Any = None,
    **kwargs: Any,
) -> Union[MeshFileModel, SceneFileModel, FileGroupModel]
```

#### Parameters:
- `file_path`: Path to the CAD file (STL, OBJ, 3MF, PLY, GLB, GLTF, BLEND, or PY). Relative paths automatically search:
  1. Exact path relative to caller script directory (`__file__`).
  2. Relative to current working directory (`Path.cwd()`).
  3. Absolute system path.
- `position`: `[x, y, z]` translation offset in millimeters (default: `(0, 0, 0)`).
- `rotation`: Rotation orientation specified as `[rx, ry, rz]` Euler angles in degrees, a 3x3 rotation matrix, or a 4-element quaternion.
- `scale`: Scale factor, either uniform float (e.g. `2.0`) or non-uniform 3-element sequence `[sx, sy, sz]`.
- `color`: RGBA integer tuple `(0..255, 0..255, 0..255, 0..255)` to override mesh color.
- `visible`: Whether the object is rendered in viewport and exported.
- `name`: Identifier name (defaults to file stem or file part name).
- `is_watertight`: Optional bool override for SDF inside/outside sign calculation. `None` auto-detects manifold watertightness via ray-cast parity.

#### Methods & Properties:
- `.file_path`: Resolved `Path` to the file on disk.
- `.children`: For `FileGroupModel`, list of child `MeshObject` instances (e.g., individual bodies in a 3MF file).
- `.bounding_box`: Returns `(min_corner, max_corner, dimensions)` in millimeters.
- `.translate(dx, dy, dz)`: In-place or chained translation.
- `.rotate_x(deg)`, `.rotate_y(deg)`, `.rotate_z(deg)`: Chained rotations in degrees.
- `.scale_mesh(factor)`: Uniform scaling.
- `.signed_distance(points)`: Evaluates exact Euclidean signed distance for `(N, 3)` query coordinates.
- `.difference(other)`, `.union(other)`, `.intersect(other)`: Full 2-manifold CSG boolean operations backed by Manifold3D.

### 9.2 Exact Triangle Mesh Signed Distance Field (`TriangleMeshSDF`)
For 3D files that do not natively provide analytic SDF representations, `cad` evaluates exact triangle mesh distances:
- **Exact Euclidean Distance**: Implements 7-region Voronoi triangle projection (Ericson Real-Time Collision Detection) accelerated by `scipy.spatial.cKDTree`.
- **Watertight Sign Determination**: For closed/watertight models, uses ray-surface intersection parity with robust edge perturbation to determine interior points (negative distance, $< 0$) vs exterior points (positive distance, $> 0$).
- **Open / Non-watertight Meshes**: Evaluates unsigned distance $\ge 0$ (distance to nearest triangle surface).
- **GPU / Batch Queries**: Evaluates tens of thousands of query points per second with vectorized NumPy and KDTree acceleration.

```python
from cad.core.sdf import TriangleMeshSDF, compute_mesh_sdf

# Direct query
sdf_evaluator = TriangleMeshSDF(vertices, faces)
distances = sdf_evaluator.signed_distance(query_points_n3)  # Returns (N,) float32

# Or via function
distances = compute_mesh_sdf(mesh_or_file_model, query_points_n3)
```

---

## 10. Cavity Detection, Plugs & Mesh Solidification

### 10.1 `detect_hollow_spaces(model, axis="Z", step=0.5, min_volume=50.0, min_coord=None, max_coord=None, algorithm="manifold", auto_cap=False) -> List[CavityInfo]`
Primary topological engine for identifying enclosed hollow void spaces and synthesizing watertight 3D solid plug meshes.

#### Parameters:
- `model`: Input 3D entity (`MeshObject`, `CADPart`, `FileModel`, or `ObjectGroup`).
- `axis`: Slicing/boundary scan axis (`"Z"`, `"X"`, `"Y"`). Default: `"Z"`.
- `step`: Layer slicing step increment in millimeters for slice-based algorithms (default: `0.5`).
- `min_volume`: Minimum cavity volume threshold in mm³ to filter numerical noise (default: `50.0`).
- `min_coord`: Optional lower bound coordinate cutoff along `axis` in mm.
- `max_coord`: Optional upper bound coordinate cutoff along `axis` in mm.
- `algorithm`: Cavity detection strategy (`"manifold"` or `CavityAlgorithm.MANIFOLD`, `"linear_slice"` or `CavityAlgorithm.LINEAR_SLICE`, `"step_slice"` or `CavityAlgorithm.STEP_SLICE`). Default: `"manifold"`.
- `auto_cap`: When `True` in manifold mode, automatically caps boundary openings at `max_coord`/`min_coord` with bounding geometry. Set `False` when using custom perimeter patch seals.

#### Returns:
List of `CavityInfo` instances for each detected enclosed cavity.

---

### 10.2 `CavityAlgorithm` Enum
```python
from cad.core.analysis.topology import CavityAlgorithm

class CavityAlgorithm(str, Enum):
    MANIFOLD = "manifold"         # Exact 2-manifold B-Rep negative shell decomposition
    LINEAR_SLICE = "linear_slice" # 1st-order linear ruled loft between layer polygon differences
    STEP_SLICE = "step_slice"     # 0th-order staircase extrusion with micro-overlap buffering
```

---

### 10.3 Declarative SDF Cavity Operators & Chaining
Operators configure `SDFGroup` nodes to execute cavity detection, plugging, and solidifying dynamically:

```python
from cad.scene import SDFGroup, SolidifyOp, CavitiesOp, PlugOp, UnionOp, Axis

# 1. Solidify Operator
solid_op = SolidifyOp(
    axis=Axis.Z,
    max_z=16.8,
    min_volume=500.0,
    step=0.4,
    algorithm="manifold",
    auto_cap=False,
)

# 2. Plug / Cavities Operator (extracts only the plug without merging)
plug_op = PlugOp(
    axis=Axis.Z,
    max_z=16.8,
    min_volume=500.0,
    step=0.4,
    algorithm="manifold",
    auto_cap=False,
)

# 3. Composite Chaining via '+' operator
composite_op = UnionOp() + solid_op
multi_part_plug_op = UnionOp() + plug_op

# 4. Multi-part SDFGroup node
assembly = SDFGroup(
    name="Solidified_Assembly",
    objects=[base_mesh, bottom_seal, feet_seal],
    op=composite_op,
)
```

---

### 10.4 `CavityInfo` Dataclass
Represents diagnostic telemetry and 3D geometry for an isolated void cavity.

#### Attributes:
- `index: int` — 1-based cavity index.
- `volume: float` — Exact volume in mm³.
- `bounds: Tuple[Tuple[float, float, float], Tuple[float, float, float]]` — Min and max `((min_x, min_y, min_z), (max_x, max_y, max_z))` in mm.
- `centroid: Tuple[float, float, float]` — Center of mass coordinates `(cx, cy, cz)`.
- `mesh: CADPart` / `.part: CADPart` — Watertight 3D solid plug mesh matching the cavity shape.
- `is_watertight: bool` — Watertightness status of the synthesized plug.
- `to_dict() -> Dict[str, Any]` — Serializes cavity telemetry for JSON reporting.

---

### 10.5 Hole Sealing & Polygon Winding Requirements
When authoring custom patch plates to seal leak holes into cavities without obstructing intentional sockets:
1. Use `shapely.geometry.Polygon` to define patch perimeters.
2. **MANDATORY**: Apply Counter-Clockwise (CCW) winding order:
   ```python
   from shapely.geometry.polygon import orient
   poly_ccw = orient(poly, sign=1.0)
   ```
   *Manifold3D strictly requires positive orientation for planar polygon faces. Clockwise polygons cause inverted surface normals or boolean union failures.*
3. Extrude using `ExtrusionModel(sketch=poly_ccw, height=thickness)` and wrap in `CADPart(vertices, faces, name="Patch_Name")`.

---

### 10.6 Legacy Helper Functions
- `detect_cavities(model, axis="Z", step=0.5, min_volume=50.0)` — Wrapper delegating to `detect_hollow_spaces`.
- `extract_cavity(model, direction=(0,0,-1), height=None, close_internal_holes=True, buffer_overlap=0.0) -> CADPart` — Underside cavity extractor.
- `fill_cavity(model, direction=(0,0,-1), height=None, close_internal_holes=True, buffer_overlap=0.0) -> CADPart` — Penetrating fusion cavity fill.
- `fuzzy_union(a, b, overlap=0.0, name=None) -> CADPart` — Boundary-buffered boolean fusion.
- `remove_floating_slivers(model, min_volume=1.0) -> CADPart` — Prunes disconnected debris.

---

## 11. Autodesk FBX Export & Import (`cad.core.io.fbx`)

Pure-Python, zero-dependency Binary FBX (7.1–7.7, default 7.4) and ASCII FBX exporter/importer supporting single meshes, multi-body assemblies, unit scaling (`"mm"`, `"cm"`, `"m"`, `"inch"`, `"ft"`), RGBA materials, `Bone` (`LimbNode`) hierarchies, and `SkinBinding` (`Skin` / `Cluster`) deformers:

```python
from cad.scene import CADExporter, FileModel
from cad.core.io.fbx import export_fbx, load_fbx, export_fbx_to_bytes, load_fbx_from_bytes

# Export via CADExporter (or export_fbx)
CADExporter.export(model, "output/model.fbx", unit="mm", ascii=False, compress=True)
CADExporter.export(model, "output/model_ascii.fbx", file_format="fbx_ascii")

# Import via FileModel (or load_fbx)
loaded = FileModel("output/model.fbx")
# Per-material partitions & disconnected mesh islands (eyeballs, teeth, skin, hair)
eye_mask = loaded.get_material_vertex_mask("eyeball")
islands = loaded.split_islands()
islands_summary = loaded.get_islands_info()
# Or split multi-material FBX into separate MeshObjects automatically
split_group = FileModel("output/model.fbx", split_by_material=True)
```

---

## 12. Skeletal Rigging, Geodesic Skinning & Analysis (`Bone`, `compute_bone_weights`, `slice_center`, `scan_sections`, `verify_rig`)

Hierarchical bone chains, world-space joint placement, relative pose offsets, vectorized/geodesic skinning, and anatomy/rig verification (see the `cad-rigging` skill for full details):

```python
from cad.scene import Bone, SkinBinding, SkinnedMesh, compute_bone_weights
from cad.core.analysis import slice_center, scan_sections, verify_rig

# 1. Inspect mesh structure & center joints inside limb cross-sections
scan = scan_sections(char_mesh, axis="Z", num_slices=24)
wrist_center = slice_center(char_mesh, point=[62.0, -8.0, 96.0], normal="Z").centroid

# 2. Place bones directly from world (head, tail) coordinates
root = Bone.from_points("Shoulder_L", [18.0, 0.0, 140.0], [42.0, -3.0, 116.0], radius=2.5)
elbow = root.add_child_bone_world("Forearm_L", [42.0, -3.0, 116.0], wrist_center, radius=2.0)

# 3. Compute mesh-surface geodesic skinning weights (prevents finger/torso bleed)
bones = root.skeleton_bones
W = compute_bone_weights(
    char_mesh,
    bones,
    method="geodesic",
    power=4.0,
    max_influences=4,
    isolate_sides=True,
    smooth_iters=2,
)
root.skin(char_mesh, bones=bones, weights=W, skin_method="dual_quaternion")

# 4. Pose via non-cumulative rest-relative offsets & reset cleanly
elbow.set_pose_offset(45.0, 0.0, 0.0)
root.reset_pose()

# 5. Quantitatively verify bone containment, symmetry, and skin weights
report = verify_rig(rig_group)
assert report.passed
```

---

## 13. OpenCascade B-rep Kernel & STEP / IGES / BREP I/O (`BRepObject`, `cad.core.brep`, `cad.core.io.brep_io`)

Requires optional `cadquery-ocp` (`OCP`). Analytic primitives (`BoxModel`, `SphereModel`, `CylinderModel`, `ConeModel`, `TorusModel`, `CapsuleModel`, `WedgeModel`, `RegularPrismModel`, `RoundedBoxModel`) and modeling operations (`ExtrusionModel`, `RevolveModel`, `SweepModel`, `LoftModel`) override `.to_brep()` to emit exact analytic OpenCascade solids; generic meshes and SDFs fall back to manifold component-aware sewing (`mesh_to_brep`).

```python
from cad.core.brep import HAS_OCP, BRepObject, BRepPoint, BRepEdge, BRepPlane
from cad.core.io.brep_io import (
    export_step, load_step, export_step_to_bytes, load_step_from_bytes,
    export_iges, load_iges, export_iges_to_bytes, load_iges_from_bytes,
    export_brep, load_brep, export_brep_to_bytes, load_brep_from_bytes,
)
from cad.scene import BoxModel, CylinderModel, SDFGroup, DifferenceOp, EvaluationPath

# 1. Exact B-rep conversion, edge fillets/chamfers, and curvature-adaptive triangulation
box_b = BoxModel(30.0, 20.0, 15.0).to_brep()
filleted = box_b.fillet(2.0)                             # all edges, or edges=box_b.edges()[:4]
chamfered = box_b.chamfer(1.5, edges=box_b.edges()[:2])
verts, faces = filleted.triangulate(resolution=32, linear_deflection=None, angular_deflection=0.2)

# 2. Exact B-rep booleans (direct methods or via SDFGroup with EvaluationPath.BREP / AUTO)
cyl_b = CylinderModel(radius=5.0, height=20.0).to_brep()
cut_direct = filleted.boolean_difference(cyl_b)
cut_group = SDFGroup("Cut", objects=[filleted, cyl_b], op=DifferenceOp(), path=EvaluationPath.BREP)

# 3. Dual B-rep -> SDF conversion
sdf_fast = filleted.to_sdf(mode="approximate")           # fast TriangleMeshSDF for grid evaluation
sdf_exact = filleted.to_sdf(mode="precise")              # exact OCCT BRepExtrema + solid classifier

# 4. Exact CAD interchange I/O
export_step(cut_group, "output/part.step")               # XCAF: hierarchy, names, rigid transforms, sRGB colors
export_iges(cut_group, "output/part.iges")               # XCAF + IGES Type 186 MSBO: flat part names & colors
export_brep(cut_group, "output/part.brep")               # Native OCCT topology only (no names or colors)
loaded = load_step("output/part.step")
```




