# Exact B-rep Modeling & STEP / IGES / BREP I/O

When the optional OpenCascade backend (`cadquery-ocp`) is installed, `cad` provides exact analytical **Boundary Representation (B-rep)** modeling alongside its triangle-mesh CSG and volumetric SDF kernels.

```bash
pip install "sanchousf-ai-toolkit-cad[brep]"
```

## Converting Primitives & Operations to `BRepObject`

`BRepObject` inherits from `MeshObject`, so it renders directly in the 3D viewport (via curvature-adaptive triangulation) and participates in `ObjectGroup` assemblies, `SDFGroup` booleans, and scene inspection (`💎` icon in the Scene Explorer).

Every analytic primitive (`BoxModel`, `SphereModel`, `CylinderModel`, `ConeModel`, `TorusModel`, `CapsuleModel`, `WedgeModel`, `RegularPrismModel`, `RoundedBoxModel`) and 2D-to-3D feature (`ExtrusionModel`, `RevolveModel`, `SweepModel`, `LoftModel`) overrides `.to_brep()` to build an exact OpenCascade solid. Generic triangle meshes and SDFs fall back to component-aware manifold sewing (`mesh_to_brep`).

```python
from cad.scene import BoxModel, CylinderModel, OriginMode

# Analytic B-rep solids
block = BoxModel(40.0, 30.0, 15.0, origin_mode=OriginMode.GROUND, name="Block", color=(52, 101, 164, 255)).to_brep()
bore = CylinderModel(radius=6.0, height=20.0, origin_mode=OriginMode.GROUND, name="Bore").to_brep()

# Curvature-adaptive triangulation (low-curvature planes stay coarse; curved fillets refine smoothly)
verts, faces = block.triangulate(resolution=32, angular_deflection=0.2)
```

## Exact Fillets, Chamfers & Booleans

```python
from cad.scene import SDFGroup, DifferenceOp, EvaluationPath

# Edge fillets & chamfers (all edges or a selected subset via block.edges())
filleted = block.fillet(2.5)
chamfered = block.chamfer(1.5, edges=block.edges()[:4])

# Exact B-rep boolean via SDFGroup (AUTO selects BREP when inputs are BRepObjects)
machined = SDFGroup(
    "MachinedBlock",
    objects=[filleted, bore],
    op=DifferenceOp(),
    path=EvaluationPath.BREP,
)
```

## Hybrid B-rep ↔ SDF Workflows

`BRepObject.to_sdf()` supports two evaluation modes:

- **`mode="approximate"`** *(default)* — builds a fast `TriangleMeshSDF` from the triangulated B-rep for high-speed 3D grid evaluation and smooth SDF blends.
- **`mode="precise"`** — evaluates exact signed distance against the OpenCascade B-rep boundary (`BRepExtrema_DistShapeShape` + `BRepClass3d_SolidClassifier`) for exact point queries.

See the built-in `brep_demo` and `brep_sdf_hybrid_demo` scenes in `cad/scenes/` for live interactive examples.

## STEP, IGES & Native BREP Export / Import

```python
from cad.scene import ObjectGroup, CADExporter, CADLoader

asm = ObjectGroup("DemoAssembly", objects=[machined])

# Export
CADExporter.export(asm, "output/assembly.step")   # XCAF: hierarchy, names, rigid transforms & sRGB colors
CADExporter.export(asm, "output/assembly.iges")   # XCAF + IGES Type 186 MSBO: flat part names & colors
CADExporter.export(asm, "output/assembly.brep")   # Native OCCT topology only

# Import (returns BRepObject or hierarchical ObjectGroup)
loaded = CADLoader.load("output/assembly.step")
```

| Format | Extensions | Hierarchy | Names | Colors | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **STEP** | `.step`, `.stp` | Full `ObjectGroup` tree | Exact | Exact sRGB (`COLOUR_RGB`) | Lossless CAD assembly exchange (SolidWorks, FreeCAD, Fusion, Onshape) |
| **IGES** | `.iges`, `.igs` | Flat assembly | Part names | Exact sRGB | Legacy CAD exchange (Type 186 Manifold Solid B-Rep) |
| **BREP** | `.brep`, `.brp` | Compound topology | Filename-based | None *(format spec)* | Direct OpenCascade debugging & lossless OCCT serialization |
