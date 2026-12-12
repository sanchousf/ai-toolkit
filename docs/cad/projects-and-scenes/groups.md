# `ObjectGroup` vs. `SDFGroup`

Both `ObjectGroup` and `SDFGroup` hold a list of child 3D objects, but they serve different purposes:

| Feature | `ObjectGroup` | `SDFGroup` |
| :--- | :--- | :--- |
| **Purpose** | Hierarchical container / multi-part assembly | Volumetric CSG/SDF combiner producing one fused solid |
| **Children in Viewport** | Remain **separate selectable objects** with their own colors, transforms, and visibility toggles | Evaluated together through an `SDFOperation` (`UnionOp`, `SmoothUnionOp`, `DifferenceOp`, `SolidifyOp`, etc.) into a single watertight mesh |
| **Exploded View** | Supports interactive exploded view in assemblies | Single unified mesh (cannot explode fused children) |
| **Best For** | Multi-part assemblies (enclosure + lid + screws), diorama scenes, organizing sub-assemblies | Smooth organic fillets (`SmoothUnionOp`), volumetric cutouts (`SmoothDifferenceOp`), hollow cavity solidification (`SolidifyOp`) |

## Example

```python
from cad.scene import BoxModel, CylinderModel, SphereModel, ObjectGroup
from cad.core.sdf import SDFGroup, SmoothUnionOp

# ObjectGroup: keeps parts separate and individually selectable
assembly = ObjectGroup(
    [
        BoxModel(40, 40, 10, color=(70, 130, 210, 255), name="Base"),
        CylinderModel(6, 20, position=(0, 0, 15), color=(220, 160, 60, 255), name="Pin"),
    ],
    name="MyAssembly",
)

# SDFGroup: smoothly fuses children into one organic watertight mesh
blended = SDFGroup(
    [
        BoxModel(30, 30, 10),
        SphereModel(12, position=(0, 0, 8)),
    ],
    operation=SmoothUnionOp(k=4.0),
    voxel_size=0.4,
    name="BlendedBody",
)
```

![Comparison of ObjectGroup (separate selectable parts on the left) vs. SDFGroup with SmoothUnionOp (fused organic solid on the right)](../../images/features/object_vs_sdf_group.png)

For a deep dive into every SDF operator, see [Signed Distance Fields (SDF)](../sdf/index.md).
