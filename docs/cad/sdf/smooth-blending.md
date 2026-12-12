# Smooth Blending & Morphing Operators

Polynomial smooth SDF operators replace sharp boolean creases with continuous organic fillets controlled by a **blend radius `k`** (in millimeters).

## `SmoothUnionOp(k=4.0)`

Blends two or more overlapping or nearby solids together with a smooth concave fillet of radius `k` mm (like molten clay or cast metal).

- **`k = 0`**: Identical to sharp `UnionOp`.
- **`k = 2.0–6.0`**: Natural organic fillet at the junction between limbs, rocks, or brackets.

```python
from cad.core.sdf import SDFGroup, SmoothUnionOp
from cad.scene import CylinderModel, SphereModel

organic_joint = SDFGroup(
    [
        CylinderModel(8, 40, position=(0, 0, 0)),
        SphereModel(12, position=(0, 0, 20)),
    ],
    operation=SmoothUnionOp(k=5.0),
    voxel_size=0.35,
)
```

---

## `SmoothDifferenceOp(k=3.0)`

Subtracts children 1+ from child 0 while smoothly rounding the lip of the cutout by `k` mm — ideal for ergonomic finger recesses, rounded sockets, or sculpted craters.

```python
from cad.core.sdf import SDFGroup, SmoothDifferenceOp
from cad.scene import BoxModel, SphereModel

dish = SDFGroup(
    [BoxModel(50, 50, 15), SphereModel(22, position=(0, 0, 18))],
    operation=SmoothDifferenceOp(k=4.0),
    voxel_size=0.4,
)
```

---

## `SmoothIntersectionOp(k=3.0)`

Computes the intersection of children while rounding the sharp boundary edges where their surfaces meet by `k` mm (useful for softly chamfering a solid against a bounding sphere or box).

```python
from cad.core.sdf import SDFGroup, SmoothIntersectionOp
from cad.scene import BoxModel, SphereModel

soft_die = SDFGroup(
    [BoxModel(30, 30, 30), SphereModel(21)],
    operation=SmoothIntersectionOp(k=3.0),
    voxel_size=0.4,
)
```

---

## `BlendOp(factor=0.5)`

Linearly interpolates (morphs) between two SDFs:

$$d_{\text{blend}}(p) = (1 - t)\,d_1(p) + t\,d_2(p)$$

- **`factor = 0.0`**: Purely child 0.
- **`factor = 0.5`**: Halfway morph between child 0 and child 1 (e.g., squircle / rounded cube between a `BoxModel` and `SphereModel`).
- **`factor = 1.0`**: Purely child 1.

```python
from cad.core.sdf import SDFGroup, BlendOp
from cad.scene import BoxModel, SphereModel

squircle = SDFGroup(
    [BoxModel(30, 30, 30), SphereModel(18)],
    operation=BlendOp(factor=0.5),
    voxel_size=0.4,
)
```

![Smooth SDF operators: SmoothUnionOp organic joint (left), SmoothDifferenceOp dish (center), and BlendOp squircle (right)](../../images/features/sdf_smooth_blend.png)
