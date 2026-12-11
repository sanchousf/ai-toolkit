# SDF Boolean Operators

Standard CSG boolean operators combine child SDFs sharply (zero blend radius) inside an `SDFGroup`.

## `UnionOp`

Combines all child shapes into a single solid:

$$d_{\text{union}}(p) = \min\big(d_1(p),\, d_2(p),\, \dots\big)$$

- **Effect**: A point is inside the result if it is inside **any** child.
- **When to use**: Fusing multiple overlapping parts into one continuous watertight body.

```python
from cad.core.sdf import SDFGroup, UnionOp
from cad.scene import BoxModel, SphereModel

group = SDFGroup(
    [BoxModel(30, 30, 10), SphereModel(12, position=(0, 0, 8))],
    operation=UnionOp(),
    voxel_size=0.4,
)
```

---

## `DifferenceOp`

Subtracts all subsequent children ($d_2, d_3, \dots$) from the **first** child ($d_1$):

$$d_{\text{diff}}(p) = \max\big(d_1(p),\, -d_2(p),\, -d_3(p),\, \dots\big)$$

- **Effect**: Carves cavities, pockets, or cutouts out of the base shape.
- **Order matters**: Child 0 is the positive base; children 1+ are negative cutters.

```python
from cad.core.sdf import SDFGroup, DifferenceOp
from cad.scene import BoxModel, CylinderModel

hollow = SDFGroup(
    [BoxModel(40, 40, 20), CylinderModel(10, 30)],
    operation=DifferenceOp(),
    voxel_size=0.4,
)
```

---

## `IntersectionOp`

Keeps only the overlapping volume shared by **every** child:

$$d_{\text{inter}}(p) = \max\big(d_1(p),\, d_2(p),\, \dots\big)$$

- **Effect**: Trims a complex shape to fit inside a bounding envelope (e.g., cropping terrain to a circular base or beveled prism).

```python
from cad.core.sdf import SDFGroup, IntersectionOp
from cad.scene import BoxModel, SphereModel

rounded_cube = SDFGroup(
    [BoxModel(30, 30, 30), SphereModel(20)],
    operation=IntersectionOp(),
    voxel_size=0.4,
    name="RoundedCube",
)
```

![SDF Boolean operators rendered side by side: UnionOp (left), DifferenceOp (center), and IntersectionOp (right)](../../images/features/sdf_booleans.png)
