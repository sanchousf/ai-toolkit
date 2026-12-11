# Cavity, Solidification & Composite Operators

`cad.core.sdf` provides declarative operators for detecting, extracting, and sealing enclosed interior hollow voids — and for chaining multiple operators in sequence.

## `SolidifyOp`

Detects enclosed internal hollow cavities in a mesh or assembly and turns them solid so the exported part slices without trapped air pockets.

### Two Approaches to Solidification

1. **Inverted-Volume Removal (`algorithm="manifold"`)** — *Exact B-Rep*:

    - Decomposes the 2-manifold mesh to detect enclosed **inverted-normal (negative-volume) interior shells** and removes/fills those void volumes directly.
    - **Pros**: Exact geometry with zero approximation or layer stepping. Best for clean watertight/manifold models.

2. **Layer Slicing & Approximate Void-Filling Mesh** — *Slice-Based Approximation*:

    - Slices the model at regular increments (`step` mm) along `axis` (`"Z"`, `"X"`, or `"Y"`), detects interior hole contours on each cross-section, and synthesizes a positive plug mesh that approximately fills the emptiness before unioning it with the model.
    - **Pros**: Works even on organic, messy, or non-manifold meshes where exact negative-shell decomposition fails.
    - Provides **two approximation algorithms**:
        - **`linear_slice`** — Smooth **ruled lofts** (1st-order linear interpolation between consecutive slice hole contours), producing smooth sloped/organic fills.
        - **`step_slice`** — **Staircase step extrusions** (0th-order slab extrusion per slice), fastest and most robust on complex branching voids.

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `algorithm` | `"manifold"` | `"manifold"` (exact inverted-volume removal), `"linear_slice"` (smooth ruled loft approximation), or `"step_slice"` (staircase extrusion approximation) |
| `min_volume` | `50.0` | Ignore tiny cavities smaller than this volume (mm³) |
| `auto_cap` | `False` | Auto-cap open boundary ends along the scan axis (set `False` when preserving custom mounting sockets) |
| `axis` | `"Z"` | Slicing scan axis (`"Z"`, `"X"`, `"Y"`) |
| `step` | `0.5` | Layer slicing step in mm for `linear_slice` / `step_slice` |

```python
from cad.core.sdf import SDFGroup, UnionOp, SolidifyOp

# Combine shell + seal plate, then solidify the enclosed interior cavity
solid_base = SDFGroup(
    [hollow_shell, bottom_seal_plate],
    operation=UnionOp() + SolidifyOp(algorithm="manifold", min_volume=25.0),
)
```

---

## `PlugOp`

Extracts **only the positive watertight plug** of the detected interior void(s) without merging them back into the original shell.

- **Best for**: Casting cores, multi-material inserts, buoyancy/volume checks, or inspecting exactly what `SolidifyOp` will fill.

```python
from cad.core.sdf import SDFGroup, PlugOp
from cad.scene import BoxModel

hollow_box = BoxModel(40, 40, 30).difference(BoxModel(28, 28, 20).translate(0, 0, 5))
cavity_plug = SDFGroup([hollow_box], operation=PlugOp(algorithm="manifold", min_volume=10.0))
```

![Extracted positive interior cavity plug from PlugOp (left) alongside a cutaway of the hollow shell (right)](../../images/features/sdf_solidify_plug.png)

---

## `CavitiesOp`

Inspects and isolates detected interior hollow spaces as diagnostic meshes so you can visualize trapped voids directly in the 3D viewport.

```python
from cad.core.sdf import SDFGroup, CavitiesOp

detected_voids = SDFGroup([hollow_box], operation=CavitiesOp(algorithm="manifold"))
```

---

## `CompositeOp` (Operator Pipelines with `+`)

Any two SDF operators can be chained sequentially using `+` (creating a `CompositeOp` pipeline):

```python
pipeline = UnionOp() + SolidifyOp(algorithm="manifold")
```

In the interactive viewer's **Selected Object Properties → Properties & Operators** section, you can also add, reorder, tweak, or remove stages of a `CompositeOp` live.
