# SDF Function Objects (`SDFModel`)

`SDFModel` (also aliased as `SDFObject` in `cad.core.sdf`) lets you turn **any mathematical Signed Distance Function** `f(x, y, z) -> float` into a closed, watertight 3D `MeshObject` — unlocking shapes that are difficult or impossible to build from standard primitives alone: gyroid/TPMS lattices, twisted organic sculptures, domain-warped columns, hollowed shells, and procedural math surfaces.

![Three arbitrary complex solids created directly with SDFModel: Gyroid TPMS Lattice Cube (left), Twisted 6-Fluted Column (center), and Hollow Organic Pod (right)](../../images/features/sdf_function_objects.png)

---

## How `SDFModel` Works

1. You supply a **vectorized NumPy callback** `sdf_func(points)` that takes an `(N, 3)` array of local `(x, y, z)` millimeter coordinates and returns an `(N,)` array of signed distances (`< 0` inside, `0` on surface, `> 0` outside).
2. You specify a **`bounding_box = ((min_x, min_y, min_z), (max_x, max_y, max_z))`** enclosing the solid with a small positive margin (`1–2 mm`) so the extracted surface closes cleanly.
3. `SDFModel` evaluates the field on a 3D grid (`SDFMesher`), extracts the `d = 0` iso-surface, optionally simplifies flat/sliver triangles (`simplify=True`), and exposes the result as a first-class `MeshObject` that supports transforms, exact CSG booleans (`.union()`, `.difference()`), `SDFGroup` blending, and STL/3MF export.

---

## Constructor & Parameters

```python
from cad.core.sdf import SDFModel

obj = SDFModel(
    sdf_func=my_sdf,
    bounding_box=((-20, -20, -20), (20, 20, 20)),
    gradient_func=None,
    resolution=48,
    origin_mode="ground",
    simplify=True,
    name="CustomSDF",
    color=(75, 165, 235, 255),
)
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `sdf_func` | `Callable[[np.ndarray], float \| np.ndarray]` | *(required)* | Vectorized signed distance callback accepting `(N, 3)` (or `(3,)`) local coordinates in mm and returning signed distances (`< 0` inside, `> 0` outside). |
| `bounding_box` | `((min_x, min_y, min_z), (max_x, max_y, max_z))` | *(required)* | Axis-aligned sampling domain in local mm. Always pad `1–2 mm` beyond the outer surface so the boundary is strictly positive (`d > 0`). |
| `gradient_func` | `Optional[Callable]` | `None` | Optional analytical gradient $\nabla d(x, y, z)$ callback for ultra-crisp normals; if omitted, central-difference numerical gradients are computed automatically. |
| `resolution` | `int \| Tuple[int, int, int]` | `32` | Meshing grid resolution per axis (or explicit `(Nx, Ny, Nz)` tuple). Use `32` for fast drafts and `52–80` for intricate lattices or fine organic detail. |
| `origin_mode` | `OriginMode \| str` | `"center"` | `"center"` keeps the raw local coordinates as evaluated; `"ground"` shifts the extracted mesh so its lowest vertex sits flush at `Z = 0`. |
| `simplify` | `bool` | `True` | Automatically merges tiny edges, sliver triangles, and coplanar faces after meshing. Set `simplify=False` if you want raw uniform meshing on thin lattices. |
| `simplifier` | `Optional[MeshSimplifier]` | `None` | Custom `MeshSimplifier` instance when tuning simplification tolerances. |
| `name` | `str` | `"SDFObject"` | Display name in the Scene Explorer tree. |
| `color` | `Tuple[int, int, int, int]` | `(64, 150, 240, 255)` | RGBA display color (`0–255`). |

---

## Building Arbitrary Complex Shapes

### Example 1 — Gyroid TPMS Lattice Cube

Triply Periodic Minimal Surfaces (TPMS) like the **Gyroid** ($\sin x \cos y + \sin y \cos z + \sin z \cos x = 0$) are widely used in 3D-printed lightweight infills, heat exchangers, and acoustic panels. Intersecting a thickened gyroid sheet with a rounded box takes just a few lines:

```python
import numpy as np
from cad.core.sdf import SDFModel


def gyroid_cube_sdf(pts: np.ndarray) -> np.ndarray:
    p = np.atleast_2d(pts)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Rounded box envelope (half-extents 13 mm, corner radius 2 mm)
    q = np.abs(p) - np.array([11.0, 11.0, 11.0], dtype=np.float32)
    d_box = np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.max(q, axis=-1), 0.0) - 2.0

    # Thickened Gyroid sheet (wavelength 12 mm)
    k = 2.0 * np.pi / 12.0
    g = np.sin(k * x) * np.cos(k * y) + np.sin(k * y) * np.cos(k * z) + np.sin(k * z) * np.cos(k * x)
    d_gyroid = (np.abs(g) - 0.35) / k

    # Intersection: max(d_box, d_gyroid)
    return np.maximum(d_box, d_gyroid)


gyroid = SDFModel(
    sdf_func=gyroid_cube_sdf,
    bounding_box=((-15, -15, -15), (15, 15, 15)),
    resolution=56,
    origin_mode="ground",
    simplify=False,
    name="GyroidCube",
    color=(75, 165, 235, 255),
)
```

---

### Example 2 — Domain Warping & Continuous Twist

With SDFs, **warping the input coordinates `(x, y, z)`** before evaluating a simple shape bends, twists, or repeats it smoothly with zero mesh tearing:

```python
import numpy as np
from cad.core.sdf import SDFModel


def twisted_fluted_column_sdf(pts: np.ndarray) -> np.ndarray:
    p = np.atleast_2d(pts)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Domain warp: continuously rotate (x, y) as a function of Z height
    twist = 0.09 * z
    c, s = np.cos(twist), np.sin(twist)
    rx = c * x - s * y
    ry = s * x + c * y

    # 6-lobed fluted polar silhouette with an organic waist bulge
    r = np.hypot(rx, ry)
    theta = np.arctan2(ry, rx)
    base_r = 9.0 + 3.2 * np.sin((z + 14.0) * np.pi / 28.0)
    flute = 2.0 * np.cos(6.0 * theta)

    d_radial = (r - (base_r + flute)) * 0.7  # Lipschiz factor <= 1 keeps distance well-behaved
    d_z = np.abs(z) - 14.0
    return np.maximum(d_radial, d_z)


column = SDFModel(
    sdf_func=twisted_fluted_column_sdf,
    bounding_box=((-16, -16, -16), (16, 16, 16)),
    resolution=52,
    origin_mode="ground",
    simplify=False,
    name="TwistedFlutedColumn",
    color=(230, 155, 70, 255),
)
```

---

### Example 3 — Shelling (`abs(d) - t`), Ripples & Multi-Axis Cutouts

Taking `np.abs(d) - half_thickness` instantly turns **any solid SDF** into a uniform-wall hollow shell — and subtracting cylinders (`np.maximum(d_shell, -d_holes)`) opens clean windows into the interior:

```python
import numpy as np
from cad.core.sdf import SDFModel


def hollow_organic_pod_sdf(pts: np.ndarray) -> np.ndarray:
    p = np.atleast_2d(pts)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Organic rippled sphere
    r = np.linalg.norm(p, axis=-1)
    ripple = 1.6 * np.sin(0.35 * x) * np.sin(0.35 * y) * np.sin(0.35 * z)
    d_outer = r - 13.0 + ripple

    # Convert solid into a 3.0 mm thick hollow shell (half_thickness = 1.5 mm)
    d_shell = np.abs(d_outer) - 1.5

    # Cut circular windows along X, Y, and Z axes
    d_holes = np.minimum(
        np.minimum(np.hypot(y, z) - 5.5, np.hypot(x, z) - 5.5),
        np.hypot(x, y) - 5.5,
    )
    return np.maximum(d_shell, -d_holes)


pod = SDFModel(
    sdf_func=hollow_organic_pod_sdf,
    bounding_box=((-16, -16, -16), (16, 16, 16)),
    resolution=56,
    origin_mode="ground",
    simplify=False,
    name="HollowOrganicPod",
    color=(100, 200, 150, 255),
)
```

---

### Example 4 — Combining `SDFModel` With Noise & Standard Primitives

Every `SDFModel` is a full `MeshObject` with an exact `signed_distance_local()`, so you can:

1. **Sample any `NoiseGenerator`** (`FBMNoise`, `SimplexNoise`, `VoronoiNoise`) inside your `sdf_func` via `noise.generate3d(x, y, z)`.
2. **Smooth-blend it with standard primitives** inside an `SDFGroup`, or run exact Manifold3D CSG booleans (`.difference()`, `.union()`).

```python
import numpy as np
from cad.core.noise_generator import FBMNoise, SimplexNoise
from cad.core.sdf import SDFModel, SDFGroup, SmoothUnionOp
from cad.scene import CylinderModel

noise = FBMNoise(SimplexNoise(scale=12.0, seed=7), octaves=3)


def asteroid_sdf(pts: np.ndarray) -> np.ndarray:
    p = np.atleast_2d(pts)
    r = np.linalg.norm(p, axis=-1)
    bump = 3.0 * noise.generate3d(p[:, 0], p[:, 1], p[:, 2])
    return r - 18.0 + bump


asteroid = SDFModel(asteroid_sdf, bounding_box=((-24, -24, -24), (24, 24, 24)), resolution=48)
pedestal = CylinderModel(10.0, 14.0).translate(0.0, 0.0, -18.0)

# Smoothly fuse the procedural SDFModel onto a standard CylinderModel pedestal
sculpture = SDFGroup([asteroid, pedestal], operation=SmoothUnionOp(k=3.5), voxel_size=0.5)
```

---

## Best Practices & Performance Tips

- **Always vectorize with NumPy**: `SDFMesher` passes tens of thousands of points at once (`(N, 3)`). Avoid Python `for` loops inside `sdf_func`.
- **Pad `bounding_box` by `1–2 mm`**: If the solid touches or exceeds `bounding_box`, the mesher cannot close the outer wall cleanly.
- **Keep distances roughly Lipschitz-1** ($|\nabla d| \approx 1$): When scaling or warping space (like a twist or periodic gyroid), divide by the frequency/stretch factor (`(np.abs(g) - t) / k`) so wall thickness stays in real millimeters.
- **Cache expensive high-resolution `SDFModel` builders** with [`@memoize_geometry`](../projects-and-scenes/caching.md) so scene reloads stay instantaneous.
