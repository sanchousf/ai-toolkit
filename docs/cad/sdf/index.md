# Signed Distance Fields (SDF)

## What Is a Signed Distance Field?

A **Signed Distance Field (SDF)** is a mathematical function $d(x, y, z)$ that returns the **shortest distance** from any point in 3D space to the surface of a solid, with a sign indicating whether the point is inside or outside:

- **$d(p) < 0$** — The point $p$ is **inside** the solid.
- **$d(p) = 0$** — The point $p$ lies **exactly on the surface** (the zero iso-surface).
- **$d(p) > 0$** — The point $p$ is **outside** the solid.

```mermaid
flowchart LR
    Shapes["Primitives / Imported Meshes (TriangleMeshSDF)"] --> Ops["SDF Operators (Union, SmoothUnion, Solidify, ...)"]
    Ops --> Field["Continuous 3D Scalar Field d(x,y,z)"]
    Field --> Mesher["Marching Cubes / Dual Contouring"]
    Mesher --> Watertight["Watertight 2-Manifold Mesh"]
```

## Why Use SDFs in 3D CAD?

1. **Organic Smooth Blending**: Unlike traditional B-Rep/mesh booleans that leave razor-sharp seams, SDFs can smoothly fillet and blend arbitrary complex shapes together with a single radius parameter `k` (`SmoothUnionOp`, `SmoothDifferenceOp`).
2. **Always Watertight Output**: Extracting the $d = 0$ iso-surface via **Marching Cubes** or **Dual Contouring** guarantees a closed, watertight 2-manifold mesh — even when combining messy or intersecting inputs.
3. **Universal Mesh Support (`TriangleMeshSDF`)**: Any imported STL/OBJ/3MF/FBX mesh (`FileModel`) can be evaluated as an exact Euclidean SDF and blended seamlessly with analytical primitives.
4. **Cavity Detection & Solidification**: SDF groups also power declarative cavity plugging (`SolidifyOp`, `PlugOp`, `CavitiesOp`).

## Choosing Between Exact CSG (`--merge`) vs. SDF (`SDFGroup`)

| Use Case | Recommended Approach |
| :--- | :--- |
| Crisp mechanical parts, screw holes, sharp edges | **Exact CSG** (`Manifold3D` / `.union()` / `.difference()` / `--merge`) — zero voxelization, instant, exact faces |
| Organic fillets, sculpted blends, gyroids, smooth transitions | **`SDFGroup`** with `SmoothUnionOp` / `SmoothDifferenceOp` / `BlendOp` (set `voxel_size` to `0.2–0.5 mm`) |

## In This Section

- **[SDF Function Objects (`SDFModel`)](function-objects.md)** — Build arbitrary complex solids (gyroids, twisted columns, hollow shells, noise-sculpted forms) directly from vectorized Python/NumPy SDF callbacks.
- **[Boolean Operators](booleans.md)** — `UnionOp`, `DifferenceOp`, `IntersectionOp`.
- **[Smooth Blending & Morphing](smooth-blending.md)** — `SmoothUnionOp`, `SmoothDifferenceOp`, `SmoothIntersectionOp`, `BlendOp`.
- **[Cavity & Solidification Operators](cavities.md)** — `SolidifyOp`, `CavitiesOp`, `PlugOp`, and `CompositeOp` operator chains.
