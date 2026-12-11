# Mesh Subdivision, Displacement & Edge Smoothing

## Increasing Polygon Density (`tessellate()`)

Procedural surface displacement moves existing mesh vertices along their surface normals. Low-poly primitives (like a `BoxModel` with 8 vertices or a coarse `RockModel`) need more vertices before fine detail can appear:

```python
from cad.core.presets import RockModel

rock = RockModel(radius=18.0, seed=4)
# Subdivide triangles until every edge is <= 1.2 mm
high_poly_rock = rock.tessellate(max_edge_length=1.2)
```

## Procedural Surface Displacement (`displace()`)

`MeshObject.displace(displacement, amplitude=..., mapping=...)` deforms a mesh surface using any `NoiseGenerator` or custom callable:

- **`mapping="local"`** *(or `"auto"`, recommended for closed 3D meshes)*: Samples `generate3d(x, y, z)` directly at each vertex's 3D local coordinates — completely seamless with zero UV distortion.
- **`mapping="planar"` / `"uv"`**: Samples `generate2d(u, v)` for planar textures, cloth weave, or embossed patterns.

```python
from cad.core.noise_generator import FBMNoise, SimplexNoise

fine_grain = FBMNoise(SimplexNoise(scale=4.0, seed=12), octaves=3)
detailed_rock = high_poly_rock.displace(fine_grain, amplitude=0.65, mapping="local")
```

## Selective Edge Smoothing (`smooth_edges()`)

`MeshObject.smooth_edges(angle_deg=..., cos_ramp_width=..., keep_flat_bottom=True)` selectively softens sharp dihedral creases while preserving flat build-plate bottoms and crisp intentional features.

```python
# Soften sharp creases while keeping the flat bottom flush for 3D printing
smoothed_rock = detailed_rock.smooth_edges(angle_deg=35.0, keep_flat_bottom=True)
```

![Comparison of a coarse RockModel (left) vs. tessellated and 3D-noise displaced rock (right)](../../images/features/displacement_rock.png)
