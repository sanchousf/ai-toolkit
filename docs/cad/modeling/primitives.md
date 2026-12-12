# Primitives, Presets & File Assets

## Core 3D Primitives (`cad.core.primitives`)

All primitives produce closed, watertight 2-manifold `MeshObject` solids in millimeters:

- **`BoxModel(length, width, height)`** & **`RoundedBoxModel(..., radius)`** — Rectangular blocks and filleted enclosures.
- **`CylinderModel(radius, height)`**, **`ConeModel`**, **`SphereModel`**, **`TorusModel`**, **`WedgeModel`**, **`RegularPrismModel`**.
- **[`TextModel(text, font_size, depth)`](text.md)** — Extruded 3D TrueType/OpenType text with SDF beveling, multi-line layout, and cross-platform font discovery.
- **`PolylineModel(points, radius)`** — 3D swept tubes and structural paths.
- **`HeightfieldModel`** — Watertight closed polar (circular) or Cartesian (rectangular) heightfield solid with flat bottom cap and vertical skirt walls.

```python
from cad.scene import BoxModel, RoundedBoxModel, CylinderModel, TextModel, PolylineModel, ObjectGroup

base = RoundedBoxModel(60, 40, 8, radius=4.0, name="Base")
post = CylinderModel(6, 22, position=(0, 0, 15), name="Post")
label = TextModel("CAD", font_size=10.0, depth=2.0, position=(-14, -14, 8), name="Label")
pipe = PolylineModel([(0, 0, 8), (15, 0, 18), (22, 10, 18)], radius=2.5, name="Tube")

model = ObjectGroup([base, post, label, pipe], name="PrimitivesDemo")
```

![Core 3D primitives: RoundedBoxModel, CylinderModel, TextModel, and PolylineModel](../../images/features/primitives_shapes.png)

## Procedural Presets (`cad.core.presets`)

- **`TerrainModel(noise=..., ...)`** — Builds a watertight polar or rectangular terrain slab driven by **any** `NoiseGenerator` (Perlin, FBM, Voronoi, RadialVoronoi, or `CompositeNoise`).
- **`RockModel(radius, seed, ...)`** — Generates faceted, planar-cleavage 3D rocks that can be further tessellated and displaced with high-frequency noise for fine stone grain.

```python
from cad.core.noise_generator import FBMNoise, PerlinNoise
from cad.core.presets import TerrainModel, RockModel
from cad.scene import ObjectGroup

noise = FBMNoise(PerlinNoise(scale=24.0, seed=7), octaves=4)
slab = TerrainModel(noise=noise, radius=55.0, base_thickness=6.0, height_scale=5.0, name="TerrainDeck")
boulder = RockModel(radius=14.0, seed=3, position=(22.0, -10.0, 10.0), name="Boulder")

model = ObjectGroup([slab, boulder], name="DioramaBase")
```

![Procedural TerrainModel deck with RockModel boulders](../../images/features/presets_terrain_rocks.png)

## Universal Asset Importing (`FileModel`)

`FileModel(path, position=..., rotation=..., scale=...)` polymorphically loads external assets:

- **3D Meshes**: `.3mf`, `.stl`, `.obj`, `.ply`, `.glb`, `.gltf`, `.fbx` (with per-material face groups & `split_by_material=True`), `.blend`.
- **External Python Scenes**: `.py` scripts loaded as `SceneFileModel`.
- Supports exact Manifold3D CSG booleans, `TriangleMeshSDF`, and `mesh.split_islands()`.

```python
from cad.scene import FileModel, BoxModel

imported = FileModel("assets/bracket.3mf", position=(0, 0, 5), rotation=(0, 0, 45), scale=1.0)
base = BoxModel(80, 60, 5)
combined = imported.union(base)
```
