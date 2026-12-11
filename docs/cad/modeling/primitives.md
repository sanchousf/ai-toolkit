# Primitives, Presets & File Assets

## Core 3D Primitives (`cad.core.primitives`)

All primitives produce closed, watertight 2-manifold `MeshObject` solids in millimeters:

- **`BoxModel(length, width, height)`** & **`RoundedBoxModel(..., radius)`** — Rectangular blocks and filleted enclosures.
- **`CylinderModel(radius, height)`**, **`ConeModel`**, **`SphereModel`**, **`TorusModel`**, **`WedgeModel`**, **`RegularPrismModel`**.
- **`TextModel(text, font_size, depth)`** — Extruded 3D TrueType/OpenType text using system or custom fonts.
- **`PolylineModel(points, radius)`** — 3D swept tubes and structural paths.
- **`HeightfieldModel`** — Watertight closed polar (circular) or Cartesian (rectangular) heightfield solid with flat bottom cap and vertical skirt walls.

## Procedural Presets (`cad.core.presets`)

- **`TerrainModel(noise=..., ...)`** — Builds a watertight polar or rectangular terrain slab driven by **any** `NoiseGenerator` (Perlin, FBM, Voronoi, RadialVoronoi, or `CompositeNoise`).
- **`RockModel(radius, seed, ...)`** — Generates faceted, planar-cleavage 3D rocks that can be further tessellated and displaced with high-frequency noise for fine stone grain.

## Universal Asset Importing (`FileModel`)

`FileModel(path, position=..., rotation=..., scale=...)` polymorphically loads external assets:

- **3D Meshes**: `.3mf`, `.stl`, `.obj`, `.ply`, `.glb`, `.gltf`, `.fbx` (with per-material face groups & `split_by_material=True`), `.blend`.
- **External Python Scenes**: `.py` scripts loaded as `SceneFileModel`.
- Supports exact Manifold3D CSG booleans, `TriangleMeshSDF`, and `mesh.split_islands()`.
