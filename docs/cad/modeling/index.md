# Modeling & Primitives

`cad` supports both **precision mechanical CAD** (2D sketches, extrusions, revolves, sweeps, lofts, exact Manifold3D CSG booleans, multi-part assemblies) and **organic/procedural sculpting** (heightfields, noise-driven terrains, faceted rocks, mesh subdivision, and 2D/3D surface displacement).

## In This Section

- **[Primitives, Presets & File Assets](primitives.md)** — Built-in 3D shapes, `HeightfieldModel`, `TerrainModel`, `RockModel`, and universal `FileModel` loading.
- **[2D Sketches, 3D Features & Modifiers](sketches.md)** — `Sketch2D`, `ExtrusionModel`, `RevolveModel`, `SweepModel`, `LoftModel`, radial/circular patterns, and relaxation helpers.
- **[Mesh Subdivision, Displacement & Smoothing](displacement.md)** — `tessellate()`, `displace()` (2D UV/XY & 3D local space), and selective `smooth_edges()`.
