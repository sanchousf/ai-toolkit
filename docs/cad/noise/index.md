# Procedural Noise

`cad.core.noise_generator` provides a modular library of **2D and 3D procedural noise generators** for sculpting organic terrain, fractured stone, surface grain, fabric weave, and weathered rock directly in code.

## What Is Space-Coherent Noise?

Unlike pure random numbers (where neighboring points jump wildly with no relationship to each other), **space-coherent noise** is a deterministic mathematical function $f(x, y)$ or $f(x, y, z)$ with three key properties:

1. **Deterministic**: Evaluating the same coordinates with the same `seed` always returns the exact same value.
2. **Smooth / Continuous**: Points close together in space return similar values, creating natural hills, ridges, ripples, or cellular patterns instead of TV static.
3. **Resolution-Independent**: Because noise is evaluated analytically at any $(x, y, z)$ coordinate, you can sample it on a coarse draft mesh or a dense tessellated mesh and get the exact same macro shape with finer detail.

## 2D vs. 3D Noise Evaluation

Every generator inherits from `NoiseGenerator` and exposes two vectorized NumPy methods:

- **`generate2d(x, y)`** — Evaluates a 2D field (ideal for heightfields, terrain slabs, and planar UV textures).
- **`generate3d(x, y, z)`** — Evaluates a seamless 3D volumetric field in local object space (ideal for displacing closed 3D meshes like rocks or spheres with **zero UV seams or pole pinching**).

## Core Parameters

| Parameter | Meaning | Typical Effect |
| :--- | :--- | :--- |
| `scale` / `frequency` | Spatial size of features (in mm or normalized units) | Larger `scale` = broader, gentler features; smaller `scale` = finer, higher-frequency detail |
| `amplitude` | Output height / strength multiplier | Controls peak-to-valley depth (e.g. `2.5` mm) |
| `seed` | Integer RNG seed | Produces a completely different reproducible variation |

## In This Section

- **[Gradient & Lattice Noise](gradient-noise.md)** — `PerlinNoise`, `SimplexNoise`, `ValueNoise`, `WhiteNoise`, and multi-octave `FBMNoise`.
- **[Voronoi & Radial Voronoi](voronoi.md)** — Cellular fractures, cobblestone cracks, `physical_units`, and singularity-free `RadialVoronoiNoise`.
- **[Composite Noise & Masking](composite.md)** — Combining multiple noise layers, applying spatial masks, and shaping height curves.
