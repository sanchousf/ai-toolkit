# Gradient, Lattice & Fractal Noise

## Perlin Noise (`PerlinNoise`)

**What it is**: Classic gradient noise invented by Ken Perlin. It places pseudo-random unit gradient vectors on an integer grid, computes dot products with offset vectors from each corner, and smoothly interpolates them using a quintic fade curve ($6t^5 - 15t^4 + 10t^3$).

- **Visual feel**: Smooth, rolling hills and organic swells with balanced highs and lows (roughly in $[-1, 1]$).
- **Best for**: Natural terrain undulations, organic surface waviness, and general-purpose displacement.

```python
from cad.core.noise_generator import PerlinNoise

hills = PerlinNoise(scale=25.0, seed=42)
z = hills.generate2d(x, y)
```

---

## Simplex Noise (`SimplexNoise`)

**What it is**: A newer gradient noise algorithm using a **simplex grid** (equilateral triangles in 2D, tetrahedra in 3D) instead of squares/cubes.

- **Visual feel**: Slightly more isotropic than Perlin noise (fewer subtle horizontal/vertical grid alignments), especially noticeable in 3D.
- **Best for**: 3D rock surface displacement, isotropic organic textures, and high-detail volumetric deformations.

```python
from cad.core.noise_generator import SimplexNoise

surface = SimplexNoise(scale=12.0, seed=7)
disp = surface.generate3d(vx, vy, vz)
```

---

## Value Noise (`ValueNoise`)

**What it is**: Assigns random scalar values (instead of gradient vectors) to integer lattice points and smoothly interpolates between them.

- **Visual feel**: Softer, slightly blockier/pillowy plateaus compared to gradient noise.
- **Best for**: Stylized terrain, gentle broad masks, or low-frequency base elevation maps.

---

## White Noise (`WhiteNoise`)

**What it is**: Uncorrelated, deterministic pseudo-random values per coordinate (not spatially smooth).

- **Visual feel**: High-frequency grit, sand, or micro-roughness.
- **Best for**: Adding fine matte stone grain or subtle surface stippling at very small amplitudes (`0.05–0.15 mm`).

---

## Fractal Brownian Motion (`FBMNoise`)

**What it is**: Layers multiple **octaves** of a base noise generator (Perlin, Simplex, Value, etc.), where each successive octave has higher frequency (`lacunarity`, default `2.0`) and lower amplitude (`persistence` / `gain`, default `0.5`).

```mermaid
flowchart LR
    O1["Octave 1 (Broad hills, 1x freq, 1.0x amp)"] --> Sum(("+"))
    O2["Octave 2 (Medium ridges, 2x freq, 0.5x amp)"] --> Sum
    O3["Octave 3 (Fine crags, 4x freq, 0.25x amp)"] --> Sum
    O4["Octave 4 (Micro detail, 8x freq, 0.125x amp)"] --> Sum
    Sum --> Out["Rich Multi-Scale Terrain"]
```

```python
from cad.core.noise_generator import FBMNoise, SimplexNoise

terrain_noise = FBMNoise(
    base_noise=SimplexNoise(scale=30.0, seed=11),
    octaves=5,
    lacunarity=2.0,
    persistence=0.5,
)
```

- **Higher `octaves`** (4–6): Richer fine detail (requires a dense enough mesh to resolve).
- **Higher `persistence`** (0.6–0.7): Rougher, craggier cliffs.
- **Lower `persistence`** (0.3–0.4): Smoother rolling dunes.
