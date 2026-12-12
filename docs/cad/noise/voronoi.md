# Voronoi & Radial Voronoi Noise

## Voronoi / Cellular Noise (`VoronoiNoise`)

**What it is**: Scatters feature points (cell seeds) across space and measures distances from each query point $(x, y)$ to the nearest seed ($d_1$) and second-nearest seed ($d_2$).

- **`d1` (cell distance)**: Smooth pits or domes centered on each seed (cobblestones, scales, craters).
- **`d2 - d1` (`crack` / edge distance)**: Approaches `0` right along the **boundaries between cells**, making it ideal for **stone cracks, shattered slabs, mud fractures, and basalt columns**.
- **`physical_units=True`**: Evaluates distances in true physical millimeters so crack widths stay uniform regardless of mesh size.
- **Variation masking**: Optional per-cell variation lets different stone plates sit at slightly different heights or tilts.

```python
from cad.core.noise_generator import VoronoiNoise

cracks = VoronoiNoise(
    scale=18.0,
    seed=42,
    mode="crack",
    physical_units=True,
)
```

---

## Radial Voronoi Noise (`RadialVoronoiNoise`)

**Why it exists**: Mapping standard Cartesian Voronoi into polar coordinates $(r, \theta)$ stretches cracks wider near the outer rim and creates a pinched singularity at the center ($r = 0$).

**How `RadialVoronoiNoise` solves it**:
- Places seeds along **concentric physical rings** around a central hub with configurable angular and radial jitter.
- Evaluates $d_2 - d_1$ in **true Euclidean millimeters $(x, y)$** so every crack has a uniform physical width from center to rim and never pinches at $r = 0$.
- **Best for**: Circular diorama bases, impact craters, radial stone decks, and round display stands.

```python
from cad.core.noise_generator import RadialVoronoiNoise
from cad.core.presets import TerrainModel

impact_cracks = RadialVoronoiNoise(
    ring_spacing=14.0,
    max_radius=75.0,
    radial_jitter=0.25,
    angular_jitter=0.30,
    seed=99,
)

# Turn the radial Voronoi field into a watertight circular cracked stone stand
stand = TerrainModel(
    noise=impact_cracks,
    radius=60.0,
    base_thickness=8.0,
    height_scale=2.5,
    name="CrackedStoneStand",
)
```

![Cartesian VoronoiNoise slab (left) vs. concentric-ring RadialVoronoiNoise circular stand (right)](../../images/features/noise_voronoi_radial.png)
