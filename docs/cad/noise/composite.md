# Composite Noise & Masking (`CompositeNoise`)

`CompositeNoise` accepts a list of one or more `NoiseGenerator` instances and a **combiner callable** `combiner(values, coords)` (or `combiner(values)`), letting you compose complex procedural effects in a few lines of vectorized NumPy.

## What You Can Do With `CompositeNoise`

1. **Multi-Frequency Layering**: Blend broad macro hills with sharp fracture cracks and fine rock grain.
2. **Spatial Masking**: Use coordinates `(x, y)` (e.g., radial distance from center or rectangular keep-out zones) to flatten a flat mounting pad while keeping the outer rim rough.
3. **Curve Shaping**: Transform a single noise's output — e.g., `np.abs(n)` for sharp **ridged mountains**, `n ** 2` for **pointed peaks**, `np.round(n * 5) / 5` for **terraced steps**, or `np.clip(...)` for **flat-topped plateaus**.

## Example: Cracked Diorama Deck With Flat Center Pad

```python
import numpy as np
from cad.core.noise_generator import (
    CompositeNoise,
    FBMNoise,
    PerlinNoise,
    RadialVoronoiNoise,
)

cracks = RadialVoronoiNoise(ring_spacing=15.0, max_radius=65.0, seed=10)
hills = FBMNoise(PerlinNoise(scale=28.0, seed=3), octaves=4)

def diorama_height(crack_d, hill_h, x, y):
    r = np.hypot(x, y)

    # Smooth radial mask: 0 inside r < 22mm (flat figurine pad), 1 outside r > 36mm
    mask = np.clip((r - 22.0) / 14.0, 0.0, 1.0)

    # Carve 2.2mm deep V-cracks where crack_d < 1.8mm
    crack_groove = -2.2 * np.clip(1.0 - crack_d / 1.8, 0.0, 1.0)
    return mask * (3.5 * hill_h + crack_groove)

deck_noise = CompositeNoise([cracks, hills], combiner=diorama_height, pass_coords=True)
```

![Circular diorama deck built with CompositeNoise combining RadialVoronoiNoise cracks, FBM hills, and a smooth flat center mask](../../images/features/noise_composite_masked.png)
