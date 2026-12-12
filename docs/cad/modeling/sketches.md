# 2D Sketches, 3D Features & Modifiers

## 2D Sketch-to-3D Pipeline (`Sketch2D`)

Build 2D profiles using rectangles, circles, polygons, fillets, chamfers, offsets, and 2D booleans (`union`, `difference`, `intersection`), then turn them into watertight 3D solids:

- **`ExtrusionModel`** — Linear extrusion along Z with optional draft/taper.
- **`RevolveModel`** — Rotational sweep around an axis (lathe profiles, vases, pulleys, rings).
- **`SweepModel`** — Sweeps a 2D cross-section along an arbitrary 3D path.
- **`LoftModel`** — Smoothly transitions between two or more 2D cross-sections at different heights.

```python
from cad.core.modeling import Sketch2D, ExtrusionModel, RevolveModel

# Create a rounded rectangular plate with a center hole from a 2D sketch
profile = Sketch2D.rounded_rectangle(60.0, 40.0, 5.0).difference(Sketch2D.circle(8.0))
plate = ExtrusionModel(profile, height=6.0, name="SketchPlate")

# Revolve a 2D profile 360° around the Z axis
ring_profile = Sketch2D.rectangle(6.0, 12.0, center=(20.0, 6.0))
collar = RevolveModel(ring_profile, angle_deg=360.0, name="RevolvedCollar")
```

## Exact CSG Booleans & Mechanical Features

Every `MeshObject` supports exact 2-manifold CSG via **Manifold3D** (`.union()`, `.difference()`, `.intersection()`, plus penetrating `.fuse()` / `fuzzy_union()`). `CADPart` adds parametric engineering features such as counterbored/countersunk holes and metric threads.

```python
from cad.scene import BoxModel, CylinderModel

block = BoxModel(50, 30, 15)
hole = CylinderModel(5.0, 20.0)
drilled = block.difference(hole)
drilled.name = "DrilledBlock"
```

## Placement & Layout Modifiers (`cad.core.modeling.modifiers`)

- **`linear_pattern` / `circular_pattern` / `mirror`**: Classic mechanical arrays and symmetry.
- **`radial_frame_matrix` / `radial_tilt` / `radial_pattern`**: Places objects around a circle with a clean local `(radial, tangent, up)` frame and outward/inward flare angles — ideal for diorama rock rings, spikes, or petals without manual rotation matrix math.
- **`relax_sdf_tangential` / `snuggle_radial_layer`**: Tangentially relaxes and snuggles radial arrangements against a target SDF surface to prevent interpenetration or floating gaps.

```python
from cad.core.presets import RockModel
from cad.core.modeling.modifiers import radial_pattern
from cad.scene import ObjectGroup

# Place 8 outward-flared rocks around a 45mm radius circle
rocks = radial_pattern(
    lambda i: RockModel(radius=10.0, seed=100 + i),
    count=8,
    radius=45.0,
    tilt_out_deg=22.0,
)
ring = ObjectGroup(rocks, name="RockRing")
```

![Extruded Sketch2D plate, revolved collar, and outward-flared radial_pattern rock ring](../../images/features/sketches_radial.png)
