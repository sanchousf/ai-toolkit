# 3D Printability & Inspection

`cad.core.analysis` validates whether a 3D model is ready for FDM/SLA 3D printing — headlessly via `cad check`, over `cad-bridge print-check`, or live in the viewer's non-blocking **Print Check** panel.

## What Printability Analysis Checks

- **Watertightness & 2-Manifold Topology**: Detects open boundary edges, non-manifold edges (shared by >2 faces), inverted normals, and Euler/genus diagnostics. With `--details`, reports exact 3D coordinates/bounds of every defect edge and per-shell volume breakdowns.
- **Floating Parts & Bed Contact**: Checks whether every shell rests cleanly on the build plate ($Z = 0$) or floats in mid-air.
- **Overhangs & Support Volume**: Computes overhang surface area exceeding the critical threshold (default 45°) and estimates required support volume.
- **30+ Printer Build-Volume Presets**: Built-in presets for Creality (K1/K1C/K1 Max, K2/K2 Plus, Ender-3/5, CR-10), Bambu Lab (X1/P1/A1, A1 Mini, H2D), Prusa (MK3/MK4, CORE One, Mini, XL), Voron (0.2, 2.4/Trident), Elegoo, Anycubic, Qidi, Sovol, Flashforge, RatRig, plus custom `WxDxH` dimensions.
- **Auto-Orientation (`--auto-orient`)**: Searches candidate orientations to minimize support volume and maximize flat bed contact.

## Python & CLI Example

```python
from cad.scene import BoxModel, CylinderModel
from cad.core.analysis import analyze_printability, find_optimal_print_orientation

part = BoxModel(60, 40, 20).difference(CylinderModel(8, 25))
report = analyze_printability(part, printer_bed="bambu")
print("Watertight:", report.is_watertight, "Fits bed:", report.fits_bed)

# Find orientation with lowest support volume
best_rot, best_report = find_optimal_print_orientation(part)
```

```bash
cad check scenes/my_part.py --bed k1_max --details --strict --json
```

## In This Section

- **[Live Cross-Section Slicing & Mesh Cleanup](slicing-cleanup.md)** — Hollow-aware slicing planes, SVG contour export, and post-boolean STL unpinching & sliver pruning.
