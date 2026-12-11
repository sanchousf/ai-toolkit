# Live Cross-Section Slicing & Mesh Cleanup

## Live Cross-Section Slicing

![Live Cross-Section Slicing](../../images/cad_viewer_slicing.png)

Inspect internal walls, socket depths, and trapped air cavities in real time along `Z` (Horizontal/Layers), `X` (Sagittal), `Y` (Coronal), or Camera-Forward planes:

- **Hollow-Aware Capped Cuts**: Solid walls are capped in bright orange while hollow interior cavities remain visibly un-capped.
- **Layer Analysis & SVG Export**: Click **Analyze Layer** to inspect exterior vs. interior void contour counts, or **Export Slice SVG** to export a 2D vector cross-section.
- **One-Click Solidify**: Plug detected internal cavities directly from the slicing panel (or `cad-bridge solidify`).

## Post-Boolean STL Cleanup (`--cleanup`)

Exact CSG boolean operations (`Manifold3D`) can occasionally leave two slicer-unfriendly artifacts:
1. **Pinched Duplicate-Coordinate Vertices**: Two topologically separate vertices at identical $(x, y, z)$ coordinates that weld into a non-manifold edge when written to binary STL.
2. **Tiny Disconnected Boolean Slivers**: Microscopic leftover shell fragments (`< 1.0 mm³`).

Built-in cleanup fixes both automatically:

```python
# Python API
clean_mesh = mesh.cleanup_for_export(min_volume=1.0, unpinch_offset=0.002)
```

```bash
# CLI export
cad save -s my_scene -o output/model.stl --merge --cleanup --min-volume 1.0
```
