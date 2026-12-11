# CAD Tools & 3D Transform Gizmo

Controls interactive viewport tools, snapping, reference grids, and 3D measurement calipers.

## CAD Tools & 3D Transform Gizmo (`header_cad_tools`)

| Control | Description |
| :--- | :--- |
| **Active Tool Buttons** | Switch between **Select (`Q`)**, **Move (`W`)**, **Rotate (`E`)**, **Scale (`R`)**, **Measure (`M`)**, and **Pivot (`P`)**. |
| **Gizmo Space** (`combo_gizmo_space`) | Toggle between `WORLD` and `LOCAL` axes (applies to meshes, bones, and Auto-Rig Guide Pins). |
| **Snap** (`chk_gizmo_snap`) & **Snap Step** | Enable/disable quantized snapping and set translation step (`mm`) and rotation step (`deg`). |

## Multi-Plane Grid & Snapping (`header_grid_snapping`)

- **Show Grid** (`chk_show_grid`) and **Snap to Grid** (`chk_snap_to_grid`).
- **Grid Plane** (`combo_grid_plane`): Switch between `XY (Ground)`, `XZ (Front)`, and `YZ (Side)`.
- **Elevation** (`drag_grid_elevation`): Offset the active reference grid plane along its normal in mm.

## Caliper & Dimensions (`header_measurements`)

- **Snap to Vertices** (`chk_measure_snap`): Snaps caliper clicks to exact mesh vertices.
- **Show BBox Dims** (`chk_measure_bbox`): Overlays overall bounding-box dimension lines (`X`, `Y`, `Z` in mm) on the viewport.
- **Clear Measurements**: Removes all placed point-to-point distance, angle, and surface-area calipers.
