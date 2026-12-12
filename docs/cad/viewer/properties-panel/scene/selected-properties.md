# Selected Object Properties

Live inspector for the currently selected mesh, group, or bone (`header_object_properties`).

## Summary Header

Displays read-only telemetry for the selected node:
- **Selected** name, **Type** (class name), **Parent** (with a one-click **Select Parent** button to walk up the hierarchy).
- **Dimensions** (`W × D × H` in mm), **Center Pos** (`[x, y, z]`), **Bounding Box** (`min` to `max`), **Color (RGBA)**, **Mesh** face/vertex counts, **Visibility** checkbox, and **User Data / Metadata**.

## Collapsible Sub-Sections

- **Quick Tweak Zone** (`group_zone_quick_edit`): Shown automatically for zone/region objects (`X`, `Y`, `Width`, `Height` sliders).
- **Properties & Operators** (`header_dynamic_properties`):
    - **Transform & Identity**: Editable Name, RGBA Color picker, Position `[X, Y, Z]`, Rotation `[R, P, Y]`, and Scale `[X, Y, Z]` (all integrated with global Undo/Redo).
    - **Dynamic Class Parameters**: Automatically generates sliders/inputs/combos for the selected primitive's parameters (e.g., `length`, `radius`, `height`, `font_size`, `text`, `voxel_size`).
    - **SDF Operator Pipeline** *(when an `SDFGroup` is selected)*: Inspect, swap, reorder, add, or remove stages of an `SDFOperation` / `CompositeOp` (e.g., `UnionOp`, `SmoothUnionOp`, `DifferenceOp`, `SolidifyOp`, `PlugOp`) and tweak parameters like `k`, `factor`, or `min_volume` live.
- **Deselect Object** (`btn_deselect_object`): Responsive-width button to clear selection.
