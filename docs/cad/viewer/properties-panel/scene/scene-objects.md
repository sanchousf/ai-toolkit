# Scene Objects

Interactive scene graph explorer (`header_scene_objects`) showing every `ObjectGroup`, `SDFGroup`, `BRepObject`, `MeshObject`, `CADPart`, `FileModel`, and `Bone` in the active scene.

## UI Controls

| Control | Description |
| :--- | :--- |
| **Search Input** (`input_filter_scene_objects`) | Filters the hierarchy tree live by object name or type, automatically expanding matching branches. |
| **Clear** | Clears the search filter and restores previous expand/collapse states. |
| **Expand All / Collapse All** | Expands or collapses all group/bone nodes in the tree at once. |
| **Deselect** | Clears the current object selection. |
| **Hierarchy Tree** (`container_scene_objects_tree`) | Displays every node with a class-specific icon (`💎` BRepObject / B-rep group, `🔮` SDF, `📁` Group, `⚙` CADPart, `⬛` Box, `⚪` Sphere, `🥫` Cylinder, `🔺` Cone, `🍩` Torus, `🗃` Assembly, etc.). Click any item (or `↳ Select Group`) to select it in the viewport; click the `👁` / `🚫` button next to any object or group to toggle visibility (undoable with `Ctrl+Z`). |
