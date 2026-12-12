# Properties Panel

The **Properties Panel** is the resizable left-hand sidebar of the CAD viewer.

![CAD Viewer showing the resizable left Properties Panel with foldable Panels and Sections](../../../images/cad_viewer_parametric.png)

## Layout & Behavior

- **Two-Level Foldable Hierarchy**: Organized into **5 top-level Panels** (accent steel-blue uppercase headers) containing **14 inner Sections** (compact dark-gray headers).
- **Independent Folding & Persistence**: Folding a top-level panel preserves every inner section's open/folded state. All panel and section states are saved automatically to `panel_sections` in your layered editor settings (`.cad/settings.json` / Global `settings.json`) and restored on restart.
- **Resizable Width & Horizontal Scroll**: Drag the vertical splitter bar between the Properties Panel and 3D Viewport to resize. If content exceeds the panel width, a bottom horizontal scrollbar appears; responsive widgets (such as the scene loading progress bar) automatically track the visible panel width.
- **Pinned Top Toolbar**: The title, **Undo (`Ctrl+Z`)**, **Redo (`Ctrl+Y`)**, and **Scene Loading Progress Bar** remain pinned above the foldable panels.

## Top-Level Panels

1. **[WORKSPACE & FILES](workspace/index.md)** — Scene Selector & CAD File Manager.
2. **[SCENE & SELECTION](scene/index.md)** — Scene Objects tree, Selected Object Properties, and custom Scene Controls.
3. **[MODELING & EDITING TOOLS](tools/index.md)** — CAD Tools & Gizmos, Scratchpad, Remesh, and Rigging & Skeleton.
4. **[PRINTABILITY & INSPECTION](inspection/index.md)** — 3D Printability & Auto-Orientation and Live Slicing & Cavity Inspector.
5. **[VIEWPORT, SETTINGS & DIAGNOSTICS](settings/index.md)** — Flying Camera & Display, Editor Settings, Model Statistics, Active Capabilities, and Status.
