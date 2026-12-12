# Scratchpad / Annotations

Interactive 3D polyline sketching canvas (`header_scratchpad`) for marking up models and sharing annotations with AI agents via `cad-bridge drawings --json`.

For a complete workflow guide, semantic color conventions, live screenshots, and AI collaboration examples, see **[3D Scratchpad & AI Annotations](../../scratchpad.md)**.

## UI Controls

| Control | Description |
| :--- | :--- |
| **Active Color Swatch & 8-Color Palette** | Quick-pick stroke color (`Yellow`, `Red`, `Green`, `Blue`, `Cyan`, `Purple`, `Orange`, `White`; also `C` / `1`–`8` shortcuts) plus a full RGBA color picker. |
| **Recolor Last Stroke** | Retroactively changes the color of the most recent stroke. |
| **Clear All / Undo Last** | Clear all annotations or remove the last stroke (also integrated with global `Ctrl+Z` / `Ctrl+Y`). |
| **Eraser Mode & Radius** (`sld_scratchpad_eraser_size`) | Toggle click/drag stroke erasing (or use `Ctrl + Right Click/Drag` anytime) with adjustable pixel brush radius (`Esc` exits Eraser Mode). |
| **Sweep to Solid / Stroke to Polyline** | Convert the last drawn 3D stroke directly into a swept solid `CADPart` tube or a `PolylineModel` added to the scene. |
| **Show Drawings** (`chk_show_drawings`) | Toggle visibility of all scratchpad strokes in the viewport. |
