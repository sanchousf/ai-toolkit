# Viewport HUD Elements Reference

In addition to sidebar controls, `SceneUI` lets scenes place custom **Heads-Up Display (HUD)** overlays directly on the 3D viewport — both anchored to screen corners and projected onto 3D `(x, y, z)` coordinates in the scene.

![Viewport HUD Elements — Screen Panel, 3D World Cards, Dimension Lines, Marker, Badges, and 3D Handles](../../../images/ui/hud_elements_overview.png)

---

## Complete HUD Element Catalog

| Method | Space | Interactive? | Purpose |
| :--- | :--- | :--- | :--- |
| [`ui.hud_panel(title, key=..., anchor="top-right", ...)`][cad.scene.ui.SceneUI.hud_panel] | Screen-space | Yes (any `SceneUI` widgets) | Floating translucent overlay panel anchored to a viewport corner/edge; foldable by default (`collapsible=True`). |
| [`ui.world_hud(position=(x, y, z), title=..., key=..., ...)`][cad.scene.ui.SceneUI.world_hud] | 3D World-space | Yes (any `SceneUI` widgets) | Floating card pinned to a 3D point `(x, y, z)` in mm with an anchor dot & leader line; follows camera orbit/zoom and hides automatically when behind the camera. |
| [`ui.hud_badge(content, key=..., position=..., anchor=...)`][cad.scene.ui.SceneUI.hud_badge] | Screen or 3D | Read-only | Compact floating text pill (status bar, material tag, or 3D feature label). |
| [`ui.hud_line(start, end, key=..., label=..., ...)`][cad.scene.ui.SceneUI.hud_line] | 3D World-space | Read-only | 3D dimension / callout line between two `(x, y, z)` points with optional arrowheads and midpoint label. |
| [`ui.hud_marker(position, key=..., label=..., radius=5.0)`][cad.scene.ui.SceneUI.hud_marker] | 3D World-space | Read-only | 3D crosshair/dot reticle with optional label. |
| [`ui.hud_handle(key, position, params=..., mode=..., ...)`][cad.scene.ui.SceneUI.hud_handle] | 3D World-space | **Yes (3D drag)** | Directly draggable 3D handle (`diamond`, `ring`, `arrow`, `circle`) that edits 1 or more parameters live ([details](interactive-hud.md)). |

---

## Screen Anchors (`anchor=...`)

Screen-space `ui.hud_panel` and `ui.hud_badge` support 6 viewport anchors (with automatic vertical stacking if multiple elements share a corner):

- `"top-left"`, `"top-center"`, `"top-right"`
- `"bottom-left"`, `"bottom-center"`, `"bottom-right"`

Use `offset=(dx, dy)` to nudge any panel or badge in pixels relative to its anchor (or relative to the 3D projected anchor point for `world_hud` / 3D `hud_badge`).

---

## Collapsible HUD Panels

Both `ui.hud_panel` and `ui.world_hud` default to `collapsible=True` when given a `title`. Clicking the title bar **folds the entire floating panel container** down to a compact `36 px` title bar (not just its inner widgets), automatically shrinking its mouse hit-test region and updating leader lines and corner stacking.

Pass `collapsible=False` if you want a fixed non-foldable card, or `default_open=False` to start folded.

---

## Updating HUD Elements Live

Move or update any keyed HUD element from `on_param_change()`, callbacks, or `construct_model()` without rebuilding the UI:

```python
# Move a 3D world_hud, hud_badge, hud_marker, or hud_handle
self.set_hud_position("boss_hud", (boss_x, 0.0, self.thickness + self.boss_height))

# Update a 3D dimension line's endpoints and midpoint label
self.set_ui(
    "dim_length",
    start=(-half_l, -half_w - 8.0, 0.0),
    end=(half_l, -half_w - 8.0, 0.0),
    label=f"L = {self.length:.1f} mm",
)

# Update a rotate handle's position AND pivot center together
self.set_ui("drag_rib_angle", position=self._rib_handle_pos(), center=self._rib_pivot())

# Show/hide or update a badge's text/color
self.set_ui("stats_badge", content=f"Volume: {vol:.1f} cm³", visible=True)
```

Try all HUD elements live:

```bash
cad -f cad/scenes/hud_interactive_demo.py
```
