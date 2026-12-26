# Interactive HUDs & Draggable 3D Handles

Custom HUDs aren't just read-only labels — you can embed **interactive tweak controls** inside floating viewport panels AND attach **directly draggable 3D handles (`ui.hud_handle`)** right onto your 3D geometry.

![Interactive 3D Handles — Rotating the Stiffening Rib, Resizing Base Corner (L × W), and Folding 3D HUD Cards](../../../images/ui/hud_interactive_handles.webp)

---

## 1. Interactive Screen-Space & 3D World-Space Tweak Panels

Place any standard `SceneUI` widgets (`slider_float`, `checkbox`, `combo`, `button`, `vec3`, etc.) inside `with ui.hud_panel(...):` or `with ui.world_hud(...):`. The viewer automatically blocks 3D camera orbit/pan/zoom whenever your cursor is over a floating HUD panel:

```python
# Floating foldable Quick Tweaks bar in the top-right corner
with ui.hud_panel("Bracket Quick Tweaks", key="quick_hud", anchor="top-right", width=230):
    ui.slider_float("length", label="Length", min=45.0, max=130.0)
    ui.slider_float("width", label="Width", min=26.0, max=80.0)
    ui.checkbox("show_dims", label="Show 3D Dimensions", rebuild=False)
    ui.button("reset_all", label="Reset Defaults", action=self._reset_defaults)

# Floating foldable 3D card pinned directly to the top of the Mounting Boss
with ui.world_hud(
    position=self._boss_anchor(),
    title="Mounting Boss",
    key="boss_hud",
    offset=(22.0, -28.0),
    width=205,
    color=(95, 225, 175, 255),
):
    ui.slider_float("boss_radius", label="Radius", min=4.0, max=18.0)
    ui.slider_float("boss_height", label="Height", min=4.0, max=32.0)
```

---

## 2. Directly Draggable 3D Handles (`ui.hud_handle`)

`ui.hud_handle(...)` projects a tactile 3D manipulator handle directly onto the viewport with hover glow, live value readout pills, and exact ray-plane / ray-axis drag math.

### Three Manipulation Modes

| Mode | Math | Ideal Use Cases |
| :--- | :--- | :--- |
| `mode="axis"` | 1D linear drag along 3D `axis` | Extrusion height, boss height, offset along a single rail |
| `mode="plane"` | 2D planar drag perpendicular to `axis` (with `u_axis`, `v_axis`) | **Simultaneously resizing 2 parameters** (e.g., `length` × `width`, or `(x, y)` placement) |
| `mode="rotate"` | Signed angular drag (degrees) around `axis` pivoted at `center` | Rotating a gusset, hinge, lever arm, or flange angle |

### Visual Shapes

Pass `shape=` as `"diamond"`, `"ring"`, `"arrow"`, or `"circle"`.

---

## Example A — 2D Multi-Parameter Plane Drag (`length` + `width` at Once)

Dragging the cyan diamond on the front-right corner of the base plate updates **both `length` and `width`** in a single atomic `apply_params({"length": ..., "width": ...})` call:

```python
ui.hud_handle(
    "drag_corner",
    position=(self.length * 0.5, self.width * 0.5, self.thickness),
    mode="plane",
    axis=(0.0, 0.0, 1.0),       # Drag in the XY plane
    u_axis=(1.0, 0.0, 0.0),     # +X drives length (scale=2.0 since corner is at length/2)
    v_axis=(0.0, 1.0, 0.0),     # +Y drives width  (scale=2.0 since corner is at width/2)
    params={
        "length": {"axis": "u", "scale": 2.0, "min": 45.0, "max": 130.0},
        "width":  {"axis": "v", "scale": 2.0, "min": 26.0, "max": 80.0},
    },
    label="Resize Corner (L x W)",
    color=(0, 225, 255, 255),
    radius=9.5,
    shape="diamond",
)
```

---

## Example B — 3D Pivot Rotation Handle (`rib_angle`)

Dragging the golden ring handle around its `center` pivot rotates the triangular stiffening rib in degrees and draws a live pivot-to-handle tether line:

```python
ui.hud_handle(
    "drag_rib_angle",
    position=self._rib_handle_pos(),
    mode="rotate",
    axis=(0.0, 0.0, 1.0),       # Rotate around Z
    center=self._rib_pivot(),   # Hinge pivot on the vertical flange wall
    params={
        "rib_angle": {"axis": "angle", "scale": 1.0, "min": -60.0, "max": 60.0},
    },
    label="Rotate Rib",
    color=(255, 195, 65, 255),
    radius=10.0,
    shape="ring",
    visible_when={"with_rib": True},
)
```

!!! tip "Keep handles glued to moving geometry"
    Call `self.set_hud_position("drag_corner", ...)` and `self.set_ui("drag_rib_angle", position=..., center=...)` inside `on_param_change()` or `construct_model()` so the 3D handles always track your updated mesh — even when the parameters are changed from the sidebar!

Try both handles live:

```bash
cad -f cad/scenes/hud_interactive_demo.py
```
