# Custom Scene UI & Async Buttons

Every `CadScene` / `BaseScene` can expose its own interactive controls — sliders, checkboxes, dropdowns, color pickers, preset buttons, and non-blocking async rebuild buttons — directly inside the 3D viewer using the sandbox-safe **`SceneUI`** declarative API.

![Parametric CAD Feature Explorer — Scene Controls](../../images/cad_viewer_parametric.png)

## Where to Find Custom Scene UI in the Viewer

When you open a scene that implements `setup_ui(self, ui: SceneUI)`, its controls appear inside the left **Properties Panel**:

> **Properties Panel → `SCENE & SELECTION` → `Scene Controls`** *(right below Selected Object Properties)*

Whenever you switch scenes or hot-reload a `.py` file, the viewer automatically clears and rebuilds **Scene Controls** for the active scene.

---

## Declarative & Sandbox-Safe (`SceneUI`)

Because scenes execute inside an **isolated out-of-process OS sandbox** (with no direct access to the host viewer's GUI or desktop), scenes declare their controls with `cad.scene.SceneUI` instead of importing a GUI toolkit directly:

- **Containers (context managers — all accept optional `key=`):** `ui.section(label, default_open=True)`, `ui.group(horizontal=False)`, `ui.tree_node(label, default_open=False)`, `ui.tabs()` + `ui.tab(label)`
- **Custom Viewport HUDs (screen-space & 3D world-space):** `ui.hud_panel(...)`, `ui.world_hud(position, ...)`, `ui.hud_badge(...)`, `ui.hud_line(...)`, `ui.hud_marker(...)`, and directly draggable 3D handles `ui.hud_handle(...)` (1D axis, 2D multi-parameter plane, or 3D pivot rotation).
- **Value controls (auto-bound to `self.<key>`):**
  - Numbers & vectors: `ui.slider_float`, `ui.slider_int`, `ui.drag_float`, `ui.drag_int`, `ui.drag_floatx` (`ui.vec2` / `ui.vec3`), `ui.drag_intx`, `ui.input_float`, `ui.input_int`
  - Choices & toggles: `ui.checkbox`, `ui.combo`, `ui.radio_buttons`, `ui.listbox`, `ui.selectable`
  - Text, color & files: `ui.input_text`, `ui.color_edit`, `ui.file_picker(key, extensions=[".stl", ".svg", ...])` *(host-mediated safe staging with extension allowlist, size cap, and executable magic-byte blocking)*
- **Actions & live display:** `ui.button`, `ui.async_button`, `ui.text(..., key=...)`, `ui.progress_bar(key, ...)`, `ui.callout(content, level="info"|"success"|"warning"|"error", title=..., key=...)`, `ui.separator`, `ui.spacer`
- **Reactive & layout options (all controls):** `visible_when={...}`, `enabled_when={...}` (supports exact match, lists, and `$eq`/`$ne`/`$in`/`$not_in`/`$gt`/`$gte`/`$lt`/`$lte`), `disabled=`, `width=`, `indent=`, `tooltip=`.
- **Live updates from scene methods & callbacks:** Override `on_param_change(self, key, value)` or attach `on_change=`/`action=` callbacks to call `self.set_ui(...)`, `self.set_ui_visible`, `self.set_ui_enabled`, `self.set_ui_label`, `self.set_ui_range`, `self.set_ui_options`, `self.set_ui_open`, `self.set_ui_value`, `self.set_hud_position`, `self.set_ui_text`, `self.set_ui_progress`, `self.set_ui_callout`, or `self.request_ui_rebuild()` — all sync cleanly across the sandbox IPC boundary.
- **Ready-to-run demo scenes:** Explore `cad -f cad/scenes/ui_showcase_demo.py` (all SceneUI v2 widgets & code-driven UI) and `cad -f cad/scenes/hud_interactive_demo.py` (foldable screen/3D HUDs, same-key sync, and draggable 3D handles).

The worker sends a pure JSON-serializable control tree to the trusted host viewer, which renders native widgets, validates & clamps parameter edits, syncs dependent sliders (e.g. when a preset changes multiple angles), and forwards updates back over IPC.

### How Parameter Binding & Button Actions Work

- **Value widgets (`slider_float`, `checkbox`, `combo`, etc.):** The first argument `key` (e.g. `"length"`) binds directly to `self.<key>`:
  - If `default` is omitted, `SceneUI` reads `getattr(self, key)` automatically.
  - When edited in the UI (or via `.cadpkg` `params.json` or CollabBridge `cad-bridge tweaks`), `BaseScene.apply_params()` validates/clamps the value, sets `setattr(self, key, val)`, calls `on_change(val)` if provided (useful for nested objects or custom logic), and calls `self.construct_model()` when `rebuild=True` (the default).
  - Pass `label="..."` as a keyword argument so the bound attribute name (`key`) and display label stay clearly separated.
- **Buttons (`ui.button`, `ui.async_button`):** Buttons always require an explicit `action=` callback (e.g. `action=self.construct_model`) or an `on_action(self, action_key)` override. If neither is provided, clicking the button is a no-op.

### Layout Best Practices

- Keep labels short (1–3 words) and pass `tooltip="..."` for detailed hints.
- Group more than ~6 controls into `with ui.section("...", default_open=True/False):` blocks.
- Keep horizontal rows compact (`with ui.group(horizontal=True):`) with at most 2 short buttons or checkboxes per row.

---

## Example 1 — Live Parametric Controls (`setup_ui`)

For fast geometry updates (`< 100 ms`), value controls automatically update `self.<key>` and invoke `construct_model()`:

```python
from cad.scene import CadScene, SceneUI, RoundedBoxModel, CylinderModel


class ParametricPlateScene(CadScene):
    name = "Parametric Plate"

    def __init__(self):
        super().__init__()
        self.length = 80.0
        self.width = 50.0
        self.with_hole = True
        self.shape_style = "Rounded"
        self.model = self.construct_model()

    def construct_model(self):
        radius = 6.0 if self.shape_style == "Rounded" else 0.5
        plate = RoundedBoxModel(self.length, self.width, 8.0, radius=radius, name="Plate")
        if self.with_hole:
            plate = plate.difference(CylinderModel(8.0, 14.0))
            plate.name = "Plate"
        return plate

    def setup_ui(self, ui: SceneUI) -> None:
        with ui.section("Plate Dimensions", default_open=True):
            ui.combo("shape_style", items=["Rounded", "Sharp"], label="Style")
            ui.slider_float("length", label="Length (mm)", min=30.0, max=160.0)
            ui.slider_float("width", label="Width (mm)", min=20.0, max=120.0)
            ui.checkbox("with_hole", label="Center Mounting Hole")
```

---

## Example 2 — Non-Blocking Async Buttons (`ui.async_button`) & Progress Reporting

For heavy rebuilds (high-poly terrain, `tessellate()` + `displace()`, dense `SDFGroup` meshing, or cavity solidification), rebuilding synchronously on every slider drag would feel sluggish.

Instead:
1. Pass `rebuild=False` on sliders/inputs so dragging only updates attributes on `self` (instant, zero lag).
2. Add a non-blocking button with **`ui.async_button(..., action=self.construct_model)`** (or override `on_action(self, action_key)`) to run the rebuild on a background thread while showing live percentage, stage text, and elapsed time right on the button.
3. Call **`self.report_progress(progress, stage)`** inside `construct_model()` (see [Loading Progress & Stages](progress.md)) to stream real percentage updates (`0.0..1.0`) to both the async button and the viewer's scene-loading progress bar.

### `busy_label` Placeholders

| Placeholder | Type | Meaning & Source | Formatting Example |
| :--- | :--- | :--- | :--- |
| `{percent}` *(alias: `{pct}`)* | `int` (`0`–`100`) | Rounded integer percentage from `self.report_progress(progress, stage)`. | `"{percent}%"` → `"55%"` |
| `{progress}` | `float` (`0.0`–`1.0`) | Raw clamped fractional progress. | `"{progress:.0%}"` → `"55%"` |
| `{elapsed}` *(alias: `{time}`)* | `float` (seconds) | Wall-clock seconds elapsed since the button was clicked. | `"{elapsed:.1f}s"` → `"2.3s"` |
| `{stage}` | `str` | Latest stage text passed to `self.report_progress(..., stage="...")`. | `"{stage} ({percent}%)"` → `"Generating heightfield... (55%)"` |

### Complete Async Scene Example

```python
from cad.scene import CadScene, SceneUI
from cad.core.noise_generator import FBMNoise, SimplexNoise
from cad.core.presets import TerrainModel


class HeavyTerrainScene(CadScene):
    name = "Heavy Terrain (Async UI)"

    def __init__(self):
        super().__init__()
        self.radius = 55.0
        self.height_scale = 5.0
        self.seed = 7
        self.model = self.construct_model()

    def construct_model(self):
        self.report_progress(0.15, "Initializing noise...")
        noise = FBMNoise(SimplexNoise(scale=20.0, seed=self.seed), octaves=5)

        self.report_progress(0.55, "Generating heightfield...")
        terrain = TerrainModel(
            noise=noise,
            radius=self.radius,
            base_thickness=6.0,
            height_scale=self.height_scale,
            radial_steps=96,
            angular_steps=160,
            name="Terrain",
        )
        self.report_progress(1.0, "Done")
        return terrain

    def setup_ui(self, ui: SceneUI) -> None:
        ui.slider_float("height_scale", label="Height Scale", min=1.0, max=15.0, rebuild=False)
        ui.drag_int("seed", label="Seed", min=1, max=500, rebuild=False)
        ui.separator()
        ui.async_button(
            "rebuild",
            label="Rebuild Terrain",
            busy_label="{stage} ({percent}%, {elapsed:.1f}s)",
            action=self.construct_model,
        )
```

---

## Example 3 — Flexible Code- & Callback-Driven UI (No Preset Conditions Required)

You are **not** limited to static `visible_when` / `enabled_when` dicts. Scenes can dynamically reshape or mutate their UI directly from Python code and callbacks — both in-process and across the OS sandbox boundary:

1. **In-place imperative mutations** (zero flicker, preserves scroll & focus) on any keyed widget or container (`ui.section(..., key=...)`, `ui.group(..., key=...)`, `ui.tree_node(..., key=...)`, `ui.tab(..., key=...)`):
   - `self.set_ui_visible(key, visible)` — show/hide any widget or container.
   - `self.set_ui_enabled(key, enabled)` — enable/disable any widget or container.
   - `self.set_ui_label(key, label)` — update labels dynamically.
   - `self.set_ui_range(key, min=..., max=...)` — recompute slider/drag/input bounds dynamically (e.g., `max_bevel = min(w, h) * 0.25`).
   - `self.set_ui_options(key, items, value=...)` — swap choices of `combo`, `listbox`, or `radio_buttons`.
   - `self.set_ui_open(key, is_open)` — expand or collapse a `section` or `tree_node`.
   - `self.set_ui_value(key, value)` — push a computed value back to a control.
   - `self.set_ui(key, visible=..., enabled=..., label=..., min=..., max=..., ...)` — batch multiple properties in one call.
2. **Centralized `on_param_change(self, key, value)` hook** on `BaseScene` (in addition to per-widget `on_change=` and `action=` callbacks).
3. **Full structural rebuilds** with plain Python `if`/`for` in `setup_ui(ui)`: call `self.request_ui_rebuild()` from any callback (and use `ui.button(..., rebuild=False)` for UI-only buttons like *Add Layer* so they don't re-run `construct_model()`).

```python
class DynamicBracketScene(CadScene):
    name = "Dynamic Bracket"

    def __init__(self):
        super().__init__()
        self.width = 40.0
        self.bevel = 4.0
        self.layers = ["Base"]
        self.model = self.construct_model()

    def setup_ui(self, ui: SceneUI) -> None:
        with ui.section("Dimensions", key="dims", default_open=True):
            ui.slider_float("width", label="Width (mm)", min=10.0, max=120.0)
            ui.slider_float("bevel", label="Bevel (mm)", min=0.0, max=10.0)
        ui.button("add_layer", label="+ Add Layer", rebuild=False, action=self._add_layer)
        for i, name in enumerate(self.layers):
            ui.text(f"• {name}", key=f"layer_{i}")

    def on_param_change(self, key: str, value) -> None:
        if key == "width":
            max_b = round(float(value) * 0.25, 1)
            self.set_ui_range("bevel", min=0.0, max=max_b)
            self.set_ui_label("bevel", f"Bevel (max {max_b} mm)")
            self.set_ui_enabled("bevel", float(value) >= 20.0)

    def _add_layer(self) -> None:
        self.layers.append(f"Layer {len(self.layers) + 1}")
        self.request_ui_rebuild()
```

---

## Example 4 — Custom Viewport HUDs (Screen-Space, 3D World-Space & Interactive Tweaks)

Scenes can place custom HUD overlays directly over the 3D viewport — both anchored to screen corners and pinned to 3D `(x, y, z)` points on the model — and include **interactive tweak controls** inside them (sliders, checkboxes, buttons, combos, etc.):

| Helper | Space | Purpose |
| :--- | :--- | :--- |
| `with ui.hud_panel(title, key=..., anchor="top-right", ...):` | Screen-space | Floating translucent overlay panel anchored to `top-left`, `top-right`, `bottom-left`, `bottom-right`, `top-center`, or `bottom-center`. Accepts any `SceneUI` widgets inside! |
| `with ui.world_hud(position=(x, y, z), title=..., key=..., leader_line=True):` | 3D World-space | Floating interactive card pinned to a 3D point `(x, y, z)` in mm with an anchor dot + leader line. Follows the model as you orbit/zoom and updates live via `self.set_hud_position(key, (x, y, z))`. |
| `ui.hud_badge(text, key=..., position=None\|(x, y, z), anchor=...)` | Screen or 3D | Compact floating text pill (status tag, material badge, or 3D callout). |
| `ui.hud_line(start, end, key=..., label=..., arrow_start=..., arrow_end=...)` | 3D World-space | 3D dimension/callout line between two points with optional arrowheads and midpoint label. |
| `ui.hud_marker(position, key=..., label=..., radius=5.0)` | 3D World-space | 3D crosshair/dot marker with optional label. |
| `ui.hud_handle(key, position, params=..., mode="axis"\|"plane"\|"rotate", ...)` | 3D World-space | Directly draggable 3D handle (`diamond`, `ring`, `arrow`, `circle`) on the scene that adjusts 1 or more parameters live (1D axis drag, 2D multi-parameter plane drag, or 3D rotation around a pivot). |

> **Automatic Sidebar ↔ HUD Synchronization:** Any controls that share the same parameter `key` (for example, `ui.input_float("length", label="Length (mm)")` in the sidebar and `ui.slider_float("length", label="Length")` in a floating HUD) stay automatically two-way synchronized with zero extra boilerplate — even across different widget types and labels!

```python
class BracketWithHUDScene(CadScene):
    name = "Bracket with Interactive HUD"

    def __init__(self):
        super().__init__()
        self.width = 60.0
        self.hole_dia = 8.0
        self.model = self.construct_model()

    def setup_ui(self, ui: SceneUI) -> None:
        # Floating screen-space tweak bar in the top-right corner
        with ui.hud_panel("Quick Tweaks", key="quick_hud", anchor="top-right", width=220):
            ui.slider_float("width", label="Width", min=30.0, max=120.0)
            ui.button("reset", label="Reset", action=self._reset)

        # Interactive 3D HUD pinned right next to the mounting hole on the model
        with ui.world_hud(position=(self.width * 0.3, 0.0, 8.0), title="Hole", key="hole_hud"):
            ui.slider_float("hole_dia", label="Dia (mm)", min=3.0, max=16.0)

        # 3D dimension line & screen badge
        ui.hud_line((-self.width / 2, -18, 0), (self.width / 2, -18, 0),
                    key="w_dim", label=f"{self.width:.0f} mm", arrow_start=True, arrow_end=True)
        ui.hud_badge("PLA • 0.2 mm", anchor="bottom-left")

    def on_param_change(self, key: str, value) -> None:
        if key == "width":
            w = float(value)
            self.set_hud_position("hole_hud", (w * 0.3, 0.0, 8.0))
            self.set_ui("w_dim", start=(-w / 2, -18, 0), end=(w / 2, -18, 0), label=f"{w:.0f} mm")
```
