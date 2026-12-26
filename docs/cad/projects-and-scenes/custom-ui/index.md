# Custom Scene UI & Viewport HUDs

Every `CadScene` / `BaseScene` can expose its own interactive controls — sliders, vectors, tabs, trees, file pickers, non-blocking async buttons, **floating viewport HUD panels**, and **directly draggable 3D handles** — using the sandbox-safe **`SceneUI`** API.

![Custom SceneUI Showcase — Tabs, Callouts, Progress Bar, and Dynamic Controls](../../../images/ui/ui_showcase_overview.png)

## Why `SceneUI`?

Because scenes execute inside an **isolated out-of-process OS sandbox** (with no direct access to the host viewer's GUI or desktop), scenes declare their interface with `cad.scene.SceneUI` inside `setup_ui(self, ui: SceneUI)`:

- **Pure JSON across IPC:** The worker sends a validated, JSON-serializable UI & HUD spec to the trusted host viewer, which renders native Dear PyGui widgets and 60 FPS OpenGL/drawlist overlays.
- **Automatic attribute binding:** Value widgets bind directly to `self.<key>`, read `getattr(self, key)` when `default` is omitted, clamp/coerce incoming edits, and invoke `on_change`, `on_param_change`, and `construct_model()`.
- **Flexible & code-driven:** Change widget visibility, ranges, labels, options, callouts, and 3D HUD positions dynamically from Python callbacks — or rebuild the entire control tree with `self.request_ui_rebuild()`.
- **Automatic Sidebar ↔ HUD Sync:** Controls sharing the same parameter `key` stay two-way synchronized across the Properties sidebar, screen-space HUDs, and 3D world-space HUDs.

![Interactive Screen-Space & 3D World-Space HUDs](../../../images/ui/hud_elements_overview.png)

---

## Where Controls Appear

- **Sidebar Controls:** Appear inside **Properties Panel → `SCENE & SELECTION` → `Scene Controls`**.
- **Viewport HUDs:** Float directly over the **3D Viewport** (anchored to screen corners or pinned to 3D `(x, y, z)` points on your model).

Whenever you switch scenes or hot-reload a `.py` file, the viewer automatically clears and rebuilds both **Scene Controls** and **Viewport HUDs** for the active scene.

---

## Quick Start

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

### Ready-to-Run Demo Scenes

```bash
cad -f cad/scenes/ui_showcase_demo.py
```

```bash
cad -f cad/scenes/hud_interactive_demo.py
```

---

## In This Section

- **[UI Elements Reference](ui-elements.md)** — Complete catalog of containers, sliders, vectors, numeric inputs, lists, trees, tabs, callouts, progress bars, and `ui.file_picker`.
- **[Dynamic & Code-Driven UI](dynamic-ui.md)** — `on_param_change()`, imperative `set_ui_*()` mutations, keyed containers, `visible_when`/`enabled_when`, and structural `request_ui_rebuild()`.
- **[Async Buttons & Progress](async-buttons.md)** — Non-blocking heavy rebuilds with `ui.async_button()`, `busy_label` placeholders, and `self.report_progress()`.
- **[Viewport HUD Elements](hud-elements.md)** — Reference for `ui.hud_panel`, `ui.world_hud`, `ui.hud_badge`, `ui.hud_line`, `ui.hud_marker`, and `ui.hud_handle`.
- **[Interactive HUDs & 3D Handles](interactive-hud.md)** — Foldable screen/3D tweak cards and directly draggable 3D handles (`axis`, `plane`, `rotate`).
- **[Syncing Sidebar UI & HUDs](syncing-ui-and-hud.md)** — Simple and complex patterns for two-way synchronization between sidebar controls, floating HUDs, and 3D handles.
