# Dynamic & Code-Driven UI

You are **not** limited to static layouts or preset `visible_when` rules. Scenes can dynamically mutate any widget or container directly from Python code and callbacks — with zero flicker, preserving scroll position, and working identically across the OS sandbox IPC boundary.

![Dynamic SceneUI — Live Callout Severity, Dynamic Slider Ranges, Material Presets, and Tier Tree Rebuilds](../../../images/ui/dynamic_ui_demo.webp)

---

## 1. Imperative Live Mutations (`set_ui_*`)

Call any of these methods on `self` inside `on_param_change()`, per-widget `on_change=` / `action=` callbacks, or `construct_model()`. Multiple calls on the same `key` merge cleanly:

| Method | Effect |
| :--- | :--- |
| [`self.set_ui_visible(key, visible)`][cad.scene.base.BaseScene.set_ui_visible] | Show or hide any keyed widget or container (`section`, `group`, `tree_node`, `tab`, HUD) |
| [`self.set_ui_enabled(key, enabled)`][cad.scene.base.BaseScene.set_ui_enabled] | Enable or disable any keyed widget or container |
| [`self.set_ui_label(key, label)`][cad.scene.base.BaseScene.set_ui_label] | Dynamically rename buttons, sliders, sections, or tabs |
| [`self.set_ui_range(key, min=..., max=...)`][cad.scene.base.BaseScene.set_ui_range] | Recompute numeric slider/drag/input bounds live (also updates parameter clamping!) |
| [`self.set_ui_options(key, items, value=...)`][cad.scene.base.BaseScene.set_ui_options] | Replace choices of a `combo`, `listbox`, or `radio_buttons` widget |
| [`self.set_ui_open(key, is_open)`][cad.scene.base.BaseScene.set_ui_open] | Programmatically expand or collapse a `section` or `tree_node` |
| [`self.set_ui_value(key, value)`][cad.scene.base.BaseScene.set_ui_value] | Push a computed value back to a control and update `self.<key>` |
| [`self.set_ui_text(key, content, color=...)`][cad.scene.base.BaseScene.set_ui_text] | Update a keyed `ui.text` widget |
| [`self.set_ui_progress(key, value, overlay=...)`][cad.scene.base.BaseScene.set_ui_progress] | Update a `ui.progress_bar` (`0.0..1.0` + overlay text) |
| [`self.set_ui_callout(key, content, level=..., title=...)`][cad.scene.base.BaseScene.set_ui_callout] | Update a `ui.callout` card's message, title, and severity (`info`/`success`/`warning`/`error`) |
| [`self.set_hud_position(key, position)`][cad.scene.base.BaseScene.set_hud_position] | Move a keyed 3D `world_hud`, `hud_badge`, `hud_marker`, or `hud_handle` live |
| [`self.set_ui(key, ...)`][cad.scene.base.BaseScene.set_ui] | Batch multiple properties in one call |
| [`self.request_ui_rebuild()`][cad.scene.base.BaseScene.request_ui_rebuild] | Re-run `setup_ui(ui)` to structurally add/remove/reorder widgets |

---

## 2. Centralized `on_param_change(self, key, value)` Hook

Override `on_param_change(self, key: str, value: Any)` on `BaseScene` to keep all dynamic UI logic in one clean Python method instead of scattering callbacks across widgets:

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
            if self.bevel > max_b:
                self.set_ui_value("bevel", max_b)

    def _add_layer(self) -> None:
        self.layers.append(f"Layer {len(self.layers) + 1}")
        self.request_ui_rebuild()
```

---

## 3. Structural UI Rebuilds (`request_ui_rebuild`) & UI-Only Buttons

When you need to **add, remove, or reorder** widgets dynamically (like the `+ Add Tier` / `- Remove Tier` stack in `ui_showcase_demo.py`):

1. Write normal Python `if`/`for` loops inside `setup_ui(self, ui: SceneUI)`.
2. Call `self.request_ui_rebuild()` from any callback.
3. Pass `rebuild=False` on UI-only buttons (`ui.button("add_layer", ..., rebuild=False)`) so clicking them refreshes the UI immediately **without** triggering an unnecessary 3D mesh rebuild.

---

## 4. Declarative Shorthand (`visible_when` & `enabled_when`)

For simple conditional visibility or enabling, you can also attach `visible_when` or `enabled_when` directly to any widget or container:

```python
ui.slider_float(
    "rib_angle",
    label="Rib Angle (deg)",
    min=-60.0,
    max=60.0,
    visible_when={"with_rib": True},
)
```

Supported condition forms:
- Exact match: `{"profile": "Rounded"}`
- List membership: `{"profile": ["Rounded", "Hex"]}`
- Operator dicts: `{"radius": {"$gt": 5.0}}` (`$eq`, `$ne`, `$in`, `$not_in`, `$gt`, `$gte`, `$lt`, `$lte`)

See [cad/scenes/ui_showcase_demo.py](https://github.com/sanchousf/ai-toolkit/blob/main/cad/scenes/ui_showcase_demo.py) for a complete runnable example.
