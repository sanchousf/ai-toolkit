# Custom Scene UI & Async Buttons

Every `CadScene` can expose its own interactive controls — sliders, checkboxes, dropdowns, preset buttons, and non-blocking async rebuild buttons — directly inside the 3D viewer.

![Parametric CAD Feature Explorer — Scene Controls](../../images/cad_viewer_parametric.png)

## Where to Find Custom Scene UI in the Viewer

When you open a scene that implements `setup_ui()`, its widgets appear inside the left **Properties Panel**:

> **Properties Panel → `SCENE & SELECTION` → `Scene Controls`** *(right below Selected Object Properties)*

Whenever you switch scenes or hot-reload a `.py` file, the viewer automatically clears and rebuilds the **Scene Controls** section for the active scene.

---

## Powered by Dear PyGui

Custom scene UIs are built with **[Dear PyGui](https://github.com/hoffstadt/DearPyGui)** (`import dearpygui.dearpygui as dpg`), a fast, GPU-accelerated Python GUI framework based on Dear ImGui.

- **Official Dear PyGui Documentation**: [dearpygui.readthedocs.io](https://dearpygui.readthedocs.io/en/latest/)
- **Common Widgets**: `dpg.add_slider_float`, `dpg.add_slider_int`, `dpg.add_checkbox`, `dpg.add_combo`, `dpg.add_input_float`, `dpg.add_button`, `dpg.add_text`, `dpg.add_separator`, `dpg.add_collapsing_header`.

### Layout Best Practices for the Properties Panel

- Always pass `parent=parent_tag` (or attach inside a container whose parent is `parent_tag`).
- Keep slider/combo widths around **`180–220 px`** with short labels so controls stay readable without horizontal scrolling (users can also drag the splitter to widen the panel).
- Group large parameter sets into `dpg.collapsing_header(...)` blocks.

---

## Example 1 — Live Parametric Controls (`setup_ui`)

For fast geometry updates (`< 100 ms`), rebuild `self.model` and invoke `on_change_callback()` directly inside widget callbacks:

```python
from cad.scene import CadScene, RoundedBoxModel, CylinderModel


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

    def setup_ui(self, parent_tag: str, on_change_callback=None):
        import dearpygui.dearpygui as dpg

        def _rebuild():
            self.model = self.construct_model()
            if on_change_callback:
                on_change_callback()

        dpg.add_combo(
            label="Style",
            items=["Rounded", "Sharp"],
            default_value=self.shape_style,
            width=190,
            parent=parent_tag,
            callback=lambda s, v: (setattr(self, "shape_style", str(v)), _rebuild()),
        )
        dpg.add_slider_float(
            label="Length (mm)",
            default_value=self.length,
            min_value=30.0,
            max_value=160.0,
            width=190,
            parent=parent_tag,
            callback=lambda s, v: (setattr(self, "length", float(v)), _rebuild()),
        )
        dpg.add_checkbox(
            label="Center Mounting Hole",
            default_value=self.with_hole,
            parent=parent_tag,
            callback=lambda s, v: (setattr(self, "with_hole", bool(v)), _rebuild()),
        )
```

---

## Example 2 — Non-Blocking Async Buttons (`add_async_button`) & Progress Reporting

For heavy rebuilds (high-poly terrain, `tessellate()` + `displace()`, dense `SDFGroup` meshing, or cavity solidification), rebuilding synchronously inside a slider callback would freeze the viewport.

Instead:
1. Let sliders/checkboxes only update attributes on `self` (instant, zero lag).
2. Add a non-blocking button with **`self.add_async_button(...)`** that runs `construct_model()` (or any custom `action=`) on a **background thread** while displaying live progress percentage, stage text, and elapsed time right on the button!
3. Call **`self.report_progress(progress, stage)`** inside `construct_model()` (see [Loading Progress & Stages](progress.md)) to stream real percentage updates (`0.0..1.0`) to both the async button and the viewer's scene-loading progress bar.

### `add_async_button` Parameters

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `parent_tag` | *(required)* | DearPyGui parent container tag (pass `parent_tag` from `setup_ui`). |
| `on_change_callback` | `None` | Viewer refresh callback invoked automatically on the main UI thread when the background task finishes. |
| `label` | `"Apply Changes"` | Idle button label. |
| `busy_label` | `"Applying... {percent}%"` | Format string while running — supports `{percent}`, `{pct}`, `{progress}`, `{elapsed}`, `{time}`, `{stage}` — or a callable `(progress, elapsed_s, stage) -> str`. |
| `action` | `None` | Custom zero-arg callable to run in the background; defaults to `self.model = self.construct_model()`. |
| `tick_interval` | `0.25` | Refresh interval in seconds for elapsed-time updates on the button label. |

### `busy_label` Placeholders & Custom Formatter

When `busy_label` is a string, Python's `str.format(...)` is evaluated on every `report_progress()` call and every `tick_interval` seconds with these exact variables:

| Placeholder | Type | Meaning & Source | Formatting Example |
| :--- | :--- | :--- | :--- |
| `{percent}` *(alias: `{pct}`)* | `int` (`0`–`100`) | Rounded integer percentage computed from the `progress` (`0.0..1.0`) passed to `self.report_progress(progress, stage)`. | `"{percent}%"` → `"55%"` |
| `{progress}` | `float` (`0.0`–`1.0`) | Raw clamped fractional progress from `self.report_progress()`. Useful with Python format specs. | `"{progress:.0%}"` → `"55%"`, `"{progress:.2f}"` → `"0.55"` |
| `{elapsed}` *(alias: `{time}`)* | `float` (seconds) | Wall-clock seconds elapsed since the button was clicked. Use a format spec like `:.1f` so it doesn't print raw decimals. | `"{elapsed:.1f}s"` → `"2.3s"` |
| `{stage}` | `str` | Latest stage text passed to `self.report_progress(..., stage="...")` (starts as `""` until first reported). | `"{stage} ({percent}%)"` → `"Generating heightfield... (55%)"` |

You can also pass a **callable** `(progress: float, elapsed_s: float, stage: str) -> str` for dynamic formatting (for example, showing a clean fallback before the first stage is reported):

```python
self.add_async_button(
    parent_tag,
    on_change_callback=on_change_callback,
    label="Rebuild Terrain",
    busy_label=lambda p, dt, stage: (
        f"{stage} ({int(p * 100)}%, {dt:.1f}s)" if stage else f"Working... {dt:.1f}s"
    ),
)
```

### Complete Async Scene Example

```python
from cad.scene import CadScene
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

    def setup_ui(self, parent_tag: str, on_change_callback=None):
        import dearpygui.dearpygui as dpg

        dpg.add_slider_float(
            label="Height Scale",
            default_value=self.height_scale,
            min_value=1.0,
            max_value=15.0,
            width=190,
            parent=parent_tag,
            callback=lambda s, v: setattr(self, "height_scale", float(v)),
        )
        dpg.add_input_int(
            label="Seed",
            default_value=self.seed,
            width=190,
            parent=parent_tag,
            callback=lambda s, v: setattr(self, "seed", int(v)),
        )

        # Non-blocking rebuild button with live % + stage + elapsed time
        self.add_async_button(
            parent_tag,
            on_change_callback=on_change_callback,
            label="Rebuild Terrain",
            busy_label="{stage} ({percent}%, {elapsed:.1f}s)",
        )
```
