# Async Buttons & Progress Reporting

For heavy rebuilds — high-poly terrain, `tessellate()` + `displace()`, dense `SDFGroup` meshing, or cavity solidification — rebuilding synchronously on every slider drag would feel sluggish.

Instead, combine **`rebuild=False`** sliders with **`ui.async_button(...)`** and **`self.report_progress(...)`**:

![Non-Blocking Async Button — Live Stage, Percentage, and Elapsed Timer](../../../images/ui/async_button_progress.webp)

---

## How It Works

1. Set **`rebuild=False`** on expensive sliders/inputs so dragging only updates attributes on `self` (instant, zero lag).
2. Add **`ui.async_button(key, label=..., busy_label=..., action=self.construct_model)`** to execute the heavy rebuild on a background thread while the 3D viewport stays responsive.
3. Call **`self.report_progress(progress, stage)`** inside `construct_model()` (see [Loading Progress & Stages](../progress.md)) to stream real completion percentages and stage text over IPC directly onto the button label.

---

## `busy_label` Placeholders

| Placeholder | Type | Meaning & Source | Formatting Example |
| :--- | :--- | :--- | :--- |
| `{percent}` *(alias: `{pct}`)* | `int` (`0`–`100`) | Rounded integer percentage from `self.report_progress(progress, stage)` | `"{percent}%"` → `"55%"` |
| `{progress}` | `float` (`0.0`–`1.0`) | Raw clamped fractional progress | `"{progress:.0%}"` → `"55%"` |
| `{elapsed}` *(alias: `{time}`)* | `float` (seconds) | Wall-clock seconds elapsed since the button was clicked | `"{elapsed:.1f}s"` → `"2.3s"` |
| `{stage}` | `str` | Latest stage text passed to `self.report_progress(..., stage="...")` | `"{stage} ({percent}%)"` → `"Generating heightfield... (55%)"` |

---

## Complete Example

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

!!! tip "Works identically inside the OS sandbox"
    Inside a sandboxed worker, `self.report_progress()` streams lightweight `{"type": "progress", ...}` IPC frames to the host viewer while `construct_model()` is running, so the async button updates smoothly in real time.
