# Scene Authoring & Workspace Configuration

## Authoring a Parametric `CadScene`

```python
from cad.scene import CadScene, BoxModel, CylinderModel


class BracketScene(CadScene):
    name = "Parametric Bracket"

    def __init__(self):
        super().__init__()
        self.length = 60.0
        self.hole_radius = 4.0
        self.model = self.construct_model()

    def construct_model(self):
        self.report_progress(0.2, "Building base plate...")
        base = BoxModel(self.length, 40.0, 8.0)
        self.report_progress(0.7, "Cutting mounting hole...")
        hole = CylinderModel(self.hole_radius, 12.0)
        result = base.difference(hole)
        self.report_progress(1.0, "Done")
        return result

    def setup_ui(self, parent_tag: str, on_change_callback=None):
        import dearpygui.dearpygui as dpg

        dpg.add_slider_float(
            label="Length (mm)",
            default_value=self.length,
            min_value=20.0,
            max_value=150.0,
            width=210,
            parent=parent_tag,
            callback=lambda s, v: setattr(self, "length", float(v)),
        )
        # Non-blocking rebuild button with live progress & elapsed time
        self.add_async_button(
            parent_tag,
            on_change_callback=on_change_callback,
            label="Rebuild Bracket",
            busy_label="Rebuilding... {percent}% ({elapsed})",
        )
```

## Progress Reporting & Async Rebuild Buttons

- **`self.report_progress(progress, stage)`**: Reports fractional progress (`0.0..1.0` or `None` for indeterminate) and a stage label to the viewer's scene loading progress bar, bridge loading popup, and async scene buttons.
- **`self.add_async_button(...)`**: Runs heavy `construct_model()` rebuilds on a background thread without freezing the 3D viewport, updating the button label with live `{percent}`, `{stage}`, and `{elapsed}` values.

## Workspace Configuration (`cad.config.json`, `.cadrc`, `pyproject.toml`)

```json
{
  "scenes_dir": ["scenes", "../shared_scenes"],
  "default_scene": "parametric_demo",
  "units": "mm",
  "export_dir": "output",
  "printer_bed": "bambu",
  "bridge_port": 8765
}
```

- **Multiple Scene Folders**: `scenes_dir` accepts either a single path string (`"scenes"`) or a list of paths (`["scenes", "../shared_scenes"]`). You can also use the plural `scenes_dirs` key; relative paths are resolved against the config file's directory.
- **Layered Editor Settings**: Viewer preferences (render mode, selection highlight, camera/gizmo/grid settings, and folded `panel_sections` states) layer automatically from **Built-in Defaults → Global User Settings → Workspace `.cad/settings.json`**.
