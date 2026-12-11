# Scene Loading Progress Bar & Custom Stages

Whenever the viewer opens a scene, switches scenes, reloads (`F5`), or receives an update over CollabBridge, it builds the scene on a background thread and displays a live progress bar so the window never freezes.

## What It Outputs by Default

- **Where it appears**:
    - **Viewer startup, scene switch, and `F5` reload**: Pinned at the top of the **Properties Panel** (directly below Undo/Redo, always visible even if all panels are folded, and auto-sized to the visible panel width).
    - **CollabBridge updates (`push-code`, `push-project`, `scene`, `reload`)**: Automatically shown in a centered floating **Bridge Loading Popup** over the viewport.
- **Default behavior (zero code required)**:
    - If a scene never calls `report_progress()`, the bar stays in **indeterminate activity mode** (a pulsing bar + spinner).
    - Header text: `Loading: <scene_name>`
    - Progress bar overlay: `Building geometry... (1.4s)` (or `Reloading script & building geometry... (1.4s)` on `F5` reload)
    - Status footer: `Loading '<scene_name>': Building geometry... (1.4s)`
- **When your scene reports a real percentage (`0.0..1.0`)**:
    - The bar switches to exact fill (`0%` → `100%`).
    - Progress bar overlay: `55%  Carving Voronoi cracks...`
    - Status footer: `Loading '<scene_name>': 55% - Carving Voronoi cracks... (2.1s)`

![Scene loading progress bar pinned at the top of the Properties Panel showing percentage and custom stage text](../../images/viewer/loading_progress_bar.png)

---

## Reporting Progress & Adding Custom Stages

`BaseScene` / `CadScene` provides three methods (plus a module-level helper for external functions), all safe no-ops when running headlessly (`cad save` / `cad check`):

| Method / Function | Parameters | Behavior |
| :--- | :--- | :--- |
| `self.report_progress(progress=None, stage=None)` | `progress: Optional[float]` (`0.0..1.0`, clamped)<br>`stage: Optional[str]` (custom text) | Updates the progress bar fraction and/or custom stage label. Pass `progress=None` to update only the stage text; pass `stage=None` to update only the percentage. Also updates `self.status_message`. |
| `self.set_progress(progress=None, stage=None)` | Same as above | Alias for `self.report_progress(...)`. |
| `self.set_loading_stage(stage: str)` | `stage: str` | Shorthand for `self.report_progress(progress=None, stage=stage)` — updates only the custom stage text while keeping the bar indeterminate (or keeping the last reported percentage). |
| `report_scene_progress(progress=None, stage=None)` | Same as above (imported from `cad.scene.base`) | Thread-local helper you can call from **standalone functions or helper modules** that don't have access to `self`. |

---

## Examples

### 1. Multi-Stage Percentage + Dynamic Stage Text

```python
from cad.scene import CadScene, ObjectGroup
from cad.core.presets import RockModel


class RockFieldScene(CadScene):
    name = "Rock Field"

    def __init__(self):
        super().__init__()
        self.count = 12
        self.model = self.construct_model()

    def construct_model(self):
        rocks = []
        for i in range(self.count):
            frac = i / float(self.count)
            self.report_progress(frac, f"Sculpting rock {i + 1}/{self.count}...")
            rocks.append(RockModel(radius=10.0, seed=i, position=(i * 18.0, 0.0, 0.0)))

        self.report_progress(0.95, "Finalizing assembly...")
        group = ObjectGroup(rocks, name="RockField")
        self.report_progress(1.0, "Ready")
        return group
```

### 2. Indeterminate Stage-Only Updates (No Percentage Needed)

When you don't know the exact total time of each step, call `self.set_loading_stage(...)` so the bar stays smoothly animated while telling the user what step is running:

```python
from cad.scene import FileModel
from cad.core.sdf import SDFGroup, SolidifyOp

def construct_model(self):
    self.set_loading_stage("Loading external 3MF mesh...")
    part = FileModel("assets/housing.3mf")

    self.set_loading_stage("Solidifying internal cavities...")
    return SDFGroup([part], operation=SolidifyOp(algorithm="manifold"))
```

### 3. Reporting Progress From Helper Modules (`report_scene_progress`)

```python
from cad.scene.base import report_scene_progress


def build_heavy_terrain_helper(noise, radius: float):
    report_scene_progress(0.3, "Sampling noise grid...")
    # ...
    report_scene_progress(0.8, "Building watertight skirt...")
    # ...
```

!!! tip "Integration With Async Buttons"
    Calling `self.report_progress(...)` or `report_scene_progress(...)` automatically updates **both** the scene loading progress bar and any [`self.add_async_button(...)`](custom-ui.md#example-2-non-blocking-async-buttons-add_async_button-progress-reporting) buttons in your custom UI.
