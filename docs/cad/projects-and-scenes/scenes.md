# Scenes & Multi-Module Composition

Every `.py` file inside your configured `scenes_dir` (ignoring files starting with `_`) is automatically discovered by `cad`, `cad save`, and `cad check`.

## `CadScene` Lifecycle

A scene is a Python class inheriting from `CadScene` (an alias of `BaseScene`):

1. **`name`**: Human-readable display name shown in the viewer's **Scene Selector** dropdown.
2. **`__init__(self)`**: Calls `super().__init__()`, initializes parametric attributes (dimensions, seeds, toggles), and sets **`self.model = self.construct_model()`**.
3. **`construct_model(self)`**: Builds and returns the root `MeshObject`, `ObjectGroup`, or `SDFGroup` representing the 3D scene.
4. **`setup_ui(self, parent_tag, on_change_callback=None)`** *(optional)*: Adds custom DearPyGui sliders, checkboxes, combos, or non-blocking **`self.add_async_button(...)`** controls inside the **Scene Controls** section.
5. **`self.report_progress(progress, stage)`** *(optional)*: Streams fractional progress (`0.0..1.0`) and stage text to the viewer's loading progress bar, bridge popup, and async buttons.
6. **Live Auto-Reload**: Whenever you save a `.py` scene file on disk (with **Auto-reload** enabled), the viewer automatically reloads the module and updates the 3D viewport.

---

## Example 1 — Simple Scene With One Box

Create `scenes/simple_box.py`:

```python
from cad.scene import CadScene, BoxModel


class SimpleBoxScene(CadScene):
    name = "Simple Box"

    def __init__(self):
        super().__init__()
        self.width = 40.0
        self.depth = 30.0
        self.height = 20.0
        self.model = self.construct_model()

    def construct_model(self):
        box = BoxModel(
            self.width,
            self.depth,
            self.height,
            color=(70, 150, 235, 255),
            name="MainBox",
        )
        return box
```

Run it directly:

```bash
cad scenes/simple_box.py
cad check scenes/simple_box.py --strict
cad save -f scenes/simple_box.py -o output/simple_box.stl
```

![Simple Box scene rendered in CAD](../../images/features/simple_box.png)

---

## Example 2 — Parent Scene Composing Two Child Scenes in Separate Modules

You can organize complex projects into reusable child scene modules and compose them in a parent assembly scene. Each child scene can still be opened and inspected on its own in the viewer!

### Child Scene 1: `scenes/base_plate.py`

```python
from cad.scene import CadScene, RoundedBoxModel, CylinderModel


class BasePlateScene(CadScene):
    name = "Base Plate"

    def __init__(self, width: float = 80.0, depth: float = 60.0, height: float = 12.0):
        super().__init__()
        self.width = width
        self.depth = depth
        self.height = height
        self.model = self.construct_model()

    def construct_model(self):
        plate = RoundedBoxModel(self.width, self.depth, self.height, radius=5.0, name="BasePlate")
        bore = CylinderModel(8.0, self.height + 4.0)
        part = plate.difference(bore)
        part.name = "BasePlate"
        part.color = (75, 130, 200, 255)
        return part
```

### Child Scene 2: `scenes/top_cap.py`

```python
from cad.scene import CadScene, RoundedBoxModel, CylinderModel


class TopCapScene(CadScene):
    name = "Top Cap"

    def __init__(self, width: float = 80.0, depth: float = 60.0, thickness: float = 4.0):
        super().__init__()
        self.width = width
        self.depth = depth
        self.thickness = thickness
        self.model = self.construct_model()

    def construct_model(self):
        cap = RoundedBoxModel(self.width, self.depth, self.thickness, radius=5.0)
        peg = CylinderModel(7.6, 8.0).translate(0.0, 0.0, -4.0)
        part = cap.union(peg)
        part.name = "TopCap"
        part.color = (225, 165, 70, 255)
        return part
```

### Parent Scene: `scenes/enclosure_parent.py`

```python
from cad.scene import CadScene, ObjectGroup
from base_plate import BasePlateScene
from top_cap import TopCapScene


class EnclosureParentScene(CadScene):
    name = "Enclosure Assembly (Parent)"

    def __init__(self):
        super().__init__()
        self.gap = 6.0  # Vertical preview gap between base and cap
        self.model = self.construct_model()

    def construct_model(self):
        self.report_progress(0.25, "Building Base Plate...")
        base_model = BasePlateScene(width=80.0, depth=60.0, height=12.0).model

        self.report_progress(0.65, "Building Top Cap...")
        cap_model = TopCapScene(width=80.0, depth=60.0, thickness=4.0).model
        cap_model.translate(0.0, 0.0, 12.0 + self.gap)

        self.report_progress(1.0, "Assembling...")
        return ObjectGroup([base_model, cap_model], name="EnclosureAssembly")

    def setup_ui(self, parent_tag: str, on_change_callback=None):
        import dearpygui.dearpygui as dpg

        dpg.add_slider_float(
            label="Cap Gap (mm)",
            default_value=self.gap,
            min_value=0.0,
            max_value=30.0,
            width=210,
            parent=parent_tag,
            callback=lambda s, v: setattr(self, "gap", float(v)),
        )
        self.add_async_button(
            parent_tag,
            on_change_callback=on_change_callback,
            label="Rebuild Assembly",
            busy_label="Rebuilding... {percent}% ({elapsed:.1f}s)",
        )
```

!!! tip "Alternative: Loading Child Scenes via `FileModel`"
    You can also load an external `.py` scene file by path using `FileModel("scenes/base_plate.py", position=(0, 0, 0))` — useful when composing scenes across different directories without modifying `sys.path`.

![Enclosure parent scene composing Base Plate and Top Cap child scenes](../../images/features/parent_child_assembly.png)
