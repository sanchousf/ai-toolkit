# Animated Scenes (`is_animated`)

By default, the viewer assumes scenes are stationary: it returns the cached `self.model` and reuses uploaded GPU vertex buffers (VBOs) until a parameter or file changes.

To create a **live 60 FPS animated scene**, you need **both**:

1. **`is_animated = True`** (as a class attribute, a toggleable instance attribute `self.is_animated = True/False` for Play/Pause, or on the returned `model`): Tells the viewer's render loop to call `renderer.mark_dirty(reload_geometry=True)` so GPU VBOs re-upload and selected-object info labels update every frame.
2. **Override `get_model(self)`**: Updates time-dependent transforms (object `position` / `rotation` or `Bone.rotation_euler`) using `time.perf_counter()` and returns `self.model` (or returns cached `self.model` when paused).

!!! tip "Keep Per-Frame Work Lightweight"
    Always construct your meshes **once in `__init__()`** and store them on `self` (`self.base`, `self.arm`, `self.model`). Inside `get_model()`, only update fast transforms or bone rotations — never re-run CSG booleans or SDF meshing every frame.

## Example — Animated Robot Arm With Play/Pause Toggle

```python
import time
import numpy as np
from cad.scene import CadScene, BoxModel, CylinderModel, ObjectGroup


class AnimatedRobotArmScene(CadScene):
    name = "Animated Robot Arm"

    def __init__(self):
        super().__init__()
        # Toggleable instance flag (set True by default, or controlled via a UI checkbox)
        self.is_animated: bool = True

        # Build all static geometry ONCE in __init__
        self.base = CylinderModel(radius=15.0, height=6.0, color=(50, 100, 205, 255), name="Base")
        self.arm = BoxModel(
            length=30.0,
            width=6.0,
            height=6.0,
            position=(0.0, 0.0, 9.0),
            color=(230, 130, 30, 255),
            name="Arm",
        )
        self.model = ObjectGroup([self.base, self.arm], name="RobotArm")

    def construct_model(self):
        return self.model

    # Override get_model() to update transforms when animating, or return cached model when paused
    def get_model(self):
        if self.is_animated:
            t = time.perf_counter()
            angle = float(np.sin(t * 2.5) * 45.0)  # Oscillate between -45° and +45°
            self.arm.rotation = (0.0, 0.0, angle)
        return self.model

    def setup_ui(self, parent_tag: str, on_change_callback=None):
        import dearpygui.dearpygui as dpg

        dpg.add_checkbox(
            label="Play Animation",
            default_value=self.is_animated,
            parent=parent_tag,
            callback=lambda s, v: setattr(self, "is_animated", bool(v)),
        )
```

![Live interactive skeletal animation and rigging in the CAD viewer](../../images/cad_viewer_rigging.png)
