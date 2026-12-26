# Syncing & Mirroring Sidebar UI and Viewport HUDs

When a scene exposes controls in **both** the left Properties sidebar and floating viewport HUDs (or draggable 3D handles), keeping them synchronized is automatic — **just share the same parameter `key`**.

![Two-Way Synchronization Between Sidebar Properties, Floating Screen HUD, 3D World HUDs, and 3D Dimension Lines](../../../images/ui/hud_sidebar_sync.webp)

---

## How Automatic Same-Key Sync Works

- Every control declared with the same `key` (for example `"length"`) binds to the single attribute `self.length`.
- **Different widget types allowed:** Pair an exact `ui.input_float("length", ...)` in the sidebar with a fast `ui.slider_float("length", ...)` in a floating HUD and a `ui.hud_handle(..., params={"length": ...})` on the 3D mesh!
- **Different labels allowed:** Use full descriptive labels in the sidebar (`"Boss Height (mm)"`, `"Flange Height (mm)"`) and compact labels in 3D HUD cards (`"Height"` on both) with zero accidental collisions.
- **Type-safety guard:** `SceneUI` verifies that widgets sharing a `key` belong to the same value-type family (`float`, `int`, `bool`, `str`, `vec_float`, `vec_int`, `color`) and raises a clear `ValueError` if mismatched.

---

## Simple Example — Sidebar `input_float` ↔ Floating HUD `slider_float`

Zero extra callbacks or mirror boilerplate needed:

```python
from cad.scene import BaseScene, BoxModel, SceneUI


class SimpleSyncedBox(BaseScene):
    name = "Simple Synced Box"

    def __init__(self):
        super().__init__()
        self.length = 60.0
        self.width = 40.0
        self.height = 20.0
        self.model = self.construct_model()

    def construct_model(self):
        return BoxModel(self.length, self.width, self.height, name="Box")

    def setup_ui(self, ui: SceneUI) -> None:
        # Left Properties sidebar: exact numeric inputs with full labels
        with ui.section("Dimensions", default_open=True):
            ui.input_float("length", label="Length (mm)", min=10.0, max=150.0, step=2.0)
            ui.input_float("width", label="Width (mm)", min=10.0, max=150.0, step=2.0)
            ui.input_float("height", label="Height (mm)", min=5.0, max=100.0, step=2.0)

        # Top-right floating HUD: compact sliders sharing the exact same keys!
        with ui.hud_panel("Quick Size", key="quick_hud", anchor="top-right", width=210):
            ui.slider_float("length", label="L", min=10.0, max=150.0)
            ui.slider_float("width", label="W", min=10.0, max=150.0)
            ui.slider_float("height", label="H", min=5.0, max=100.0)
```

Typing `110` into **Length (mm)** in the sidebar immediately moves the **L** slider in the HUD to `110.0`, and dragging **L** in the HUD immediately updates **Length (mm)** in the sidebar.

---

## Complex Example — Multi-Panel Sync, Interdependent Bounds, 3D Handles & Live Readouts

In real parametric assemblies, changing one dimension often needs to:

1. Sync across **four** surfaces at once: sidebar `input_float`, screen-space `hud_panel` slider, 3D-pinned `world_hud` card, and a multi-parameter 3D `hud_handle`.
2. Dynamically clamp dependent bounds (e.g., `boss_radius` cannot exceed `width * 0.35`) via `self.set_ui_range()` and `self.set_ui_value()`.
3. Reposition 3D HUD anchors, markers, handles, and dimension lines live via `self.set_hud_position()` and `self.set_ui()`.

```python
import math
from cad.scene import BaseScene, BoxModel, CylinderModel, ObjectGroup, SceneUI, WedgeModel


class SyncedAssemblyScene(BaseScene):
    name = "Synced Bracket Assembly"

    def __init__(self):
        super().__init__()
        self.length = 76.0
        self.width = 44.0
        self.thickness = 8.0
        self.boss_radius = 10.0
        self.boss_height = 12.0
        self.rib_angle = 0.0
        self.model = self.construct_model()

    def _max_boss_radius(self) -> float:
        return round(max(4.0, min(18.0, self.width * 0.35)), 1)

    def _boss_anchor(self):
        return (self.length * 0.22, 0.0, self.thickness + self.boss_height)

    def _rib_pivot(self):
        return (-self.length * 0.5 + self.thickness, 0.0, self.thickness)

    def _rib_handle_pos(self):
        px, py, pz = self._rib_pivot()
        rad = math.radians(self.rib_angle)
        return (px + 24.0 * math.cos(rad), py + 24.0 * math.sin(rad), pz + 6.0)

    def _sync_dependent_ui_and_huds(self) -> None:
        # 1. Dynamically recompute & clamp dependent bounds
        max_r = self._max_boss_radius()
        self.set_ui_range("boss_radius", min=4.0, max=max_r)
        if self.boss_radius > max_r:
            self.set_ui_value("boss_radius", max_r)

        # 2. Relocate 3D world HUDs, handles, and dimension lines
        bx, by, bz = self._boss_anchor()
        half_l, half_w = self.length * 0.5, self.width * 0.5
        self.set_hud_position("boss_hud", (bx, by, bz))
        self.set_hud_position("drag_corner", (half_l, half_w, self.thickness))
        self.set_ui("drag_rib_angle", position=self._rib_handle_pos(), center=self._rib_pivot())
        self.set_ui(
            "dim_length",
            start=(-half_l, -half_w - 8.0, 0.0),
            end=(half_l, -half_w - 8.0, 0.0),
            label=f"L = {self.length:.1f} mm",
        )
        self.set_ui(
            "stats_badge",
            content=f"{self.length:.0f}×{self.width:.0f} mm • Boss R≤{max_r:.1f} • Rib {self.rib_angle:+.0f}°",
        )

    def construct_model(self):
        base = BoxModel(self.length, self.width, self.thickness, name="Base")
        boss = CylinderModel(self.boss_radius, self.boss_height, name="Boss").translate(
            self.length * 0.22, 0.0, self.thickness
        )
        rib = WedgeModel(24.0, 5.0, 20.0, ltx=1.5, name="Rib").translate(12.0, 0.0, 0.0)
        rib_pivot = ObjectGroup(name="Rib_Pivot", objects=[rib])
        if abs(self.rib_angle) > 1e-3:
            rib_pivot.rotate_z(self.rib_angle)
        px, py, pz = self._rib_pivot()
        rib_pivot.translate(px, py, pz)
        self.model = ObjectGroup(name="Assembly", objects=[base, boss, rib_pivot])
        self._sync_dependent_ui_and_huds()
        return self.model

    def on_param_change(self, key: str, value) -> None:
        self._sync_dependent_ui_and_huds()

    def setup_ui(self, ui: SceneUI) -> None:
        # Sidebar Properties
        with ui.section("Dimensions", default_open=True):
            ui.input_float("length", label="Length (mm)", min=45.0, max=130.0, step=2.0)
            ui.input_float("width", label="Width (mm)", min=26.0, max=80.0, step=2.0)
            ui.slider_float("boss_radius", label="Boss Radius (mm)", min=4.0, max=self._max_boss_radius())
            ui.slider_float("boss_height", label="Boss Height (mm)", min=4.0, max=32.0)
            ui.slider_float("rib_angle", label="Rib Angle (deg)", min=-60.0, max=60.0)

        # Screen-space Quick Tweaks HUD (same keys -> auto-synced!)
        with ui.hud_panel("Quick Tweaks", key="quick_hud", anchor="top-right", width=220):
            ui.slider_float("length", label="Length", min=45.0, max=130.0)
            ui.slider_float("width", label="Width", min=26.0, max=80.0)

        # 3D World HUD pinned to the Mounting Boss
        with ui.world_hud(self._boss_anchor(), title="Mounting Boss", key="boss_hud", width=205):
            ui.slider_float("boss_radius", label="Radius", min=4.0, max=self._max_boss_radius())
            ui.slider_float("boss_height", label="Height", min=4.0, max=32.0)

        # Draggable 3D Handles driving the exact same keys!
        ui.hud_handle(
            "drag_corner",
            position=(self.length * 0.5, self.width * 0.5, self.thickness),
            mode="plane",
            axis=(0, 0, 1),
            u_axis=(1, 0, 0),
            v_axis=(0, 1, 0),
            params={
                "length": {"axis": "u", "scale": 2.0, "min": 45.0, "max": 130.0},
                "width":  {"axis": "v", "scale": 2.0, "min": 26.0, "max": 80.0},
            },
            label="Resize (L × W)",
            shape="diamond",
        )
        ui.hud_handle(
            "drag_rib_angle",
            position=self._rib_handle_pos(),
            mode="rotate",
            axis=(0, 0, 1),
            center=self._rib_pivot(),
            params={"rib_angle": {"axis": "angle", "scale": 1.0, "min": -60.0, "max": 60.0}},
            label="Rotate Rib",
            shape="ring",
        )
        ui.hud_line((-self.length / 2, -self.width / 2 - 8, 0), (self.length / 2, -self.width / 2 - 8, 0),
                    key="dim_length", label=f"L = {self.length:.1f} mm", arrow_start=True, arrow_end=True)
        ui.hud_badge("Ready", key="stats_badge", anchor="bottom-left")
```

Run the full interactive demo in the viewer:

```bash
cad -f cad/scenes/hud_interactive_demo.py
```
