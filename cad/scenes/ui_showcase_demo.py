"""
Dynamic SceneUI & Flexible Code-Driven Controls Demonstration Scene.

Showcases:
1. Tabs (ui.tabs / ui.tab), Tree Nodes (ui.tree_node), Callouts (ui.callout), and Progress Bars
2. Vector & exact numeric widgets: ui.vec3, ui.input_float, ui.input_int, ui.radio_buttons, ui.listbox
3. Flexible code- & callback-driven UI via BaseScene.on_param_change():
   - Dynamic slider bounds (set_ui_range) & labels (set_ui_label)
   - Dynamic container visibility (set_ui_visible) & enabling (set_ui_enabled)
   - Live callout severity & progress meter updates (set_ui_callout / set_ui_progress)
   - Structural UI rebuilds via UI-only buttons (rebuild=False + request_ui_rebuild)
4. Host-mediated Safe File Picker (ui.file_picker) for optional mesh overlay.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

from cad.scene import (
    BaseScene,
    BoxModel,
    CylinderModel,
    FileModel,
    ObjectGroup,
    RegularPrismModel,
    RoundedBoxModel,
    SceneUI,
)


class UIShowcaseDemoScene(BaseScene):
    """Interactive showcase of SceneUI v2 widgets and code-driven dynamic UI."""

    __test__: bool = False
    name: str = "Dynamic UI & Widgets Showcase"

    MATERIAL_PRESETS: Dict[str, Dict[str, Any]] = {
        "PLA": {"color": (75, 165, 240), "density": 1.24, "min_wall": 1.2},
        "PETG": {"color": (65, 205, 145), "density": 1.27, "min_wall": 1.6},
        "ABS": {"color": (235, 155, 65), "density": 1.04, "min_wall": 2.0},
        "Nylon": {"color": (195, 130, 245), "density": 1.14, "min_wall": 2.2},
    }

    def __init__(self) -> None:
        super().__init__()
        self.profile: str = "Rounded"
        self.base_width: float = 64.0
        self.base_depth: float = 48.0
        self.base_height: float = 10.0
        self.corner_radius: float = 8.0
        self.offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.bolt_count: int = 4
        self.bolt_radius: float = 3.0
        self.material: str = "PLA"
        self.show_bolts: bool = True
        self.reference_mesh: str = ""
        self.tiers: List[float] = [18.0, 12.0]
        self.tier_enabled: List[bool] = [True, True]
        self.model: Any = None
        self.construct_model()

    def get_model(self) -> Any:
        if self.model is None:
            self.construct_model()
        return self.model

    def _compute_max_corner_radius(self) -> float:
        return round(max(1.0, min(self.base_width, self.base_depth) * 0.42), 1)

    def _update_live_diagnostics(self) -> None:
        mat = self.MATERIAL_PRESETS.get(self.material, self.MATERIAL_PRESETS["PLA"])
        max_r = self._compute_max_corner_radius()
        self.set_ui_range("corner_radius", min=1.0, max=max_r)
        self.set_ui_label("corner_radius", f"Corner Radius (max {max_r:.1f} mm)")
        self.set_ui_visible("rounded_opts", self.profile == "Rounded")
        self.set_ui_enabled("bolt_count", self.show_bolts)
        self.set_ui_enabled("bolt_radius", self.show_bolts)

        # Estimate mass and bed-fill ratio for live callout & progress bar
        vol_cm3 = (self.base_width * self.base_depth * self.base_height) / 1000.0
        for idx, r_tier in enumerate(self.tiers):
            if idx < len(self.tier_enabled) and self.tier_enabled[idx]:
                vol_cm3 += (math.pi * r_tier * r_tier * 8.0) / 1000.0
        mass_g = vol_cm3 * mat["density"]
        fill_ratio = min(1.0, (self.base_width * self.base_depth) / (160.0 * 160.0))

        self.set_ui_progress(
            "footprint_meter",
            fill_ratio,
            overlay=f"Footprint {int(round(fill_ratio * 100))}%  (~{mass_g:.1f} g {self.material})",
        )
        if self.base_height < mat["min_wall"] * 2.5:
            self.set_ui_callout(
                "design_callout",
                f"Base height ({self.base_height:.1f} mm) is thin for {self.material}. "
                f"Consider >= {mat['min_wall'] * 2.5:.1f} mm for rigidity.",
                level="warning",
                title="Thin Base Warning",
            )
        else:
            self.set_ui_callout(
                "design_callout",
                f"{self.profile} pedestal in {self.material} • {len(self.tiers)} tier(s) • ~{mass_g:.1f} g.",
                level="success",
                title="Design OK",
            )

    def construct_model(self) -> Any:
        mat = self.MATERIAL_PRESETS.get(self.material, self.MATERIAL_PRESETS["PLA"])
        base_col = mat["color"]
        parts: List[Any] = []

        if self.profile == "Rounded":
            r = min(self.corner_radius, self._compute_max_corner_radius())
            base_obj: Any = RoundedBoxModel(
                self.base_width,
                self.base_depth,
                self.base_height,
                radius=r,
                name="Pedestal_Base",
            )
        elif self.profile == "Hex":
            rad = min(self.base_width, self.base_depth) * 0.5
            base_obj = RegularPrismModel(
                sides=6,
                radius=rad,
                height=self.base_height,
                name="Pedestal_Base",
            )
        else:
            base_obj = BoxModel(
                self.base_width,
                self.base_depth,
                self.base_height,
                name="Pedestal_Base",
            )

        base_obj.color = base_col
        parts.append(base_obj)

        # Stacked procedural tiers
        z_cursor = self.base_height
        for idx, r_tier in enumerate(self.tiers):
            if idx < len(self.tier_enabled) and not self.tier_enabled[idx]:
                continue
            tier_h = 8.0
            cyl = CylinderModel(
                radius=max(4.0, float(r_tier)),
                height=tier_h,
                segments=32,
                name=f"Tier_{idx + 1}",
            ).translate(0.0, 0.0, z_cursor)
            cyl.color = (
                min(255, base_col[0] + 20 * (idx + 1)),
                min(255, base_col[1] + 10 * (idx + 1)),
                min(255, base_col[2] + 5 * (idx + 1)),
            )
            parts.append(cyl)
            z_cursor += tier_h

        # Optional perimeter bolt bosses
        if self.show_bolts and self.bolt_count > 0:
            ring_r = min(self.base_width, self.base_depth) * 0.36
            for i in range(int(self.bolt_count)):
                ang = (2.0 * math.pi * i) / int(self.bolt_count)
                bx = ring_r * math.cos(ang)
                by = ring_r * math.sin(ang)
                boss = CylinderModel(
                    radius=max(1.5, float(self.bolt_radius)),
                    height=self.base_height + 2.5,
                    segments=20,
                    name=f"BoltBoss_{i + 1}",
                ).translate(bx, by, 0.0)
                boss.color = (195, 205, 220)
                parts.append(boss)

        # Optional user-picked reference mesh staged by host ui.file_picker
        if self.reference_mesh:
            ref_path = Path(self.reference_mesh)
            if ref_path.is_file():
                try:
                    ref_obj = FileModel(str(ref_path), name="Picked_Reference")
                    ref_obj.translate(0.0, 0.0, z_cursor + 2.0)
                    parts.append(ref_obj)
                except Exception:
                    pass

        grp = ObjectGroup(name="UI_Showcase_Pedestal", objects=parts)
        ox, oy, oz = self.offset
        if ox != 0.0 or oy != 0.0 or oz != 0.0:
            grp.translate(ox, oy, oz)

        self.model = grp
        self._update_live_diagnostics()
        return self.model

    def on_param_change(self, key: str, value: Any) -> None:
        if key.startswith("tier_on_"):
            try:
                idx = int(key.split("_")[-1])
                if 0 <= idx < len(self.tier_enabled):
                    self.tier_enabled[idx] = bool(value)
            except ValueError:
                pass
        elif key in ("base_width", "base_depth"):
            max_r = self._compute_max_corner_radius()
            if self.corner_radius > max_r:
                self.set_ui_value("corner_radius", max_r)
        self._update_live_diagnostics()

    def _add_tier(self) -> None:
        if len(self.tiers) < 6:
            next_r = max(5.0, (self.tiers[-1] - 3.0) if self.tiers else 18.0)
            self.tiers.append(next_r)
            self.tier_enabled.append(True)
            self.request_ui_rebuild()
            self.construct_model()

    def _remove_tier(self) -> None:
        if len(self.tiers) > 1:
            self.tiers.pop()
            self.tier_enabled.pop()
            self.request_ui_rebuild()
            self.construct_model()

    def setup_ui(self, ui: SceneUI) -> None:
        ui.callout(
            "Adjust parameters below to see dynamic ranges, tabs, tree nodes, and live feedback.",
            level="info",
            title="Design Status",
            key="design_callout",
        )
        ui.progress_bar("footprint_meter", default=0.12, overlay="Footprint 12%")
        ui.spacer(4)

        with ui.tabs(key="main_tabs"):
            with ui.tab("Geometry"):
                ui.radio_buttons(
                    "profile",
                    items=["Rounded", "Box", "Hex"],
                    label="Base Profile",
                    horizontal=True,
                )
                ui.slider_float("base_width", label="Width (mm)", min=24.0, max=140.0)
                ui.slider_float("base_depth", label="Depth (mm)", min=24.0, max=140.0)
                ui.input_float("base_height", label="Height (mm)", min=3.0, max=40.0, step=1.0)
                with ui.group(key="rounded_opts"):
                    ui.slider_float(
                        "corner_radius",
                        label=f"Corner Radius (max {self._compute_max_corner_radius():.1f} mm)",
                        min=1.0,
                        max=self._compute_max_corner_radius(),
                    )
                ui.vec3("offset", label="Offset XYZ", min=-80.0, max=80.0, speed=0.5)

            with ui.tab("Tiers & Bolts"):
                with ui.tree_node(f"Tier Stack ({len(self.tiers)})", default_open=True, key="tier_tree"):
                    for idx, r_tier in enumerate(self.tiers):
                        t_key = f"tier_on_{idx}"
                        setattr(self, t_key, self.tier_enabled[idx])
                        ui.selectable(t_key, label=f"Tier {idx + 1} (R={r_tier:.0f} mm)", default=self.tier_enabled[idx])
                with ui.group(horizontal=True):
                    ui.button("add_tier", label="+ Add Tier", action=self._add_tier)
                    ui.button("remove_tier", label="- Remove Tier", action=self._remove_tier)
                ui.separator()
                ui.checkbox("show_bolts", label="Perimeter Bolt Bosses")
                ui.input_int("bolt_count", label="Bolt Count", min=2, max=12, step=1)
                ui.slider_float("bolt_radius", label="Boss Radius (mm)", min=1.5, max=8.0)

            with ui.tab("Material & Import"):
                ui.listbox("material", items=list(self.MATERIAL_PRESETS.keys()), label="Material", num_items=4)
                ui.separator()
                ui.file_picker(
                    "reference_mesh",
                    label="Overlay Mesh",
                    extensions=[".stl", ".obj"],
                    tooltip="Safely stage a single STL/OBJ file to place on top of the pedestal.",
                )


def create_scene() -> BaseScene:
    return UIShowcaseDemoScene()
