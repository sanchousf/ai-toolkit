"""
Interactive Screen-Space & 3D World-Space HUD Demonstration Scene.

Showcases:
1. Interactive Screen-Space HUD Panel (ui.hud_panel) anchored to top-right corner
2. Interactive 3D World-Space HUD Cards (ui.world_hud) pinned directly to 3D features
   on the L-bracket, dynamically following the geometry via self.set_hud_position()
3. Lightweight 60 FPS 3D dimension callouts (ui.hud_line with arrowheads & midpoint labels),
   3D markers (ui.hud_marker), and screen/world badges (ui.hud_badge).
"""

from __future__ import annotations

import math
from typing import Any, List

from cad.scene import (
    BaseScene,
    BoxModel,
    CylinderModel,
    ObjectGroup,
    SceneUI,
    WedgeModel,
)


class HUDInteractiveDemoScene(BaseScene):
    """Parametric L-Bracket controlled directly through screen-space and 3D world-space HUDs."""

    __test__: bool = False
    name: str = "Interactive 3D & Screen HUD"

    def __init__(self) -> None:
        super().__init__()
        self.length: float = 76.0
        self.width: float = 44.0
        self.thickness: float = 8.0
        self.flange_height: float = 42.0
        self.boss_radius: float = 10.0
        self.boss_height: float = 12.0
        self.with_rib: bool = True
        self.rib_angle: float = 0.0
        self.show_dims: bool = True
        self.model: Any = None
        self.construct_model()

    def get_model(self) -> Any:
        if self.model is None:
            self.construct_model()
        return self.model

    def _boss_anchor(self) -> tuple[float, float, float]:
        boss_x = self.length * 0.22
        return (boss_x, 0.0, self.thickness + self.boss_height)

    def _flange_anchor(self) -> tuple[float, float, float]:
        flange_x = -self.length * 0.5 + self.thickness * 0.5
        return (flange_x, 0.0, self.flange_height)

    def _rib_pivot(self) -> tuple[float, float, float]:
        return (-self.length * 0.5 + self.thickness, 0.0, self.thickness)

    def _rib_handle_pos(self) -> tuple[float, float, float]:
        px, py, pz = self._rib_pivot()
        wall_h = max(4.0, self.flange_height - self.thickness)
        rib_len = max(8.0, min(self.length * 0.38, wall_h * 0.85))
        rad = math.radians(self.rib_angle)
        return (px + rib_len * math.cos(rad), py + rib_len * math.sin(rad), pz + 6.0)

    def _corner_handle_pos(self) -> tuple[float, float, float]:
        return (self.length * 0.5, self.width * 0.5, self.thickness)

    def _sync_hud_geometry(self) -> None:
        bx, by, bz = self._boss_anchor()
        fx, fy, fz = self._flange_anchor()
        half_l = self.length * 0.5
        half_w = self.width * 0.5

        self.set_hud_position("boss_hud", (bx, by, bz))
        self.set_hud_position("boss_marker", (bx, by, bz))
        self.set_hud_position("flange_hud", (fx, fy, fz))
        self.set_hud_position("rib_badge", self._rib_handle_pos())
        self.set_ui("drag_rib_angle", position=self._rib_handle_pos(), center=self._rib_pivot())
        self.set_hud_position("drag_corner", self._corner_handle_pos())

        self.set_ui(
            "dim_length",
            start=(-half_l, -half_w - 8.0, 0.0),
            end=(half_l, -half_w - 8.0, 0.0),
            label=f"L = {self.length:.1f} mm",
        )
        self.set_ui(
            "dim_width",
            start=(half_l + 8.0, -half_w, 0.0),
            end=(half_l + 8.0, half_w, 0.0),
            label=f"W = {self.width:.1f} mm",
        )
        self.set_ui(
            "dim_height",
            start=(-half_l - 8.0, -half_w, 0.0),
            end=(-half_l - 8.0, -half_w, self.flange_height),
            label=f"H = {self.flange_height:.1f} mm",
        )
        est_vol_cm3 = (
            self.length * self.width * self.thickness
            + self.thickness * self.width * (self.flange_height - self.thickness)
            + 3.14159 * self.boss_radius * self.boss_radius * self.boss_height
        ) / 1000.0
        self.set_ui(
            "stats_badge",
            content=f"L-Bracket • {self.length:.0f}×{self.width:.0f}×{self.flange_height:.0f} mm • ~{est_vol_cm3:.1f} cm³",
        )

    def construct_model(self) -> Any:
        parts: List[Any] = []
        half_l = self.length * 0.5

        # 1. Horizontal base plate
        base = BoxModel(
            self.length,
            self.width,
            self.thickness,
            name="Base_Plate",
        )
        base.color = (72, 132, 205)
        parts.append(base)

        # 2. Vertical flange wall
        wall_h = max(4.0, self.flange_height - self.thickness)
        flange = BoxModel(
            self.thickness,
            self.width,
            wall_h,
            name="Vertical_Flange",
        ).translate(-half_l + self.thickness * 0.5, 0.0, self.thickness)
        flange.color = (85, 152, 225)
        parts.append(flange)

        # 3. Cylindrical mounting boss on base plate
        bx = self.length * 0.22
        boss = CylinderModel(
            radius=self.boss_radius,
            height=self.boss_height,
            segments=32,
            name="Mounting_Boss",
        ).translate(bx, 0.0, self.thickness)
        boss.color = (95, 205, 165)
        parts.append(boss)

        # 4. Optional triangular stiffening rib (rotatable around its Z pivot via 3D handle or sidebar!)
        if self.with_rib:
            rib_len = max(8.0, min(self.length * 0.38, wall_h * 0.85))
            rib_h = max(8.0, wall_h * 0.72)
            rib_thick = max(3.0, min(8.0, self.thickness * 0.65))
            px, py, pz = self._rib_pivot()
            rib = WedgeModel(
                dx=rib_len,
                dy=rib_thick,
                dz=rib_h,
                ltx=1.5,
                name="Stiffening_Rib",
            ).translate(rib_len * 0.5, 0.0, 0.0)
            rib.color = (235, 175, 75)
            rib_pivot = ObjectGroup(name="Stiffening_Rib_Pivot", objects=[rib])
            if abs(self.rib_angle) > 1e-3:
                rib_pivot.rotate_z(self.rib_angle)
            rib_pivot.translate(px, py, pz)
            parts.append(rib_pivot)

        self.model = ObjectGroup(name="HUD_L_Bracket", objects=parts)
        self._sync_hud_geometry()
        return self.model

    def on_param_change(self, key: str, value: Any) -> None:
        self._sync_hud_geometry()

    def _reset_defaults(self) -> None:
        self.set_ui_value("length", 76.0)
        self.set_ui_value("width", 44.0)
        self.set_ui_value("thickness", 8.0)
        self.set_ui_value("flange_height", 42.0)
        self.set_ui_value("boss_radius", 10.0)
        self.set_ui_value("boss_height", 12.0)
        self.set_ui_value("with_rib", True)
        self.set_ui_value("rib_angle", 0.0)
        self.construct_model()

    def setup_ui(self, ui: SceneUI) -> None:
        # Controls sharing the same parameter key automatically stay two-way synchronized
        # across the sidebar and viewport HUDs — even with different widget types or labels!
        ui.callout(
            "Every parameter below shares its key with the foldable viewport HUDs. "
            "Tweak either the sidebar or the floating 3D/screen HUDs — both stay synchronized live!",
            level="info",
            title="Synchronized Sidebar & HUDs",
        )
        with ui.section("Base & Dimensions", default_open=True):
            ui.input_float("length", label="Length (mm)", min=45.0, max=130.0, step=2.0)
            ui.input_float("width", label="Width (mm)", min=26.0, max=80.0, step=2.0)
            ui.slider_float("thickness", label="Thickness (mm)", min=4.0, max=16.0)
        with ui.section("Mounting Boss", default_open=True):
            ui.slider_float("boss_radius", label="Boss Radius (mm)", min=4.0, max=18.0)
            ui.slider_float("boss_height", label="Boss Height (mm)", min=4.0, max=32.0)
        with ui.section("Vertical Flange & Display", default_open=True):
            ui.slider_float("flange_height", label="Flange Height (mm)", min=20.0, max=80.0)
            ui.checkbox("with_rib", label="Stiffening Rib")
            ui.slider_float("rib_angle", label="Rib Angle (deg)", min=-60.0, max=60.0, visible_when={"with_rib": True})
            ui.checkbox("show_dims", label="Show 3D Dimensions", rebuild=False)
            ui.button("reset_all", label="Reset Defaults", action=self._reset_defaults)

        # 1. Foldable Interactive Screen-Space HUD Panel (Top-Right)
        # Uses slider_float with compact labels while staying synced to sidebar's input_float controls!
        with ui.hud_panel("Bracket Quick Tweaks", key="quick_hud", anchor="top-right", width=230, collapsible=True):
            ui.slider_float("length", label="Length", min=45.0, max=130.0)
            ui.slider_float("width", label="Width", min=26.0, max=80.0)
            ui.slider_float("thickness", label="Thickness", min=4.0, max=16.0)
            ui.checkbox("show_dims", label="Show 3D Dimensions", rebuild=False)
            ui.button("reset_all", label="Reset Defaults", action=self._reset_defaults)

        # 2. Foldable Interactive 3D World-Space HUD pinned to the Mounting Boss
        with ui.world_hud(
            position=self._boss_anchor(),
            title="Mounting Boss",
            key="boss_hud",
            offset=(22.0, -28.0),
            width=205,
            collapsible=True,
            color=(95, 225, 175, 255),
        ):
            ui.slider_float("boss_radius", label="Radius", min=4.0, max=18.0)
            ui.slider_float("boss_height", label="Height", min=4.0, max=32.0)

        # 3. Foldable Interactive 3D World-Space HUD pinned to the Vertical Flange
        with ui.world_hud(
            position=self._flange_anchor(),
            title="Vertical Flange",
            key="flange_hud",
            offset=(-225.0, -24.0),
            width=205,
            collapsible=True,
            color=(105, 185, 255, 255),
        ):
            ui.slider_float("flange_height", label="Height", min=20.0, max=80.0)
            ui.checkbox("with_rib", label="Stiffening Rib")
            ui.slider_float("rib_angle", label="Rib Angle", min=-60.0, max=60.0, visible_when={"with_rib": True})

        # 3b. Directly Draggable 3D Scene Handles!
        # - Golden ring on the stiffening rib: drag around Z to rotate rib_angle live
        ui.hud_handle(
            "drag_rib_angle",
            position=self._rib_handle_pos(),
            mode="rotate",
            axis=(0.0, 0.0, 1.0),
            center=self._rib_pivot(),
            params={"rib_angle": {"axis": "angle", "scale": 1.0, "min": -60.0, "max": 60.0}},
            label="Rotate Rib",
            color=(255, 195, 65, 255),
            radius=10.0,
            shape="ring",
            visible_when={"with_rib": True},
        )
        # - Cyan diamond on the front-right base corner: drag in XY to resize BOTH length & width simultaneously!
        ui.hud_handle(
            "drag_corner",
            position=self._corner_handle_pos(),
            mode="plane",
            axis=(0.0, 0.0, 1.0),
            u_axis=(1.0, 0.0, 0.0),
            v_axis=(0.0, 1.0, 0.0),
            params={
                "length": {"axis": "u", "scale": 2.0, "min": 45.0, "max": 130.0},
                "width": {"axis": "v", "scale": 2.0, "min": 26.0, "max": 80.0},
            },
            label="Resize Corner (L x W)",
            color=(0, 225, 255, 255),
            radius=9.5,
            shape="diamond",
        )

        # 4. Lightweight 60 FPS 3D Dimension Lines, Marker & Badges
        half_l = self.length * 0.5
        half_w = self.width * 0.5
        ui.hud_line(
            (-half_l, -half_w - 8.0, 0.0),
            (half_l, -half_w - 8.0, 0.0),
            key="dim_length",
            label=f"L = {self.length:.1f} mm",
            color=(255, 210, 80, 255),
            arrow_start=True,
            arrow_end=True,
            visible_when={"show_dims": True},
        )
        ui.hud_line(
            (half_l + 8.0, -half_w, 0.0),
            (half_l + 8.0, half_w, 0.0),
            key="dim_width",
            label=f"W = {self.width:.1f} mm",
            color=(120, 235, 165, 255),
            arrow_start=True,
            arrow_end=True,
            visible_when={"show_dims": True},
        )
        ui.hud_line(
            (-half_l - 8.0, -half_w, 0.0),
            (-half_l - 8.0, -half_w, self.flange_height),
            key="dim_height",
            label=f"H = {self.flange_height:.1f} mm",
            color=(120, 195, 255, 255),
            arrow_start=True,
            arrow_end=True,
            visible_when={"show_dims": True},
        )
        ui.hud_marker(
            self._boss_anchor(),
            key="boss_marker",
            label="Boss Center",
            radius=5.0,
            color=(95, 240, 180, 255),
        )
        ui.hud_badge(
            "Rib Gusset",
            key="rib_badge",
            position=(-half_l + self.thickness + 12.0, 0.0, self.thickness + 10.0),
            color=(255, 200, 95, 255),
            visible_when={"with_rib": True},
        )
        ui.hud_badge(
            f"L-Bracket • {self.length:.0f}×{self.width:.0f}×{self.flange_height:.0f} mm",
            key="stats_badge",
            anchor="bottom-left",
            color=(190, 225, 255, 255),
        )


def create_scene() -> BaseScene:
    return HUDInteractiveDemoScene()
