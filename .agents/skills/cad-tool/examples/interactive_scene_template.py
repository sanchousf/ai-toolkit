#!/usr/bin/env python3
"""
Interactive Scene Template (`ai-toolkit`)

Boilerplate template for authoring a custom, sandbox-safe interactive 3D CAD scene
with declarative `SceneUI` parameter controls for the `cad` viewer.

To run interactively in the viewer:
    cad -f interactive_scene_template.py
"""

from __future__ import annotations
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
for p in (REPO_ROOT, REPO_ROOT / "cad"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from cad.scene import (
    BaseScene,
    SceneUI,
    MeshObject,
    CylinderModel,
    Sketch2D,
    ExtrusionModel,
    OriginMode,
)


class CustomParametricWidgetScene(BaseScene):
    """
    Template scene: Parametric structural mounting block with dynamic bore hole.
    """

    name: str = "Parametric Widget Template"

    def __init__(self):
        super().__init__()
        # 1. State parameters
        self.block_length: float = 60.0
        self.block_width: float = 40.0
        self.block_height: float = 25.0
        self.center_bore_dia: float = 14.0

        # 2. Build initial model
        self.model: MeshObject = self.construct_model()

    def construct_model(self) -> MeshObject:
        """
        Construct 3D geometry from current parameter values.
        Pure modeling logic independent of any GUI state.
        """
        profile = Sketch2D.rounded_rectangle(
            width=self.block_length,
            height=self.block_width,
            corner_radius=4.0,
        )
        base = ExtrusionModel(sketch=profile, height=self.block_height)

        bore = CylinderModel(
            radius=self.center_bore_dia / 2.0,
            height=self.block_height + 4.0,
            origin_mode=OriginMode.CENTER,
        )
        bore.translate([0.0, 0.0, self.block_height / 2.0])

        return base.difference(bore)

    def get_model(self) -> MeshObject:
        """Return the active 3D model for viewport rendering."""
        return self.model

    def setup_ui(self, ui: SceneUI) -> None:
        """
        Declare sandbox-safe interactive controls using `SceneUI`.
        Never import `dearpygui` inside a scene.
        """
        with ui.section("Widget Dimensions", default_open=True):
            ui.slider_float("block_length", label="Length (mm)", min=20.0, max=120.0)
            ui.slider_float("block_width", label="Width (mm)", min=20.0, max=80.0)
            ui.slider_float("block_height", label="Height (mm)", min=5.0, max=60.0)
            ui.slider_float("center_bore_dia", label="Bore Dia (mm)", min=4.0, max=30.0)


if __name__ == "__main__":
    scene = CustomParametricWidgetScene()
    mesh = scene.get_model()
    print(f"Scene initialized successfully: {scene.name}")
    print(f"Model: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces, watertight={mesh.is_watertight}")
