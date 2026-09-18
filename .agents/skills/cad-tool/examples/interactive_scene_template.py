#!/usr/bin/env python3
"""
Interactive Scene Template (`ai-toolkit`)

Boilerplate template for authoring a custom, interactive 3D CAD scene
with Dear PyGui parameter sliders for the `cad` viewer.

To run interactively in the viewer:
    cad -f interactive_scene_template.py
"""

from __future__ import annotations
from pathlib import Path
import sys
from typing import Callable, Optional

CAD_DIR = Path(__file__).resolve().parent.parent.parent.parent / "cad"
if str(CAD_DIR) not in sys.path:
    sys.path.insert(0, str(CAD_DIR))

# Defensive Dear PyGui import for headless execution
try:
    import dearpygui.dearpygui as dpg
except ImportError:
    dpg = None

try:
    from cad.scene import (
        BaseScene,
        MeshObject,
        BoxModel,
        CylinderModel,
        Sketch2D,
        ExtrusionModel,
        OriginMode,
    )
except ImportError:
    from scene import (
        BaseScene,
        MeshObject,
        BoxModel,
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
        Must remain pure modeling logic independent of any UI state.
        """
        # Outer block with rounded vertical edges
        profile = (
            Sketch2D.rounded_rectangle(
                width=self.block_length,
                height=self.block_width,
                corner_radius=4.0,
            )
        )
        base = ExtrusionModel(sketch=profile, height=self.block_height)

        # Center bore hole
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

    def setup_ui(self, parent_tag: str, on_change_callback: Callable[[], None]) -> None:
        """
        Construct Dear PyGui widgets inside the scene controls panel.
        """
        if dpg is None:
            return

        def _on_slider_changed(sender, app_data):
            # Read values from DPG widgets
            self.block_length = float(dpg.get_value("widget_len"))
            self.block_width = float(dpg.get_value("widget_width"))
            self.block_height = float(dpg.get_value("widget_height"))
            self.center_bore_dia = float(dpg.get_value("widget_bore"))

            # Re-evaluate geometry
            self.model = self.construct_model()

            # Trigger viewport redraw
            on_change_callback()

        dpg.add_text("Widget Dimensions", parent=parent_tag, color=(120, 200, 255, 255))
        dpg.add_slider_float(
            label="Length (mm)",
            tag="widget_len",
            default_value=self.block_length,
            min_value=20.0,
            max_value=120.0,
            callback=_on_slider_changed,
            parent=parent_tag,
        )
        dpg.add_slider_float(
            label="Width (mm)",
            tag="widget_width",
            default_value=self.block_width,
            min_value=20.0,
            max_value=80.0,
            callback=_on_slider_changed,
            parent=parent_tag,
        )
        dpg.add_slider_float(
            label="Height (mm)",
            tag="widget_height",
            default_value=self.block_height,
            min_value=5.0,
            max_value=60.0,
            callback=_on_slider_changed,
            parent=parent_tag,
        )
        dpg.add_slider_float(
            label="Bore Dia (mm)",
            tag="widget_bore",
            default_value=self.center_bore_dia,
            min_value=4.0,
            max_value=min(self.block_length, self.block_width) - 6.0,
            callback=_on_slider_changed,
            parent=parent_tag,
        )


if __name__ == "__main__":
    # Test constructing the scene headlessly
    scene = CustomParametricWidgetScene()
    mesh = scene.get_model()
    print(f"Scene initialized successfully: {scene.name}")
    print(f"Model: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces, watertight={mesh.is_watertight}")

