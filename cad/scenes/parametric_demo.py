"""
Parametric 3D CAD Modeling & Feature Tree Demonstration Scene.
Showcases:
1. 2D Sketching with Shapely (circles, slots, rounded rectangles, polygon booleans)
2. 3D Procedural Extrusions (ExtrusionModel)
3. 3D Rotational Solids (RevolveModel)
4. 3D Path Sweeps (SweepModel)
5. Modifiers & Arrays (Linear & Circular Patterns, Align)
6. New Standard CAD Primitives (WedgeModel, RegularPrismModel)
7. Exact Manifold3D Booleans and CADPart FeatureTree.
"""

from __future__ import annotations
import math
from typing import Callable, Optional, Tuple, Dict, Any, List
import numpy as np

try:
    import dearpygui.dearpygui as dpg
except ImportError:
    dpg = None

try:
    from scene import (
        BaseScene,
        CADPart,
        CADAssembly,
        OriginMode,
        BoxModel,
        CylinderModel,
        WedgeModel,
        RegularPrismModel,
        WorkPlane,
        Sketch2D,
        ExtrusionModel,
        RevolveModel,
        SweepModel,
        linear_pattern,
        circular_pattern,
        align_objects,
    )
    from core.modeling.features import (
        BaseBodyFeature,
        CutFeature,
        AddFeature,
        ExtrudeFeature,
        RevolveFeature,
    )
except ImportError:
    from cad.scene import (
        BaseScene,
        CADPart,
        CADAssembly,
        OriginMode,
        BoxModel,
        CylinderModel,
        WedgeModel,
        RegularPrismModel,
        WorkPlane,
        Sketch2D,
        ExtrusionModel,
        RevolveModel,
        SweepModel,
        linear_pattern,
        circular_pattern,
        align_objects,
    )
    from cad.core.modeling.features import (
        BaseBodyFeature,
        CutFeature,
        AddFeature,
        ExtrudeFeature,
        RevolveFeature,
    )


class ParametricDemoScene(BaseScene):
    """
    Interactive demonstration of parametric 3D CAD modeling operations.
    """

    __test__: bool = False
    name: str = "Parametric CAD & Features"

    DEMO_PARTS = [
        "Mounting Plate (Extrude + Pattern Cut)",
        "Turned Pulley (Revolve)",
        "Swept Pipe / Handle (Sweep)",
        "Hex Standoff Bolt Circle (Prism + Circular Pattern)",
        "Machined Wedge Stop (Wedge)",
    ]

    def __init__(self):
        super().__init__()
        self.current_part_type: str = self.DEMO_PARTS[0]

        # 1. Mounting plate params
        self.plate_length: float = 80.0
        self.plate_width: float = 60.0
        self.plate_thickness: float = 8.0
        self.plate_corner_radius: float = 8.0
        self.hole_radius: float = 4.0
        self.pattern_nx: int = 2
        self.pattern_ny: int = 2

        # 2. Turned pulley params
        self.pulley_outer_radius: float = 35.0
        self.pulley_bore_radius: float = 8.0
        self.pulley_height: float = 24.0
        self.pulley_angle: float = 360.0

        # 3. Swept pipe params
        self.pipe_radius: float = 5.0

        # 4. Hex standoff params
        self.standoff_sides: int = 6
        self.standoff_radius: float = 7.0
        self.standoff_height: float = 25.0
        self.standoff_pattern_count: int = 6
        self.standoff_circle_radius: float = 35.0

        # 5. Wedge params
        self.wedge_dx: float = 50.0
        self.wedge_dy: float = 35.0
        self.wedge_dz: float = 25.0
        self.wedge_ltx: float = 10.0

        self.model: Any = None
        self.construct_model()

    def get_model(self) -> Any:
        if self.model is None:
            self.construct_model()
        return self.model

    def construct_model(self) -> Any:
        """Evaluate the active parametric CAD model based on current parameters."""
        ptype = self.current_part_type

        if "Mounting Plate" in ptype:
            # 1. Sketch base rounded rectangle
            sketch = Sketch2D.rounded_rectangle(
                width=self.plate_length,
                height=self.plate_width,
                corner_radius=self.plate_corner_radius,
            )
            base_plate = ExtrusionModel(sketch, height=self.plate_thickness, color=(65, 130, 215, 255))

            # 2. Linear pattern of holes
            sx = max(10.0, self.plate_length - 2.0 * self.plate_corner_radius)
            sy = max(10.0, self.plate_width - 2.0 * self.plate_corner_radius)
            hole_cutter = CylinderModel(radius=self.hole_radius, height=self.plate_thickness + 6.0, origin_mode="center")
            hole_cutter.translate(0, 0, self.plate_thickness / 2.0)

            spacing_x = sx if self.pattern_nx <= 1 else sx / (self.pattern_nx - 1)
            spacing_y = sy if self.pattern_ny <= 1 else sy / (self.pattern_ny - 1)
            holes_group = linear_pattern(
                source=hole_cutter,
                count_x=self.pattern_nx,
                spacing_x=spacing_x,
                count_y=self.pattern_ny,
                spacing_y=spacing_y,
                center_pattern=True,
            )

            # 3. Exact Manifold3D Cut
            part = CADPart(name="MountingPlate", material="Aluminum 6061")
            part.add_feature(BaseBodyFeature("BasePlate", base_plate))
            part.add_feature(CutFeature("MountingHoles", tool=holes_group))
            self.model = part

        elif "Turned Pulley" in ptype:
            # Create half-profile in local R-Z coordinates
            r_in = self.pulley_bore_radius
            r_out = self.pulley_outer_radius
            r_groove = r_out - 8.0
            h = self.pulley_height
            half_h = h / 2.0

            # V-groove pulley cross-section points
            pts = [
                (r_in, -half_h),
                (r_out, -half_h),
                (r_out, -half_h + 4.0),
                (r_groove, 0.0),
                (r_out, half_h - 4.0),
                (r_out, half_h),
                (r_in, half_h),
            ]
            sketch = Sketch2D.from_points(pts)
            rev = RevolveModel(
                sketch=sketch,
                axis="Z",
                angle_deg=self.pulley_angle,
                sections=64,
                color=(210, 160, 70, 255),
                name="TurnedPulley",
            )
            self.model = rev

        elif "Swept Pipe" in ptype:
            # S-bend guide path
            path_pts = np.array([
                [0.0, 0.0, 0.0],
                [0.0, 30.0, 0.0],
                [20.0, 50.0, 15.0],
                [40.0, 50.0, 35.0],
                [60.0, 30.0, 50.0],
                [60.0, 0.0, 50.0],
            ], dtype=np.float32)

            profile = Sketch2D.circle(radius=self.pipe_radius, segments=32)
            swept = SweepModel(sketch=profile, path=path_pts, color=(60, 180, 140, 255), name="SweptHandle")
            self.model = swept

        elif "Hex Standoff" in ptype:
            standoff = RegularPrismModel(
                sides=self.standoff_sides,
                radius=self.standoff_radius,
                height=self.standoff_height,
                color=(200, 180, 90, 255),
                name="Standoff",
            )
            # Center mounting base
            base = CylinderModel(radius=self.standoff_circle_radius + 15.0, height=4.0, color=(70, 80, 95, 255))

            # Circular pattern of standoffs
            radial_standoffs = circular_pattern(
                source=standoff,
                count=self.standoff_pattern_count,
                radius=self.standoff_circle_radius,
                axis="z",
            )
            for child in radial_standoffs.children:
                child.translate(0, 0, 4.0)

            assembly = CADAssembly(name="StandoffMountAssembly", objects=[base, radial_standoffs])
            self.model = assembly

        else:  # "Machined Wedge Stop"
            wedge = WedgeModel(
                dx=self.wedge_dx,
                dy=self.wedge_dy,
                dz=self.wedge_dz,
                ltx=self.wedge_ltx,
                color=(235, 110, 75, 255),
                name="WedgeStop",
            )
            self.model = wedge

        return self.model

    # ---------------- UI Setup & Live Sliders ----------------

    def setup_ui(self, parent_tag: str, on_change_callback: Callable[[], None]) -> None:
        """Populate DearPyGui controls for the active parametric scene."""
        if dpg is None:
            return

        self._on_change = on_change_callback

        with dpg.group(parent=parent_tag):
            dpg.add_text("Parametric CAD Feature Explorer", color=(100, 200, 255, 255))
            dpg.add_separator()

            dpg.add_combo(
                items=self.DEMO_PARTS,
                default_value=self.current_part_type,
                callback=self._on_type_changed,
                label="Part Type",
            )
            dpg.add_separator()

            with dpg.group(tag="group_part_specific_controls"):
                self._build_part_controls()

    def _build_part_controls(self) -> None:
        """Construct controls specific to the currently selected demo part."""
        if dpg is None or not dpg.does_item_exist("group_part_specific_controls"):
            return

        dpg.delete_item("group_part_specific_controls", children_only=True)
        ptype = self.current_part_type

        with dpg.group(parent="group_part_specific_controls"):
            if "Mounting Plate" in ptype:
                dpg.add_slider_float(
                    label="Length (X)",
                    default_value=self.plate_length,
                    min_value=30.0,
                    max_value=150.0,
                    callback=self._make_slider_cb("plate_length"),
                )
                dpg.add_slider_float(
                    label="Width (Y)",
                    default_value=self.plate_width,
                    min_value=20.0,
                    max_value=120.0,
                    callback=self._make_slider_cb("plate_width"),
                )
                dpg.add_slider_float(
                    label="Thickness (Z)",
                    default_value=self.plate_thickness,
                    min_value=2.0,
                    max_value=30.0,
                    callback=self._make_slider_cb("plate_thickness"),
                )
                dpg.add_slider_float(
                    label="Corner Fillet",
                    default_value=self.plate_corner_radius,
                    min_value=0.0,
                    max_value=20.0,
                    callback=self._make_slider_cb("plate_corner_radius"),
                )
                dpg.add_slider_float(
                    label="Hole Radius",
                    default_value=self.hole_radius,
                    min_value=1.5,
                    max_value=12.0,
                    callback=self._make_slider_cb("hole_radius"),
                )
                dpg.add_slider_int(
                    label="Pattern Count X",
                    default_value=self.pattern_nx,
                    min_value=1,
                    max_value=6,
                    callback=self._make_slider_cb("pattern_nx", is_int=True),
                )
                dpg.add_slider_int(
                    label="Pattern Count Y",
                    default_value=self.pattern_ny,
                    min_value=1,
                    max_value=6,
                    callback=self._make_slider_cb("pattern_ny", is_int=True),
                )

            elif "Turned Pulley" in ptype:
                dpg.add_slider_float(
                    label="Outer Radius",
                    default_value=self.pulley_outer_radius,
                    min_value=15.0,
                    max_value=60.0,
                    callback=self._make_slider_cb("pulley_outer_radius"),
                )
                dpg.add_slider_float(
                    label="Bore Radius",
                    default_value=self.pulley_bore_radius,
                    min_value=3.0,
                    max_value=20.0,
                    callback=self._make_slider_cb("pulley_bore_radius"),
                )
                dpg.add_slider_float(
                    label="Height",
                    default_value=self.pulley_height,
                    min_value=10.0,
                    max_value=50.0,
                    callback=self._make_slider_cb("pulley_height"),
                )
                dpg.add_slider_float(
                    label="Revolve Angle",
                    default_value=self.pulley_angle,
                    min_value=30.0,
                    max_value=360.0,
                    callback=self._make_slider_cb("pulley_angle"),
                )

            elif "Swept Pipe" in ptype:
                dpg.add_slider_float(
                    label="Pipe Radius",
                    default_value=self.pipe_radius,
                    min_value=2.0,
                    max_value=15.0,
                    callback=self._make_slider_cb("pipe_radius"),
                )

            elif "Hex Standoff" in ptype:
                dpg.add_slider_int(
                    label="Standoff Sides (N-Gon)",
                    default_value=self.standoff_sides,
                    min_value=3,
                    max_value=12,
                    callback=self._make_slider_cb("standoff_sides", is_int=True),
                )
                dpg.add_slider_float(
                    label="Standoff Radius",
                    default_value=self.standoff_radius,
                    min_value=3.0,
                    max_value=15.0,
                    callback=self._make_slider_cb("standoff_radius"),
                )
                dpg.add_slider_float(
                    label="Standoff Height",
                    default_value=self.standoff_height,
                    min_value=10.0,
                    max_value=60.0,
                    callback=self._make_slider_cb("standoff_height"),
                )
                dpg.add_slider_int(
                    label="Radial Count",
                    default_value=self.standoff_pattern_count,
                    min_value=2,
                    max_value=12,
                    callback=self._make_slider_cb("standoff_pattern_count", is_int=True),
                )
                dpg.add_slider_float(
                    label="Bolt Circle Radius",
                    default_value=self.standoff_circle_radius,
                    min_value=15.0,
                    max_value=70.0,
                    callback=self._make_slider_cb("standoff_circle_radius"),
                )

            else:  # "Machined Wedge Stop"
                dpg.add_slider_float(
                    label="Base Length (dx)",
                    default_value=self.wedge_dx,
                    min_value=20.0,
                    max_value=100.0,
                    callback=self._make_slider_cb("wedge_dx"),
                )
                dpg.add_slider_float(
                    label="Width (dy)",
                    default_value=self.wedge_dy,
                    min_value=10.0,
                    max_value=80.0,
                    callback=self._make_slider_cb("wedge_dy"),
                )
                dpg.add_slider_float(
                    label="Height (dz)",
                    default_value=self.wedge_dz,
                    min_value=10.0,
                    max_value=60.0,
                    callback=self._make_slider_cb("wedge_dz"),
                )
                dpg.add_slider_float(
                    label="Top Plateau (ltx)",
                    default_value=self.wedge_ltx,
                    min_value=0.0,
                    max_value=40.0,
                    callback=self._make_slider_cb("wedge_ltx"),
                )

    def _make_slider_cb(self, attr_name: str, is_int: bool = False):
        def _cb(sender, app_data, user_data):
            val = int(app_data) if is_int else float(app_data)
            setattr(self, attr_name, val)
            self.construct_model()
            if hasattr(self, "_on_change") and callable(self._on_change):
                self._on_change()
        return _cb

    def _on_type_changed(self, sender, app_data, user_data):
        self.current_part_type = app_data
        self._build_part_controls()
        self.construct_model()
        if hasattr(self, "_on_change") and callable(self._on_change):
            self._on_change()


def create_scene() -> ParametricDemoScene:
    return ParametricDemoScene()


Scene = ParametricDemoScene

