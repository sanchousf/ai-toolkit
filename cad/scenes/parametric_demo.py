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

from cad.scene import (
    BaseScene,
    SceneUI,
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

    def setup_ui(self, ui: SceneUI) -> None:
        """Declare SceneUI controls for the parametric feature explorer."""
        ui.text("Parametric CAD Feature Explorer", color=(100, 200, 255, 255))
        ui.separator()
        ui.combo("current_part_type", items=self.DEMO_PARTS, label="Part Type")

        with ui.section("Mounting Plate", default_open=True):
            ui.slider_float("plate_length", label="Length (X)", min=30.0, max=150.0)
            ui.slider_float("plate_width", label="Width (Y)", min=20.0, max=120.0)
            ui.slider_float("plate_thickness", label="Thickness (Z)", min=2.0, max=30.0)
            ui.slider_float("plate_corner_radius", label="Corner Fillet", min=0.0, max=20.0)
            ui.slider_float("hole_radius", label="Hole Radius", min=1.5, max=12.0)
            ui.slider_int("pattern_nx", label="Pattern Count X", min=1, max=6)
            ui.slider_int("pattern_ny", label="Pattern Count Y", min=1, max=6)

        with ui.section("Turned Pulley", default_open=False):
            ui.slider_float("pulley_outer_radius", label="Outer Radius", min=15.0, max=60.0)
            ui.slider_float("pulley_bore_radius", label="Bore Radius", min=3.0, max=20.0)
            ui.slider_float("pulley_height", label="Height", min=10.0, max=50.0)
            ui.slider_float("pulley_angle", label="Revolve Angle", min=30.0, max=360.0)

        with ui.section("Swept Pipe", default_open=False):
            ui.slider_float("pipe_radius", label="Pipe Radius", min=2.0, max=15.0)

        with ui.section("Hex Standoff", default_open=False):
            ui.slider_int("standoff_sides", label="Standoff Sides (N-Gon)", min=3, max=12)
            ui.slider_float("standoff_radius", label="Standoff Radius", min=3.0, max=15.0)
            ui.slider_float("standoff_height", label="Standoff Height", min=10.0, max=60.0)
            ui.slider_int("standoff_pattern_count", label="Radial Count", min=2, max=12)
            ui.slider_float("standoff_circle_radius", label="Bolt Circle Radius", min=15.0, max=70.0)

        with ui.section("Machined Wedge Stop", default_open=False):
            ui.slider_float("wedge_dx", label="Base Length (dx)", min=20.0, max=100.0)
            ui.slider_float("wedge_dy", label="Width (dy)", min=10.0, max=80.0)
            ui.slider_float("wedge_dz", label="Height (dz)", min=10.0, max=60.0)
            ui.slider_float("wedge_ltx", label="Top Plateau (ltx)", min=0.0, max=40.0)


def create_scene() -> ParametricDemoScene:
    return ParametricDemoScene()


Scene = ParametricDemoScene

