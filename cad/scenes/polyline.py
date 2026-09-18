"""
Parametric 3D Polyline & Core Line Signed Distance Field Scene Module.
Provides interactive preset curves (Helix, Pipe U-Turn, Trefoil Knot, Wave, Spiral),
real-time radius/thickness controls, closed loop toggle, dual meshing modes
(SDF signed distance to core line vs Analytical Sweep), and full 3D transformations.
"""

from __future__ import annotations
import math
from typing import Optional, Dict, Any, Callable, List, Tuple
import numpy as np
import dearpygui.dearpygui as dpg

try:
    from cad.scene import BaseScene
    from cad.core.geometry import MeshObject, OriginMode
    from cad.core.primitives import PolylineModel
except ImportError:
    from scene import BaseScene
    from core.geometry import MeshObject, OriginMode
    from core.primitives import PolylineModel


def generate_helix_points(turns: float = 2.5, radius: float = 18.0, height: float = 45.0, steps: int = 40) -> np.ndarray:
    """Generate 3D cylindrical helix / spring control points."""
    t = np.linspace(0.0, turns * 2.0 * math.pi, steps, dtype=np.float32)
    x = radius * np.cos(t)
    y = radius * np.sin(t)
    z = (t / (turns * 2.0 * math.pi)) * height
    return np.column_stack([x, y, z])


def generate_pipe_route_points() -> np.ndarray:
    """Generate industrial 90-degree pipe elbow manifold control points."""
    return np.array([
        [-30.0, -20.0, 0.0],
        [-10.0, -20.0, 0.0],
        [-10.0,  15.0, 0.0],
        [ 15.0,  15.0, 0.0],
        [ 15.0,  15.0, 25.0],
        [ 35.0,  15.0, 25.0],
        [ 35.0, -15.0, 25.0],
    ], dtype=np.float32)


def generate_trefoil_knot_points(scale: float = 12.0, z_scale: float = 8.0, steps: int = 60) -> np.ndarray:
    """Generate 3D closed Trefoil knot control points."""
    t = np.linspace(0.0, 2.0 * math.pi, steps, endpoint=False, dtype=np.float32)
    x = scale * (np.sin(t) + 2.0 * np.sin(2.0 * t))
    y = scale * (np.cos(t) - 2.0 * np.cos(2.0 * t))
    z = -z_scale * np.sin(3.0 * t)
    return np.column_stack([x, y, z])


def generate_wave_points(periods: float = 2.0, length: float = 55.0, amp: float = 12.0, steps: int = 36) -> np.ndarray:
    """Generate 3D sine wave control points."""
    x = np.linspace(-length / 2.0, length / 2.0, steps, dtype=np.float32)
    t = np.linspace(0.0, periods * 2.0 * math.pi, steps, dtype=np.float32)
    y = amp * np.sin(t)
    z = (amp * 0.7) * np.cos(t * 0.5)
    return np.column_stack([x, y, z])


def generate_square_spiral_points() -> np.ndarray:
    """Generate architectural 3D square spiral control points."""
    return np.array([
        [  0.0,   0.0,  0.0],
        [ 15.0,   0.0,  4.0],
        [ 15.0,  20.0,  8.0],
        [-15.0,  20.0, 12.0],
        [-15.0, -15.0, 16.0],
        [ 25.0, -15.0, 20.0],
        [ 25.0,  28.0, 24.0],
        [-25.0,  28.0, 28.0],
    ], dtype=np.float32)


class PolylineScene(BaseScene):
    """
    Parametric 3D Polyline & Core Line Signed Distance Field Scene.
    Demonstrates exact Euclidean signed distance to piecewise-linear core lines
    with procedural marching cubes meshing (SDF) and analytical swept meshing (Sweep).
    """

    name: str = "3D Polyline & Core Line SDF"

    PRESETS: Dict[str, Tuple[Callable[[], np.ndarray], bool]] = {
        "3D Helix / Spring": (lambda: generate_helix_points(turns=2.5, radius=18.0, height=45.0, steps=40), False),
        "Pipe Elbow Route": (generate_pipe_route_points, False),
        "Trefoil Knot (Closed)": (lambda: generate_trefoil_knot_points(scale=12.0, z_scale=8.0, steps=60), True),
        "3D Sine Wave": (lambda: generate_wave_points(periods=2.0, length=55.0, amp=12.0, steps=36), False),
        "Square Spiral": (generate_square_spiral_points, False),
    }

    MESH_MODES = [
        "SDF Mesher (Signed Distance to Core)",
        "Analytical Sweep (RMF Tubular)",
    ]

    CAP_OPTIONS = [
        "Round (Spherical Cap)",
        "Flat (Capped Disk)",
        "Open (Hollow Tube)",
    ]

    def __init__(self):
        super().__init__()
        try:
            dpg.create_context()
        except Exception:
            pass

        self.current_preset: str = "3D Helix / Spring"
        pts_gen, def_closed = self.PRESETS[self.current_preset]
        init_pts = pts_gen()

        self.radius: float = 3.5
        self.closed: bool = def_closed
        self.cap_style: str = "round"
        self.mesh_mode: str = "sdf"
        self.resolution: int = 32
        self.radial_segments: int = 20
        self.simplify: bool = True
        self.origin_mode: OriginMode = OriginMode.GROUND

        self.model: PolylineModel = PolylineModel(
            points=init_pts,
            radius=self.radius,
            closed=self.closed,
            capped=self.cap_style,
            mesh_mode=self.mesh_mode,
            resolution=self.resolution,
            radial_segments=self.radial_segments,
            simplify=self.simplify,
            origin_mode=self.origin_mode,
            color=(52, 168, 235, 255),
        )

        self._on_change: Optional[Callable[[], None]] = None

    def get_model(self) -> MeshObject:
        return self.model

    def on_preset_changed(self, sender: Optional[str] = None, app_data: Optional[str] = None, user_data: Optional[Any] = None) -> None:
        """Switch preset curve and update polyline points."""
        if app_data and app_data in self.PRESETS:
            self.current_preset = app_data
            pts_fn, is_closed = self.PRESETS[self.current_preset]
            new_pts = pts_fn()
            self.closed = is_closed

            if dpg.does_item_exist("chk_poly_scene_closed"):
                dpg.set_value("chk_poly_scene_closed", self.closed)

            self.rebuild_model(points=new_pts)

    def on_param_changed(self, sender: Optional[str] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        """Callback for real-time widget updates."""
        self.rebuild_model()

    def rebuild_model(self, points: Optional[np.ndarray] = None) -> None:
        """Read UI values and rebuild polyline geometry."""
        if dpg.does_item_exist("sld_poly_radius"):
            self.radius = float(dpg.get_value("sld_poly_radius") or 3.5)

        if dpg.does_item_exist("chk_poly_scene_closed"):
            self.closed = bool(dpg.get_value("chk_poly_scene_closed"))

        if dpg.does_item_exist("combo_poly_mesh_mode"):
            mode_sel = dpg.get_value("combo_poly_mesh_mode") or ""
            self.mesh_mode = "sdf" if "sdf" in mode_sel.lower() else "sweep"

        if dpg.does_item_exist("combo_poly_caps"):
            cap_sel = dpg.get_value("combo_poly_caps") or ""
            if "flat" in cap_sel.lower():
                self.cap_style = "flat"
            elif "open" in cap_sel.lower():
                self.cap_style = False
            else:
                self.cap_style = "round"

        if dpg.does_item_exist("sld_poly_res"):
            self.resolution = int(dpg.get_value("sld_poly_res") or 32)

        if dpg.does_item_exist("sld_poly_rad_segs"):
            self.radial_segments = int(dpg.get_value("sld_poly_rad_segs") or 20)

        if dpg.does_item_exist("chk_poly_simplify"):
            self.simplify = bool(dpg.get_value("chk_poly_simplify"))

        if dpg.does_item_exist("combo_poly_origin"):
            self.origin_mode = OriginMode.from_value(dpg.get_value("combo_poly_origin"))

        if points is None:
            pts_fn, _ = self.PRESETS[self.current_preset]
            points = pts_fn()

        # Update visibility of resolution vs radial segments
        is_sdf = (self.mesh_mode == "sdf")
        if dpg.does_item_exist("group_sdf_res"):
            dpg.configure_item("group_sdf_res", show=is_sdf)
        if dpg.does_item_exist("group_sweep_segs"):
            dpg.configure_item("group_sweep_segs", show=not is_sdf)

        self.model.update_parameters(
            points=points,
            radius=self.radius,
            closed=self.closed,
            capped=self.cap_style,
            mesh_mode=self.mesh_mode,
            resolution=self.resolution,
            radial_segments=self.radial_segments,
            simplify=self.simplify,
            origin_mode=self.origin_mode,
        )

        self.apply_transforms()

        if self._on_change is not None:
            self._on_change()

    def apply_transforms(self) -> None:
        """Apply transformation sliders to model."""
        if dpg.does_item_exist("trans_pos_x"):
            px = float(dpg.get_value("trans_pos_x") or 0.0)
            py = float(dpg.get_value("trans_pos_y") or 0.0)
            pz = float(dpg.get_value("trans_pos_z") or 0.0)
            self.model.position = np.array([px, py, pz], dtype=np.float32)

        if dpg.does_item_exist("trans_rot_x"):
            rx = float(dpg.get_value("trans_rot_x") or 0.0)
            ry = float(dpg.get_value("trans_rot_y") or 0.0)
            rz = float(dpg.get_value("trans_rot_z") or 0.0)
            self.model.set_euler(rx, ry, rz, degrees=True)

        if dpg.does_item_exist("trans_scale_x"):
            sx = float(dpg.get_value("trans_scale_x") or 1.0)
            sy = float(dpg.get_value("trans_scale_y") or 1.0)
            sz = float(dpg.get_value("trans_scale_z") or 1.0)
            self.model.scale = np.array([sx, sy, sz], dtype=np.float32)

    def on_transform_changed(self, sender: Optional[str] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        self.apply_transforms()
        if self._on_change is not None:
            self._on_change()

    def reset_transforms(self, sender: Optional[str] = None, app_data: Optional[Any] = None, user_data: Optional[Any] = None) -> None:
        for tag in ["trans_pos_x", "trans_pos_y", "trans_pos_z", "trans_rot_x", "trans_rot_y", "trans_rot_z"]:
            if dpg.does_item_exist(tag):
                dpg.set_value(tag, 0.0)
        for tag in ["trans_scale_x", "trans_scale_y", "trans_scale_z"]:
            if dpg.does_item_exist(tag):
                dpg.set_value(tag, 1.0)
        self.model.reset_transform()
        if self._on_change is not None:
            self._on_change()

    def setup_ui(self, parent_tag: str, on_change_callback: Callable[[], None]) -> None:
        """Create DearPyGui controls for the Polyline scene."""
        self._on_change = on_change_callback

        with dpg.group(parent=parent_tag):
            dpg.add_text("3D Polyline & Signed Distance Field", color=(52, 168, 235))
            dpg.add_separator()

            # Preset selector
            dpg.add_text("Preset Geometry:")
            dpg.add_combo(
                items=list(self.PRESETS.keys()),
                default_value=self.current_preset,
                tag="combo_poly_preset",
                callback=self.on_preset_changed,
            )

            dpg.add_spacer(height=4)

            # Core Line Parameters
            with dpg.collapsing_header(label="Polyline & Core Line Parameters", default_open=True):
                dpg.add_slider_float(
                    label="Tube Radius (r)",
                    tag="sld_poly_radius",
                    default_value=self.radius,
                    min_value=0.5,
                    max_value=20.0,
                    format="%.1f mm",
                    callback=self.on_param_changed,
                )

                dpg.add_checkbox(
                    label="Closed Loop",
                    tag="chk_poly_scene_closed",
                    default_value=self.closed,
                    callback=self.on_param_changed,
                )

                dpg.add_combo(
                    label="End Caps",
                    items=self.CAP_OPTIONS,
                    default_value="Round (Spherical Cap)",
                    tag="combo_poly_caps",
                    callback=self.on_param_changed,
                )

                dpg.add_combo(
                    label="Origin Alignment",
                    items=["Ground (Z=0 Base)", "Center", "Raw (Original Path)"],
                    default_value="Ground (Z=0 Base)",
                    tag="combo_poly_origin",
                    callback=self.on_param_changed,
                )

            # Meshing Engine & Resolution
            with dpg.collapsing_header(label="Meshing & Signed Distance Engine", default_open=True):
                dpg.add_combo(
                    label="Meshing Mode",
                    items=self.MESH_MODES,
                    default_value="SDF Mesher (Signed Distance to Core)",
                    tag="combo_poly_mesh_mode",
                    callback=self.on_param_changed,
                )

                with dpg.group(tag="group_sdf_res", show=(self.mesh_mode == "sdf")):
                    dpg.add_slider_int(
                        label="SDF Grid Res",
                        tag="sld_poly_res",
                        default_value=self.resolution,
                        min_value=16,
                        max_value=64,
                        callback=self.on_param_changed,
                    )
                    dpg.add_checkbox(
                        label="Mesh Simplification",
                        tag="chk_poly_simplify",
                        default_value=self.simplify,
                        callback=self.on_param_changed,
                    )
                    dpg.add_text("SDF evaluates exact Euclidean distance to line segments.", color=(160, 160, 160))

                with dpg.group(tag="group_sweep_segs", show=(self.mesh_mode == "sweep")):
                    dpg.add_slider_int(
                        label="Radial Segments",
                        tag="sld_poly_rad_segs",
                        default_value=self.radial_segments,
                        min_value=6,
                        max_value=48,
                        callback=self.on_param_changed,
                    )
                    dpg.add_text("Analytical tubular sweep with Rotation-Minimizing Frames.", color=(160, 160, 160))

            # Spatial Transformations
            with dpg.collapsing_header(label="Spatial Transformations (TRS)", default_open=False):
                dpg.add_text("Position (X, Y, Z) mm:")
                dpg.add_slider_float(label="Pos X", tag="trans_pos_x", default_value=0.0, min_value=-100.0, max_value=100.0, format="%.1f", callback=self.on_transform_changed)
                dpg.add_slider_float(label="Pos Y", tag="trans_pos_y", default_value=0.0, min_value=-100.0, max_value=100.0, format="%.1f", callback=self.on_transform_changed)
                dpg.add_slider_float(label="Pos Z", tag="trans_pos_z", default_value=0.0, min_value=-100.0, max_value=100.0, format="%.1f", callback=self.on_transform_changed)

                dpg.add_text("Rotation (X, Y, Z) deg:")
                dpg.add_slider_float(label="Rot X", tag="trans_rot_x", default_value=0.0, min_value=-180.0, max_value=180.0, format="%.1f deg", callback=self.on_transform_changed)
                dpg.add_slider_float(label="Rot Y", tag="trans_rot_y", default_value=0.0, min_value=-180.0, max_value=180.0, format="%.1f deg", callback=self.on_transform_changed)
                dpg.add_slider_float(label="Rot Z", tag="trans_rot_z", default_value=0.0, min_value=-180.0, max_value=180.0, format="%.1f deg", callback=self.on_transform_changed)

                dpg.add_text("Scale:")
                dpg.add_slider_float(label="Scale", tag="trans_scale_x", default_value=1.0, min_value=0.1, max_value=4.0, format="%.2f", callback=self.on_transform_changed)

                dpg.add_button(label="Reset Transform", width=-1, callback=self.reset_transforms)

            dpg.add_spacer(height=8)
            dpg.add_button(label="Reconstruct Polyline", width=-1, height=28, callback=self.on_param_changed)


Scene = PolylineScene

def create_scene() -> BaseScene:
    return PolylineScene()

__all__ = ["PolylineScene", "Scene", "create_scene"]
