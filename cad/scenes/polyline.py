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

from cad.scene import BaseScene, SceneUI
from cad.core.geometry import MeshObject, OriginMode
from cad.core.primitives import PolylineModel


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
        self.current_preset: str = "3D Helix / Spring"
        pts_gen, def_closed = self.PRESETS[self.current_preset]
        init_pts = pts_gen()

        self.radius: float = 3.5
        self.closed: bool = def_closed
        self.cap_style: Any = "round"
        self.cap_label: str = "Round (Spherical Cap)"
        self.mesh_mode: str = "sdf"
        self.mesh_mode_label: str = "SDF Mesher (Signed Distance to Core)"
        self.resolution: int = 32
        self.radial_segments: int = 20
        self.simplify: bool = True
        self.origin_mode: OriginMode = OriginMode.GROUND
        self.origin_label: str = "Ground (Z=0 Base)"

        self.pos_x: float = 0.0
        self.pos_y: float = 0.0
        self.pos_z: float = 0.0
        self.rot_x: float = 0.0
        self.rot_y: float = 0.0
        self.rot_z: float = 0.0
        self.scale_val: float = 1.0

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

    def get_model(self) -> MeshObject:
        return self.model

    def construct_model(self) -> MeshObject:
        self.rebuild_model()
        return self.model

    def _on_preset_selected(self, preset_name: str) -> None:
        if preset_name in self.PRESETS:
            self.current_preset = preset_name
            _, is_closed = self.PRESETS[preset_name]
            self.closed = is_closed

    def rebuild_model(self, points: Optional[np.ndarray] = None) -> None:
        """Rebuild polyline geometry from current scene attributes."""
        self.mesh_mode = "sdf" if "sdf" in str(self.mesh_mode_label).lower() else "sweep"
        cap_l = str(self.cap_label).lower()
        if "flat" in cap_l:
            self.cap_style = "flat"
        elif "open" in cap_l:
            self.cap_style = False
        else:
            self.cap_style = "round"
        self.origin_mode = OriginMode.from_value(self.origin_label)

        if points is None:
            pts_fn, _ = self.PRESETS[self.current_preset]
            points = pts_fn()

        self.model.update_parameters(
            points=points,
            radius=float(self.radius),
            closed=bool(self.closed),
            capped=self.cap_style,
            mesh_mode=self.mesh_mode,
            resolution=int(self.resolution),
            radial_segments=int(self.radial_segments),
            simplify=bool(self.simplify),
            origin_mode=self.origin_mode,
        )
        self.apply_transforms()

    def apply_transforms(self) -> None:
        """Apply current transformation attributes to the model."""
        self.model.position = np.array([self.pos_x, self.pos_y, self.pos_z], dtype=np.float32)
        self.model.set_euler(self.rot_x, self.rot_y, self.rot_z, degrees=True)
        s = float(self.scale_val)
        self.model.scale = np.array([s, s, s], dtype=np.float32)

    def reset_transforms(self) -> MeshObject:
        self.pos_x = self.pos_y = self.pos_z = 0.0
        self.rot_x = self.rot_y = self.rot_z = 0.0
        self.scale_val = 1.0
        self.model.reset_transform()
        return self.model

    def setup_ui(self, ui: SceneUI) -> None:
        """Declare SceneUI controls for the Polyline scene."""
        ui.text("3D Polyline & Signed Distance Field", color=(52, 168, 235, 255))
        ui.separator()
        ui.combo(
            "current_preset",
            items=list(self.PRESETS.keys()),
            label="Preset Geometry",
            on_change=lambda v: self._on_preset_selected(str(v)),
        )
        ui.spacer(height=4)

        with ui.section("Polyline & Core Line Parameters", default_open=True):
            ui.slider_float("radius", label="Tube Radius (r)", min=0.5, max=20.0, format="%.1f mm")
            ui.checkbox("closed", label="Closed Loop")
            ui.combo("cap_label", items=self.CAP_OPTIONS, label="End Caps")
            ui.combo(
                "origin_label",
                items=["Ground (Z=0 Base)", "Center", "Raw (Original Path)"],
                label="Origin Alignment",
            )

        with ui.section("Meshing & Signed Distance Engine", default_open=True):
            ui.combo("mesh_mode_label", items=self.MESH_MODES, label="Meshing Mode")
            ui.slider_int("resolution", label="SDF Grid Res", min=16, max=64)
            ui.checkbox("simplify", label="Mesh Simplification")
            ui.slider_int("radial_segments", label="Radial Segments (Sweep)", min=6, max=48)

        with ui.section("Spatial Transformations (TRS)", default_open=False):
            ui.text("Position (X, Y, Z) mm:")
            ui.slider_float("pos_x", label="Pos X", min=-100.0, max=100.0, format="%.1f")
            ui.slider_float("pos_y", label="Pos Y", min=-100.0, max=100.0, format="%.1f")
            ui.slider_float("pos_z", label="Pos Z", min=-100.0, max=100.0, format="%.1f")
            ui.text("Rotation (X, Y, Z) deg:")
            ui.slider_float("rot_x", label="Rot X", min=-180.0, max=180.0, format="%.1f deg")
            ui.slider_float("rot_y", label="Rot Y", min=-180.0, max=180.0, format="%.1f deg")
            ui.slider_float("rot_z", label="Rot Z", min=-180.0, max=180.0, format="%.1f deg")
            ui.slider_float("scale_val", label="Scale", min=0.1, max=4.0, format="%.2f")
            ui.button("reset_transform", label="Reset Transform", action=self.reset_transforms)

        ui.spacer(height=6)
        ui.button("reconstruct", label="Reconstruct Polyline", action=self.construct_model)


Scene = PolylineScene

def create_scene() -> BaseScene:
    return PolylineScene()

__all__ = ["PolylineScene", "Scene", "create_scene"]
