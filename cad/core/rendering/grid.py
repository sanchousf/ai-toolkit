"""
Multi-Plane Cartesian Viewport Grid & Precision Snapping Subsystem.
Provides configurable XY (Ground/Bed), XZ (Front), and YZ (Side) grids
with primary and sub-grid lines, elevation offsets, and point snapping.
"""

from __future__ import annotations
import math
from enum import Enum
from typing import Optional, Tuple, List, Union
import numpy as np
import dearpygui.dearpygui as dpg

from .camera import FlyingCamera
try:
    from ..common.constants import GEOMETRIC_TOLERANCE
except ImportError:
    from core.common.constants import GEOMETRIC_TOLERANCE


class GridPlane(str, Enum):
    """Cartesian grid orientation plane."""
    XY = "XY"   # Ground / 3D Printer Bed (Z = elevation)
    XZ = "XZ"   # Front Elevation (Y = elevation)
    YZ = "YZ"   # Side Elevation (X = elevation)

    @classmethod
    def from_str(cls, val: str) -> GridPlane:
        v = str(val).upper().strip()
        if "Z" in v and "X" in v:
            return cls.XZ
        elif "Z" in v and "Y" in v:
            return cls.YZ
        return cls.XY


class ViewportGrid:
    """
    Multi-plane Cartesian Grid for 3D CAD viewports.
    """

    def __init__(
        self,
        plane: Union[GridPlane, str] = GridPlane.XY,
        grid_size: float = 300.0,
        grid_step: float = 20.0,
        subdivisions: int = 4,
        elevation: float = 0.0,
        visible: bool = True,
        show_subdivisions: bool = True,
    ):
        self.plane: GridPlane = GridPlane.from_str(str(plane)) if not isinstance(plane, GridPlane) else plane
        self.grid_size: float = float(grid_size)
        self.grid_step: float = float(grid_step)
        self.subdivisions: int = int(max(1, subdivisions))
        self.elevation: float = float(elevation)
        self.visible: bool = visible
        self.show_subdivisions: bool = show_subdivisions

        # Colors (RGBA)
        self.color_primary = (55, 65, 80, 150)
        self.color_sub = (38, 46, 58, 80)
        self.color_axis_x = (220, 70, 70, 220)   # Red
        self.color_axis_y = (70, 200, 90, 220)   # Green
        self.color_axis_z = (60, 140, 240, 220)  # Blue

    def set_plane(self, plane: Union[GridPlane, str]) -> None:
        """Switch active grid plane."""
        self.plane = GridPlane.from_str(str(plane))

    def snap_point(self, point: np.ndarray, step: Optional[float] = None) -> np.ndarray:
        """
        Snap a 3D point to the nearest grid step.
        If step is None, uses self.grid_step / self.subdivisions.
        """
        s = float(step if step is not None else (self.grid_step / self.subdivisions))
        if s <= 1e-4:
            return np.asarray(point, dtype=np.float32).copy()

        p = np.asarray(point, dtype=np.float32).copy()
        snapped = np.round(p / s) * s

        # Lock the out-of-plane coordinate to elevation if snapping onto active grid
        if self.plane == GridPlane.XY:
            snapped[2] = self.elevation
        elif self.plane == GridPlane.XZ:
            snapped[1] = self.elevation
        elif self.plane == GridPlane.YZ:
            snapped[0] = self.elevation

        return snapped

    def snap_scalar(self, val: float, step: Optional[float] = None) -> float:
        """Snap a scalar value to the nearest step."""
        s = float(step if step is not None else (self.grid_step / self.subdivisions))
        if s <= 1e-4:
            return float(val)
        return float(round(val / s) * s)

    def render(
        self,
        camera: FlyingCamera,
        view_width: float,
        view_height: float,
        drawlist_tag: str,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
    ) -> None:
        """
        Render multi-plane grid lines directly to DearPyGui drawlist with perspective projection.
        """
        if not self.visible or self.grid_size <= 0:
            return

        half = self.grid_size / 2.0
        sub_step = self.grid_step / self.subdivisions if self.show_subdivisions else self.grid_step
        elev = self.elevation

        lines: List[Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int], float]] = []

        # Generate grid lines based on active orientation
        if self.plane == GridPlane.XY:
            # Lines parallel to Y (varying X) and lines parallel to X (varying Y)
            curr = -half
            while curr <= half + GEOMETRIC_TOLERANCE:
                is_major = (abs(curr % self.grid_step) < 1e-3) or (abs((curr % self.grid_step) - self.grid_step) < 1e-3)
                is_center = abs(curr) < GEOMETRIC_TOLERANCE

                if is_center:
                    col_x = self.color_axis_y  # X=0 line runs along Y (Green)
                    col_y = self.color_axis_x  # Y=0 line runs along X (Red)
                    thick = 1.6
                elif is_major:
                    col_x = col_y = self.color_primary
                    thick = 1.0
                else:
                    col_x = col_y = self.color_sub
                    thick = 0.8

                # Line parallel to Y at X=curr
                lines.append((
                    np.array([curr, -half, elev], dtype=np.float32),
                    np.array([curr, half, elev], dtype=np.float32),
                    col_x,
                    thick
                ))
                # Line parallel to X at Y=curr
                lines.append((
                    np.array([-half, curr, elev], dtype=np.float32),
                    np.array([half, curr, elev], dtype=np.float32),
                    col_y,
                    thick
                ))
                curr += sub_step

        elif self.plane == GridPlane.XZ:
            # Front plane: X varies horizontally, Z varies vertically at Y=elev
            curr = -half
            while curr <= half + GEOMETRIC_TOLERANCE:
                is_major = (abs(curr % self.grid_step) < 1e-3) or (abs((curr % self.grid_step) - self.grid_step) < 1e-3)
                is_center = abs(curr) < GEOMETRIC_TOLERANCE

                if is_center:
                    col_x = self.color_axis_z  # X=0 line runs along Z (Blue)
                    col_z = self.color_axis_x  # Z=0 line runs along X (Red)
                    thick = 1.6
                elif is_major:
                    col_x = col_z = self.color_primary
                    thick = 1.0
                else:
                    col_x = col_z = self.color_sub
                    thick = 0.8

                # Vertical line at X=curr running along Z
                lines.append((
                    np.array([curr, elev, -half], dtype=np.float32),
                    np.array([curr, elev, half], dtype=np.float32),
                    col_x,
                    thick
                ))
                # Horizontal line at Z=curr running along X
                lines.append((
                    np.array([-half, elev, curr], dtype=np.float32),
                    np.array([half, elev, curr], dtype=np.float32),
                    col_z,
                    thick
                ))
                curr += sub_step

        elif self.plane == GridPlane.YZ:
            # Side plane: Y varies horizontally, Z varies vertically at X=elev
            curr = -half
            while curr <= half + GEOMETRIC_TOLERANCE:
                is_major = (abs(curr % self.grid_step) < 1e-3) or (abs((curr % self.grid_step) - self.grid_step) < 1e-3)
                is_center = abs(curr) < GEOMETRIC_TOLERANCE

                if is_center:
                    col_y = self.color_axis_z  # Y=0 line runs along Z (Blue)
                    col_z = self.color_axis_y  # Z=0 line runs along Y (Green)
                    thick = 1.6
                elif is_major:
                    col_y = col_z = self.color_primary
                    thick = 1.0
                else:
                    col_y = col_z = self.color_sub
                    thick = 0.8

                # Vertical line at Y=curr running along Z
                lines.append((
                    np.array([elev, curr, -half], dtype=np.float32),
                    np.array([elev, curr, half], dtype=np.float32),
                    col_y,
                    thick
                ))
                # Horizontal line at Z=curr running along Y
                lines.append((
                    np.array([elev, -half, curr], dtype=np.float32),
                    np.array([elev, half, curr], dtype=np.float32),
                    col_z,
                    thick
                ))
                curr += sub_step

        if not lines:
            return

        # Vectorized projection
        all_pts = np.vstack([np.vstack([p1, p2]) for p1, p2, _, _ in lines])
        screen_pts, depths, valid = camera.project_points(
            all_pts, view_width, view_height, origin_x, origin_y
        )

        for i in range(len(lines)):
            idx = i * 2
            if valid[idx] and valid[idx + 1]:
                p1_sc = screen_pts[idx]
                p2_sc = screen_pts[idx + 1]
                _, _, col, thick = lines[i]
                dpg.draw_line(
                    p1_sc, p2_sc,
                    color=col,
                    thickness=thick,
                    parent=drawlist_tag
                )

