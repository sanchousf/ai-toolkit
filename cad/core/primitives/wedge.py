"""
WedgeModel Primitive Module.
"""

from __future__ import annotations
import math
from typing import Tuple, Optional, List, Union, Any
import numpy as np

from ..geometry.object import MeshObject
from ..geometry.enums import OriginMode
from ..common.constants import (
    GEOMETRIC_TOLERANCE,
    MIN_FEATURE_SIZE,
    MIN_DIMENSION,
    MIN_PRIMITIVE_DIMENSION,
)

class WedgeModel(MeshObject):
    """
    Parametric 3D Wedge / Right-Triangular Prism (Ramp) or Trapezoidal Incline.
    """

    def _has_analytical_sdf_internal(self) -> bool:
        return True

    def __init__(
        self,
        dx: float = 50.0,
        dy: float = 30.0,
        dz: float = 20.0,
        ltx: float = 0.0,
        origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        name: Optional[str] = None,
        user_data: Any = None,
    ):
        self._dx: float = float(max(MIN_DIMENSION, dx))
        self._dy: float = float(max(MIN_DIMENSION, dy))
        self._dz: float = float(max(MIN_DIMENSION, dz))
        self._ltx: float = float(max(0.0, min(self._dx, ltx)))
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        super().__init__(
            name=name or "Wedge",
            color=color,
            user_data=user_data,
        )
        self.construct_mesh()

    @property
    def dx(self) -> float:
        return self._dx

    @property
    def dy(self) -> float:
        return self._dy

    @property
    def dz(self) -> float:
        return self._dz

    @property
    def ltx(self) -> float:
        return self._ltx

    @property
    def origin_mode(self) -> OriginMode:
        return self._origin_mode

    @origin_mode.setter
    def origin_mode(self, mode: Union[OriginMode, str]) -> None:
        self._origin_mode = OriginMode.from_value(mode)
        self.construct_mesh()

    def update_parameters(
        self,
        dx: Optional[float] = None,
        dy: Optional[float] = None,
        dz: Optional[float] = None,
        ltx: Optional[float] = None,
        origin_mode: Optional[Union[OriginMode, str]] = None,
    ) -> None:
        if dx is not None:
            self._dx = float(max(MIN_DIMENSION, dx))
        if dy is not None:
            self._dy = float(max(MIN_DIMENSION, dy))
        if dz is not None:
            self._dz = float(max(MIN_DIMENSION, dz))
        if ltx is not None:
            self._ltx = float(max(0.0, min(self._dx, ltx)))
        if origin_mode is not None:
            self._origin_mode = OriginMode.from_value(origin_mode)
        self.construct_mesh()

    def construct_mesh(self) -> None:
        """Construct Wedge canonical vertices and triangular faces with outward normals."""
        hx, hy = self._dx / 2.0, self._dy / 2.0
        h = self._dz
        ltx = min(self._dx, self._ltx)

        z0 = 0.0 if self._origin_mode == "ground" else -h / 2.0
        z1 = z0 + h

        if ltx <= GEOMETRIC_TOLERANCE:
            # 6-vertex right triangular prism
            verts = [
                [-hx, -hy, z0],  # 0: bottom front left
                [ hx, -hy, z0],  # 1: bottom front right
                [ hx,  hy, z0],  # 2: bottom back right
                [-hx,  hy, z0],  # 3: bottom back left
                [ hx, -hy, z1],  # 4: top ridge front
                [ hx,  hy, z1],  # 5: top ridge back
            ]
            faces = [
                # Bottom face (-Z)
                [0, 2, 1], [0, 3, 2],
                # Back vertical wall (+X)
                [1, 2, 5], [1, 5, 4],
                # Sloped hypotenuse face
                [0, 4, 5], [0, 5, 3],
                # Front triangular wall (-Y)
                [0, 1, 4],
                # Back triangular wall (+Y)
                [3, 5, 2],
            ]
        else:
            # 8-vertex trapezoidal incline (truncated wedge)
            tx = hx - ltx
            verts = [
                [-hx, -hy, z0],  # 0
                [ hx, -hy, z0],  # 1
                [ hx,  hy, z0],  # 2
                [-hx,  hy, z0],  # 3
                [ tx, -hy, z1],  # 4
                [ hx, -hy, z1],  # 5
                [ hx,  hy, z1],  # 6
                [ tx,  hy, z1],  # 7
            ]
            faces = [
                # Bottom (-Z)
                [0, 2, 1], [0, 3, 2],
                # Top flat plateau (+Z)
                [4, 5, 6], [4, 6, 7],
                # Back vertical face (+X)
                [1, 2, 6], [1, 6, 5],
                # Sloped face
                [0, 4, 7], [0, 7, 3],
                # Side 1 (-Y)
                [0, 1, 5], [0, 5, 4],
                # Side 2 (+Y)
                [3, 7, 6], [3, 6, 2],
            ]

        self._vertices = np.array(verts, dtype=np.float32)
        self._faces = np.array(faces, dtype=np.int32)
        self._mesh_cached = True
        self.recompute_normals()

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """Canonical signed distance for 3D Wedge in local frame."""
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts = p.reshape(-1, 3)

        hx, hy = self._dx / 2.0, self._dy / 2.0
        h = self._dz
        z0 = 0.0 if self._origin_mode == "ground" else -h / 2.0

        x = pts[:, 0]
        y = pts[:, 1]
        z = pts[:, 2] - z0

        # Plane bounding box constraints:
        d_x_bot = -hx - x
        d_x_top = x - hx
        d_y_bot = -hy - y
        d_y_top = y - hy
        d_z_bot = -z
        d_z_top = z - h

        # Sloped plane: rises from (-hx, z=0) to (hx, z=h)
        # Normal of slope n = [-h, 0, dx] / sqrt(h^2 + dx^2)
        len_slope = math.sqrt(h * h + self._dx * self._dx)
        nx = -h / len_slope
        nz = self._dx / len_slope
        # Plane passes through (-hx, 0)
        d_slope = nx * (x - (-hx)) + nz * z

        # Combined interior signed distance (negative inside, positive outside)
        dists = np.maximum.reduce([d_x_bot, d_x_top, d_y_bot, d_y_top, d_z_bot, d_slope])
        return float(dists[0]) if is_single else dists

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> Any:
        """Construct an exact analytic BRepObject for this WedgeModel."""
        from ..brep.converters import wedge_to_brep

        brep = wedge_to_brep(
            dx=self._dx,
            dy=self._dy,
            dz=self._dz,
            ltx=self._ltx,
            origin_mode=self._origin_mode,
            name=self.name,
            color=self._color,
            mesh_resolution=self.mesh_resolution,
        )
        brep._transform = self._transform.copy()
        return brep


__all__ = ["WedgeModel"]
