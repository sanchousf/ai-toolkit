"""
RegularPrismModel Primitive Module.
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

class RegularPrismModel(MeshObject):
    """
    Parametric Regular N-Gon Prism (Hexagonal, Triangular, Pentagonal, Octagonal, etc.).
    """

    def _has_analytical_sdf_internal(self) -> bool:
        return True

    def __init__(
        self,
        sides: int = 6,
        radius: float = 20.0,
        circumradius: Optional[float] = None,
        height: float = 30.0,
        origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        name: Optional[str] = None,
        user_data: Any = None,
    ):
        if circumradius is not None:
            radius = circumradius
        self._sides: int = int(max(3, sides))
        self._radius: float = float(max(MIN_DIMENSION, radius))
        self._height: float = float(max(MIN_DIMENSION, height))
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        super().__init__(
            name=name or f"Prism_{self._sides}Gon",
            color=color,
            user_data=user_data,
        )
        self.construct_mesh()

    @property
    def sides(self) -> int:
        return self._sides

    @property
    def radius(self) -> float:
        return self._radius

    @property
    def height(self) -> float:
        return self._height

    @property
    def origin_mode(self) -> OriginMode:
        return self._origin_mode

    @origin_mode.setter
    def origin_mode(self, mode: Union[OriginMode, str]) -> None:
        self._origin_mode = OriginMode.from_value(mode)
        self.construct_mesh()

    def update_parameters(
        self,
        sides: Optional[int] = None,
        radius: Optional[float] = None,
        height: Optional[float] = None,
        origin_mode: Optional[Union[OriginMode, str]] = None,
    ) -> None:
        if sides is not None:
            self._sides = int(max(3, sides))
        if radius is not None:
            self._radius = float(max(MIN_DIMENSION, radius))
        if height is not None:
            self._height = float(max(MIN_DIMENSION, height))
        if origin_mode is not None:
            self._origin_mode = OriginMode.from_value(origin_mode)
        self.construct_mesh()

    def construct_mesh(self) -> None:
        """Construct Regular N-Gon Prism canonical vertices and triangular faces."""
        n = self._sides
        r = self._radius
        h = self._height

        z0 = 0.0 if self._origin_mode == "ground" else -h / 2.0
        z1 = z0 + h

        verts = []
        faces = []

        # 0 .. n-1: bottom ring
        for i in range(n):
            theta = 2.0 * math.pi * i / n
            verts.append([r * math.cos(theta), r * math.sin(theta), z0])

        # n .. 2n-1: top ring
        for i in range(n):
            theta = 2.0 * math.pi * i / n
            verts.append([r * math.cos(theta), r * math.sin(theta), z1])

        # Center vertices for caps: 2n = bottom center, 2n + 1 = top center
        c_bot = 2 * n
        c_top = 2 * n + 1
        verts.append([0.0, 0.0, z0])
        verts.append([0.0, 0.0, z1])

        # Bottom cap triangles (clockwise for normal [0, 0, -1])
        for i in range(n):
            next_i = (i + 1) % n
            faces.append([c_bot, next_i, i])

        # Top cap triangles (counter-clockwise for normal [0, 0, +1])
        for i in range(n):
            next_i = (i + 1) % n
            faces.append([c_top, n + i, n + next_i])

        # Side wall quads (2 triangles each)
        for i in range(n):
            next_i = (i + 1) % n
            b0 = i
            b1 = next_i
            t0 = n + i
            t1 = n + next_i
            faces.append([b0, b1, t1])
            faces.append([b0, t1, t0])

        self._vertices = np.array(verts, dtype=np.float32)
        self._faces = np.array(faces, dtype=np.int32)
        self._mesh_cached = True
        self.recompute_normals()

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """Canonical signed distance for regular N-gon prism in local frame."""
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts = p.reshape(-1, 3)

        n = self._sides
        r = self._radius
        h = self._height
        z_mid = h / 2.0 if self._origin_mode == "ground" else 0.0

        x = pts[:, 0]
        y = pts[:, 1]
        z = pts[:, 2]

        # 2D regular polygon distance
        theta_step = 2.0 * math.pi / n
        half_theta = math.pi / n
        apothem = r * math.cos(half_theta)

        angle = np.arctan2(y, x) + half_theta
        sector_angle = np.mod(angle, theta_step) - half_theta
        rho = np.hypot(x, y)

        px = rho * np.cos(sector_angle)
        py = np.abs(rho * np.sin(sector_angle))

        half_side = r * math.sin(half_theta)
        d_side = px - apothem
        d_corner = np.hypot(np.maximum(px - apothem, 0.0), np.maximum(py - half_side, 0.0))
        d_2d = np.where(py <= half_side, d_side, d_corner)

        # 3D prism combination
        d_z = np.abs(z - z_mid) - h / 2.0
        d_3d = np.maximum(d_2d, d_z)

        return float(d_3d[0]) if is_single else d_3d

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> Any:
        """Construct an exact analytic BRepObject for this RegularPrismModel."""
        from ..brep.converters import regular_prism_to_brep

        brep = regular_prism_to_brep(
            sides=self._sides,
            radius=self._radius,
            height=self._height,
            origin_mode=self._origin_mode,
            name=self.name,
            color=self._color,
            mesh_resolution=self.mesh_resolution,
        )
        brep._transform = self._transform.copy()
        return brep


__all__ = ["RegularPrismModel"]
