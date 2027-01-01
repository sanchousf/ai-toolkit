"""
TorusModel Primitive Module.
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

class TorusModel(MeshObject):
    """
    Parametric 3D Torus (Donut / Ring).
    """

    def _has_analytical_sdf_internal(self) -> bool:
        return True

    def __init__(
        self,
        major_radius: float = 25.0,  # Ring radius (R)
        tube_radius: Optional[float] = None,    # Tube cross-section radius (r)
        radial_segments: int = 24,   # Segments around the main ring
        tubular_segments: int = 16,  # Segments around the tube
        origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
        color: Tuple[int, int, int, int] = (220, 120, 220, 255),
        name: Optional[str] = None,
        minor_radius: Optional[float] = None,
        user_data: Any = None,
    ):
        actual_tube_radius = minor_radius if tube_radius is None and minor_radius is not None else (tube_radius if tube_radius is not None else 8.0)
        super().__init__(name=name or "Torus", color=color, user_data=user_data)
        self._major_radius: float = float(max(MIN_DIMENSION, major_radius))
        self._tube_radius: float = float(max(MIN_DIMENSION, actual_tube_radius))
        self._radial_segments: int = int(max(4, radial_segments))
        self._tubular_segments: int = int(max(3, tubular_segments))
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        self.construct_mesh()

    @property
    def major_radius(self) -> float:
        return self._major_radius

    @major_radius.setter
    def major_radius(self, val: float) -> None:
        self._major_radius = float(max(MIN_DIMENSION, val))
        self.construct_mesh()

    @property
    def tube_radius(self) -> float:
        return self._tube_radius

    @tube_radius.setter
    def tube_radius(self, val: float) -> None:
        self._tube_radius = float(max(MIN_DIMENSION, val))
        self.construct_mesh()

    @property
    def minor_radius(self) -> float:
        # Alias for tube_radius (minor radius of torus).
        return self._tube_radius

    @minor_radius.setter
    def minor_radius(self, val: float) -> None:
        self.tube_radius = val

    @property
    def radial_segments(self) -> int:
        return self._radial_segments

    @property
    def tubular_segments(self) -> int:
        return self._tubular_segments

    @property
    def origin_mode(self) -> OriginMode:
        return self._origin_mode

    @origin_mode.setter
    def origin_mode(self, mode: Union[OriginMode, str]) -> None:
        self._origin_mode = OriginMode.from_value(mode)
        self.construct_mesh()

    def update_parameters(
        self,
        major_radius: Optional[float] = None,
        tube_radius: Optional[float] = None,
        radial_segments: Optional[int] = None,
        tubular_segments: Optional[int] = None,
        origin_mode: Optional[Union[OriginMode, str]] = None,
        minor_radius: Optional[float] = None,
    ) -> None:
        if minor_radius is not None and tube_radius is None:
            tube_radius = minor_radius
        if major_radius is not None:
            self._major_radius = float(max(MIN_DIMENSION, major_radius))
        if tube_radius is not None:
            self._tube_radius = float(max(MIN_DIMENSION, tube_radius))
        if radial_segments is not None:
            self._radial_segments = int(max(4, radial_segments))
        if tubular_segments is not None:
            self._tubular_segments = int(max(3, tubular_segments))
        if origin_mode is not None:
            self._origin_mode = OriginMode.from_value(origin_mode)
        self.construct_mesh()

    def construct_mesh(self) -> None:
        """Construct Torus surface canonical vertices and triangular faces."""
        R = self._major_radius
        r = self._tube_radius
        n_rad = self._radial_segments
        n_tub = self._tubular_segments
        z_offset = r if self._origin_mode == "ground" else 0.0

        verts = []
        faces = []

        # Generate vertices: u along major ring [0, 2pi), v around tube cross-section [0, 2pi)
        for i in range(n_rad):
            u = 2.0 * math.pi * i / n_rad
            cos_u, sin_u = math.cos(u), math.sin(u)

            for j in range(n_tub):
                v = 2.0 * math.pi * j / n_tub
                cos_v, sin_v = math.cos(v), math.sin(v)

                x = (R + r * cos_v) * cos_u
                y = (R + r * cos_v) * sin_u
                z = r * sin_v + z_offset
                verts.append([x, y, z])

        # Generate faces
        for i in range(n_rad):
            next_i = (i + 1) % n_rad
            for j in range(n_tub):
                next_j = (j + 1) % n_tub

                v0 = i * n_tub + j
                v1 = next_i * n_tub + j
                v2 = next_i * n_tub + next_j
                v3 = i * n_tub + next_j

                faces.append([v0, v1, v2])
                faces.append([v0, v2, v3])

        self._vertices = np.array(verts, dtype=np.float32)
        self._faces = np.array(faces, dtype=np.int32)
        self._mesh_cached = True
        self.recompute_normals()

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """Exact canonical signed distance for 3D Torus."""
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts = p.reshape(-1, 3)

        center_z = self._tube_radius if self._origin_mode == "ground" else 0.0
        p_rel = pts - np.array([0.0, 0.0, center_z], dtype=np.float32)
        xy_norm = np.linalg.norm(p_rel[..., :2], axis=-1)
        qx = xy_norm - self._major_radius
        qz = p_rel[..., 2]
        dist = np.sqrt(qx**2 + qz**2) - self._tube_radius

        return float(dist[0]) if is_single else dist

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> Any:
        """Construct an exact analytic BRepObject for this SphereModel."""
        from ..brep.converters import sphere_to_brep

        brep = sphere_to_brep(
            radius=self._radius,
            origin_mode=self._origin_mode,
            name=self.name,
            color=self._color,
            mesh_resolution=self.mesh_resolution,
        )
        brep._transform = self._transform.copy()
        return brep

    def signed_distance_gradient_local(self, point: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """Exact analytical gradient vector of 3D Torus SDF in local frame."""
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts = p.reshape(-1, 3)

        center_z = self._tube_radius if self._origin_mode == "ground" else 0.0
        center = np.array([0.0, 0.0, center_z], dtype=np.float32)

        p_rel = pts - center
        xy_norm = np.linalg.norm(p_rel[..., :2], axis=-1, keepdims=True)
        safe_xy_norm = np.where(xy_norm == 0.0, 1.0, xy_norm)

        qx = xy_norm - self._major_radius
        qz = p_rel[..., 2:]
        q_len = np.sqrt(qx**2 + qz**2)
        safe_q_len = np.where(q_len == 0.0, 1.0, q_len)

        factor_xy = (qx / safe_q_len) * (1.0 / safe_xy_norm)
        gx = factor_xy * p_rel[..., 0:1]
        gy = factor_xy * p_rel[..., 1:2]
        gz = qz / safe_q_len
        grad = np.concatenate([gx, gy, gz], axis=-1)

        return grad[0] if is_single else grad

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> Any:
        """Construct an exact analytic BRepObject for this TorusModel."""
        from ..brep.converters import torus_to_brep

        brep = torus_to_brep(
            major_radius=self._major_radius,
            tube_radius=self._tube_radius,
            origin_mode=self._origin_mode,
            name=self.name,
            color=self._color,
            mesh_resolution=self.mesh_resolution,
        )
        brep._transform = self._transform.copy()
        return brep


__all__ = ["TorusModel"]
