"""
SphereModel Primitive Module.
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

class SphereModel(MeshObject):
    """
    Parametric 3D UV Sphere with pole apex vertices.
    """

    def _has_analytical_sdf_internal(self) -> bool:
        return True

    def __init__(
        self,
        radius: float = 20.0,
        rings: int = 18,
        sectors: int = 24,
        origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
        color: Tuple[int, int, int, int] = (90, 180, 240, 255),
        name: Optional[str] = None,
        user_data: Any = None,
    ):
        super().__init__(name=name or "Sphere", color=color, user_data=user_data)
        self._radius: float = float(max(MIN_DIMENSION, radius))
        self._rings: int = int(max(4, rings))
        self._sectors: int = int(max(4, sectors))
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        self.construct_mesh()

    @property
    def radius(self) -> float:
        return self._radius

    @property
    def rings(self) -> int:
        return self._rings

    @property
    def sectors(self) -> int:
        return self._sectors

    @property
    def origin_mode(self) -> OriginMode:
        return self._origin_mode

    @origin_mode.setter
    def origin_mode(self, mode: Union[OriginMode, str]) -> None:
        self._origin_mode = OriginMode.from_value(mode)
        self.construct_mesh()

    def update_parameters(
        self,
        radius: Optional[float] = None,
        rings: Optional[int] = None,
        sectors: Optional[int] = None,
        origin_mode: Optional[Union[OriginMode, str]] = None
    ) -> None:
        if radius is not None:
            self._radius = float(max(MIN_DIMENSION, radius))
        if rings is not None:
            self._rings = int(max(4, rings))
        if sectors is not None:
            self._sectors = int(max(4, sectors))
        if origin_mode is not None:
            self._origin_mode = OriginMode.from_value(origin_mode)
        self.construct_mesh()

    def construct_mesh(self) -> None:
        """Construct UV Sphere canonical vertices and triangular faces."""
        r = self._radius
        rings = self._rings
        sectors = self._sectors
        z_offset = r if self._origin_mode == "ground" else 0.0

        verts = []
        faces = []

        # 0: Single South Pole vertex
        verts.append([0.0, 0.0, -r + z_offset])

        # Intermediate rings: i from 1 to rings - 1
        for i in range(1, rings):
            phi = -math.pi / 2.0 + math.pi * i / rings
            z = r * math.sin(phi) + z_offset
            r_xy = r * math.cos(phi)
            for j in range(sectors):
                theta = 2.0 * math.pi * j / sectors
                verts.append([r_xy * math.cos(theta), r_xy * math.sin(theta), z])

        # North Pole vertex (index = len(verts))
        north_pole_idx = len(verts)
        verts.append([0.0, 0.0, r + z_offset])

        verts = np.array(verts, dtype=np.float32)

        # 1. South pole cap
        for j in range(sectors):
            next_j = (j + 1) % sectors
            r0 = 1 + j
            r1 = 1 + next_j
            faces.append([0, r1, r0])

        # 2. Intermediate body rings
        for i in range(1, rings - 1):
            ring_curr = 1 + (i - 1) * sectors
            ring_next = 1 + i * sectors
            for j in range(sectors):
                next_j = (j + 1) % sectors
                u0 = ring_curr + j
                u1 = ring_curr + next_j
                w0 = ring_next + j
                w1 = ring_next + next_j
                faces.append([u0, u1, w1])
                faces.append([u0, w1, w0])

        # 3. North pole cap
        last_ring = 1 + (rings - 2) * sectors
        for j in range(sectors):
            next_j = (j + 1) % sectors
            u0 = last_ring + j
            u1 = last_ring + next_j
            faces.append([u0, u1, north_pole_idx])

        self._vertices = verts
        self._faces = np.array(faces, dtype=np.int32)
        self._mesh_cached = True
        self.recompute_normals()

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """Canonical signed distance for 3D Sphere in local frame."""
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts = p.reshape(-1, 3)

        center_z = self._radius if self._origin_mode == "ground" else 0.0
        center = np.array([0.0, 0.0, center_z], dtype=np.float32)

        p_rel = pts - center
        dist = np.linalg.norm(p_rel, axis=-1) - self._radius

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
        """Exact analytical gradient vector of 3D Sphere SDF in local frame."""
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts = p.reshape(-1, 3)

        center_z = self._radius if self._origin_mode == "ground" else 0.0
        center = np.array([0.0, 0.0, center_z], dtype=np.float32)

        p_rel = pts - center
        norms = np.linalg.norm(p_rel, axis=-1, keepdims=True)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        default_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        grad = np.where(norms == 0.0, default_dir, p_rel / safe_norms)

        return grad[0] if is_single else grad


__all__ = ["SphereModel"]
