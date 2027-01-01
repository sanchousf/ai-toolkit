"""
CapsuleModel Primitive Module.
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

class CapsuleModel(MeshObject):
    """
    Parametric 3D Capsule (Cylinder body + 2 seamless hemispherical caps).
    """

    def _has_analytical_sdf_internal(self) -> bool:
        return True

    def __init__(
        self,
        radius: float = 14.0,
        height: float = 28.0,
        cap_rings: int = 10,
        radial_segments: int = 24,
        origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
        color: Tuple[int, int, int, int] = (100, 210, 160, 255)
    ):
        super().__init__(name="Capsule", color=color)
        self._radius: float = float(max(MIN_DIMENSION, radius))
        self._height: float = float(max(MIN_DIMENSION, height))
        self._cap_rings: int = int(max(3, cap_rings))
        self._radial_segments: int = int(max(4, radial_segments))
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        self.construct_mesh()

    @property
    def radius(self) -> float:
        return self._radius

    @property
    def height(self) -> float:
        return self._height

    @property
    def cap_rings(self) -> int:
        return self._cap_rings

    @property
    def radial_segments(self) -> int:
        return self._radial_segments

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
        height: Optional[float] = None,
        cap_rings: Optional[int] = None,
        radial_segments: Optional[int] = None,
        origin_mode: Optional[Union[OriginMode, str]] = None
    ) -> None:
        if radius is not None:
            self._radius = float(max(MIN_DIMENSION, radius))
        if height is not None:
            self._height = float(max(MIN_DIMENSION, height))
        if cap_rings is not None:
            self._cap_rings = int(max(3, cap_rings))
        if radial_segments is not None:
            self._radial_segments = int(max(4, radial_segments))
        if origin_mode is not None:
            self._origin_mode = OriginMode.from_value(origin_mode)
        self.construct_mesh()

    def construct_mesh(self) -> None:
        """Construct capsule with bottom hemisphere, cylindrical body, and top hemisphere."""
        r = self._radius
        h = self._height
        rings = self._cap_rings
        segs = self._radial_segments

        total_h = h + 2.0 * r
        z_base = 0.0 if self._origin_mode == "ground" else -total_h / 2.0
        z_bot_center = z_base + r
        z_top_center = z_base + r + h

        verts = []
        faces = []

        # 0: South Pole
        verts.append([0.0, 0.0, z_bot_center - r])

        # Bottom hemisphere intermediate rings: i from 1 to rings
        for i in range(1, rings + 1):
            phi = -math.pi / 2.0 + (math.pi / 2.0) * i / rings
            z = z_bot_center + r * math.sin(phi)
            r_xy = r * math.cos(phi)
            for j in range(segs):
                theta = 2.0 * math.pi * j / segs
                verts.append([r_xy * math.cos(theta), r_xy * math.sin(theta), z])

        # Top hemisphere intermediate rings: i from 0 to rings - 1
        top_start_idx = len(verts)
        for i in range(rings):
            phi = (math.pi / 2.0) * i / rings
            z = z_top_center + r * math.sin(phi)
            r_xy = r * math.cos(phi)
            for j in range(segs):
                theta = 2.0 * math.pi * j / segs
                verts.append([r_xy * math.cos(theta), r_xy * math.sin(theta), z])

        # North Pole
        north_pole_idx = len(verts)
        verts.append([0.0, 0.0, z_top_center + r])

        verts = np.array(verts, dtype=np.float32)

        # 1. South pole cap
        for j in range(segs):
            next_j = (j + 1) % segs
            faces.append([0, 1 + next_j, 1 + j])

        # 2. Bottom hemisphere quads
        for i in range(1, rings):
            r_curr = 1 + (i - 1) * segs
            r_next = 1 + i * segs
            for j in range(segs):
                next_j = (j + 1) % segs
                u0 = r_curr + j
                u1 = r_curr + next_j
                w0 = r_next + j
                w1 = r_next + next_j
                faces.append([u0, u1, w1])
                faces.append([u0, w1, w0])

        # 3. Cylindrical body
        bot_eq = 1 + (rings - 1) * segs
        top_eq = top_start_idx
        for j in range(segs):
            next_j = (j + 1) % segs
            b0 = bot_eq + j
            b1 = bot_eq + next_j
            t0 = top_eq + j
            t1 = top_eq + next_j
            faces.append([b0, b1, t1])
            faces.append([b0, t1, t0])

        # 4. Top hemisphere quads
        for i in range(rings - 1):
            r_curr = top_start_idx + i * segs
            r_next = top_start_idx + (i + 1) * segs
            for j in range(segs):
                next_j = (j + 1) % segs
                u0 = r_curr + j
                u1 = r_curr + next_j
                w0 = r_next + j
                w1 = r_next + next_j
                faces.append([u0, u1, w1])
                faces.append([u0, w1, w0])

        # 5. North pole cap
        top_last_ring = top_start_idx + (rings - 1) * segs
        for j in range(segs):
            next_j = (j + 1) % segs
            faces.append([top_last_ring + j, top_last_ring + next_j, north_pole_idx])

        self._vertices = verts
        self._faces = np.array(faces, dtype=np.int32)
        self._mesh_cached = True
        self.recompute_normals()

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """Exact canonical signed distance for 3D Capsule."""
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts = p.reshape(-1, 3)

        total_h = self._height + 2.0 * self._radius
        z_base = 0.0 if self._origin_mode == "ground" else -total_h / 2.0
        z_a = z_base + self._radius
        z_b = z_base + self._radius + self._height

        z = pts[..., 2]
        z_clamped = np.clip(z, z_a, z_b)
        dx = pts[..., 0]
        dy = pts[..., 1]
        dz = z - z_clamped
        dist = np.sqrt(dx**2 + dy**2 + dz**2) - self._radius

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
        """Exact analytical gradient vector of 3D Capsule SDF in local frame."""
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts = p.reshape(-1, 3)

        total_h = self._height + 2.0 * self._radius
        z_base = 0.0 if self._origin_mode == "ground" else -total_h / 2.0
        z_a = z_base + self._radius
        z_b = z_base + self._radius + self._height

        z = pts[..., 2]
        z_clamped = np.clip(z, z_a, z_b)
        dx = pts[..., 0]
        dy = pts[..., 1]
        dz = z - z_clamped
        v = np.stack([dx, dy, dz], axis=-1)

        norm = np.linalg.norm(v, axis=-1, keepdims=True)
        safe_norm = np.where(norm == 0.0, 1.0, norm)
        default_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        grad = np.where(norm == 0.0, default_dir, v / safe_norm)

        return grad[0] if is_single else grad

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> Any:
        """Construct an exact analytic BRepObject for this CapsuleModel."""
        from ..brep.converters import capsule_to_brep

        brep = capsule_to_brep(
            radius=self._radius,
            height=self._height,
            origin_mode=self._origin_mode,
            name=self.name,
            color=self._color,
            mesh_resolution=self.mesh_resolution,
        )
        brep._transform = self._transform.copy()
        return brep


__all__ = ["CapsuleModel"]
