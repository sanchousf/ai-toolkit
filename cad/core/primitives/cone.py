"""
ConeModel Primitive Module.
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

class ConeModel(MeshObject):
    """
    Parametric 3D Cone / Frustum (support sharp or truncated top).
    """

    def _has_analytical_sdf_internal(self) -> bool:
        return True

    def __init__(
        self,
        base_radius: float = 22.0,
        top_radius: float = 0.0,  # 0 for sharp point
        height: float = 40.0,
        segments: int = 24,
        origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
        color: Tuple[int, int, int, int] = (240, 160, 90, 255)
    ):
        super().__init__(name="Cone", color=color)
        self._base_radius: float = float(max(MIN_DIMENSION, base_radius))
        self._top_radius: float = float(max(0.0, top_radius))
        self._height: float = float(max(MIN_DIMENSION, height))
        self._segments: int = int(max(3, segments))
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        self.construct_mesh()

    @property
    def base_radius(self) -> float:
        return self._base_radius

    @property
    def top_radius(self) -> float:
        return self._top_radius

    @property
    def height(self) -> float:
        return self._height

    @property
    def segments(self) -> int:
        return self._segments

    @property
    def origin_mode(self) -> OriginMode:
        return self._origin_mode

    @origin_mode.setter
    def origin_mode(self, mode: Union[OriginMode, str]) -> None:
        self._origin_mode = OriginMode.from_value(mode)
        self.construct_mesh()

    def update_parameters(
        self,
        base_radius: Optional[float] = None,
        top_radius: Optional[float] = None,
        height: Optional[float] = None,
        segments: Optional[int] = None,
        origin_mode: Optional[Union[OriginMode, str]] = None
    ) -> None:
        if base_radius is not None:
            self._base_radius = float(max(MIN_DIMENSION, base_radius))
        if top_radius is not None:
            self._top_radius = float(max(0.0, top_radius))
        if height is not None:
            self._height = float(max(MIN_DIMENSION, height))
        if segments is not None:
            self._segments = int(max(3, segments))
        if origin_mode is not None:
            self._origin_mode = OriginMode.from_value(origin_mode)
        self.construct_mesh()

    def construct_mesh(self) -> None:
        """Construct Cone / Frustum canonical vertices and triangular faces."""
        r0 = self._base_radius
        r1 = self._top_radius
        h = self._height
        segs = self._segments

        z0 = 0.0 if self._origin_mode == "ground" else -h / 2.0
        z1 = h if self._origin_mode == "ground" else h / 2.0

        verts = []
        faces = []

        # Center point for bottom cap (index 0)
        verts.append([0.0, 0.0, z0])  # 0

        # Bottom perimeter vertices: indices 1 .. segs
        for i in range(segs):
            theta = 2.0 * math.pi * i / segs
            verts.append([r0 * math.cos(theta), r0 * math.sin(theta), z0])

        if r1 > GEOMETRIC_TOLERANCE:
            # Truncated cone (Frustum)
            verts.append([0.0, 0.0, z1])  # segs + 1
            top_center_idx = segs + 1
            top_offset = segs + 2

            for i in range(segs):
                theta = 2.0 * math.pi * i / segs
                verts.append([r1 * math.cos(theta), r1 * math.sin(theta), z1])

            for i in range(segs):
                next_i = (i + 1) % segs
                b0 = 1 + i
                b1 = 1 + next_i
                t0 = top_offset + i
                t1 = top_offset + next_i

                faces.append([b0, b1, t1])
                faces.append([b0, t1, t0])
                faces.append([0, b1, b0])
                faces.append([top_center_idx, t0, t1])
        else:
            # Sharp Apex Cone
            apex_idx = segs + 1
            verts.append([0.0, 0.0, z1])

            for i in range(segs):
                next_i = (i + 1) % segs
                b0 = 1 + i
                b1 = 1 + next_i
                faces.append([b0, b1, apex_idx])
                faces.append([0, b1, b0])

        self._vertices = np.array(verts, dtype=np.float32)
        self._faces = np.array(faces, dtype=np.int32)
        self._mesh_cached = True
        self.recompute_normals()

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """Exact canonical signed distance for 3D Cone / Frustum."""
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts = p.reshape(-1, 3)

        z_offset = 0.0 if self._origin_mode == "ground" else -self._height / 2.0
        r1, r2, h = self._base_radius, self._top_radius, self._height

        x = pts[..., 0]
        y = pts[..., 1]
        z = pts[..., 2] - z_offset

        q_r = np.sqrt(x**2 + y**2)
        q_z = z

        dr = r2 - r1
        dh = h
        seg_len_sq = dr**2 + dh**2

        v_r = q_r - r1
        v_z = q_z
        t = np.clip((v_r * dr + v_z * dh) / seg_len_sq, 0.0, 1.0)
        closest_side_r = r1 + t * dr
        closest_side_z = t * dh
        d_side_sq = (q_r - closest_side_r)**2 + (q_z - closest_side_z)**2

        d_top_sq = (q_z - h)**2 + np.maximum(q_r - r2, 0.0)**2
        d_bot_sq = q_z**2 + np.maximum(q_r - r1, 0.0)**2

        unsigned_d = np.sqrt(np.minimum(d_side_sq, np.minimum(d_top_sq, d_bot_sq)))
        r_at_z = r1 + (r2 - r1) * np.clip(q_z / h, 0.0, 1.0)
        is_inside = (q_z >= 0.0) & (q_z <= h) & (q_r <= r_at_z)

        side_dist = np.abs(v_r * dh - v_z * dr) / math.sqrt(seg_len_sq)
        inside_d = np.minimum(q_z, np.minimum(h - q_z, side_dist))

        dist = np.where(is_inside, -inside_d, unsigned_d)
        return float(dist[0]) if is_single else dist

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> Any:
        """Construct an exact analytic BRepObject for this ConeModel."""
        from ..brep.converters import cone_to_brep

        brep = cone_to_brep(
            base_radius=self._base_radius,
            top_radius=self._top_radius,
            height=self._height,
            origin_mode=self._origin_mode,
            name=self.name,
            color=self._color,
            mesh_resolution=self.mesh_resolution,
        )
        brep._transform = self._transform.copy()
        return brep


__all__ = ["ConeModel"]
