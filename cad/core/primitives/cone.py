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

        zero = np.float32(0.0)
        one = np.float32(1.0)
        r1 = np.float32(self._base_radius)
        r2 = np.float32(self._top_radius)
        h = np.float32(self._height)
        z_offset = zero if self._origin_mode == "ground" else np.float32(-self._height * 0.5)

        x = pts[:, 0]
        y = pts[:, 1]
        q_z = pts[:, 2] - z_offset
        q_r = np.sqrt(x * x + y * y)

        dr = np.float32(r2 - r1)
        dh = h
        seg_len_sq = np.float32(dr * dr + dh * dh)
        inv_seg_len_sq = np.float32(1.0 / float(seg_len_sq))
        inv_seg_len = np.float32(1.0 / math.sqrt(float(seg_len_sq)))
        inv_h = np.float32(1.0 / float(h))

        v_r = q_r - r1
        t = np.clip((v_r * dr + q_z * dh) * inv_seg_len_sq, zero, one)
        dr_side = q_r - (r1 + t * dr)
        dz_side = q_z - t * dh
        d_side_sq = dr_side * dr_side + dz_side * dz_side

        dz_top = q_z - h
        dr_top = np.maximum(q_r - r2, zero)
        d_top_sq = dz_top * dz_top + dr_top * dr_top

        dr_bot = np.maximum(q_r - r1, zero)
        d_bot_sq = q_z * q_z + dr_bot * dr_bot

        unsigned_d = np.sqrt(np.minimum(d_side_sq, np.minimum(d_top_sq, d_bot_sq)))
        r_at_z = r1 + dr * np.clip(q_z * inv_h, zero, one)
        is_inside = (q_z >= zero) & (q_z <= h) & (q_r <= r_at_z)

        side_dist = np.abs(v_r * dh - q_z * dr) * inv_seg_len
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
