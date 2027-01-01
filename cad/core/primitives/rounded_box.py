"""
RoundedBoxModel Primitive Module.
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

class RoundedBoxModel(MeshObject):
    """
    Parametric 3D Box with rounded vertical corners in XY.
    """

    def _has_analytical_sdf_internal(self) -> bool:
        return True

    def __init__(
        self,
        length: float = 50.0,
        width: float = 35.0,
        height: float = 25.0,
        radius: float = 5.0,
        segments: int = 12,
        origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        name: Optional[str] = None,
        user_data: Any = None,
    ):
        self._length: float = float(max(MIN_DIMENSION, length))
        self._width: float = float(max(MIN_DIMENSION, width))
        self._height: float = float(max(MIN_DIMENSION, height))
        self._radius: float = float(max(0.0, radius))
        self._segments: int = max(2, int(segments))
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        self._init_done: bool = False
        super().__init__(name=name or "RoundedBox", color=color, user_data=user_data)
        self._init_done = True
        self.construct_mesh()

    @property
    def length(self) -> float:
        return self._length

    @property
    def width(self) -> float:
        return self._width

    @property
    def height(self) -> float:
        return self._height

    @property
    def radius(self) -> float:
        return self._radius

    @property
    def segments(self) -> int:
        return self._segments

    @property
    def origin_mode(self) -> OriginMode:
        return self._origin_mode

    @origin_mode.setter
    def origin_mode(self, mode: Union[OriginMode, str]) -> None:
        self._origin_mode = OriginMode.from_value(mode)
        if getattr(self, "_init_done", False):
            self.construct_mesh()

    def update_parameters(
        self,
        length: Optional[float] = None,
        width: Optional[float] = None,
        height: Optional[float] = None,
        radius: Optional[float] = None,
        segments: Optional[int] = None,
        origin_mode: Optional[Union[OriginMode, str]] = None,
    ) -> None:
        if length is not None:
            self._length = float(max(MIN_DIMENSION, length))
        if width is not None:
            self._width = float(max(MIN_DIMENSION, width))
        if height is not None:
            self._height = float(max(MIN_DIMENSION, height))
        if radius is not None:
            self._radius = float(max(0.0, radius))
        if segments is not None:
            self._segments = max(2, int(segments))
        if origin_mode is not None:
            self._origin_mode = OriginMode.from_value(origin_mode)
        self.construct_mesh()

    def construct_mesh(self) -> None:
        """Construct watertight rounded-rectangle prism with outward normals."""
        l, w, h = self._length, self._width, self._height
        r = max(1e-4, min(self._radius, l * 0.499, w * 0.499))
        s = self._segments
        dx = max(0.0, l * 0.5 - r)
        dy = max(0.0, w * 0.5 - r)
        z0, z1 = (0.0, h) if self._origin_mode == "ground" else (-h * 0.5, h * 0.5)

        # Sample 4 corner arcs CCW in XY
        corners = [
            (dx, -dy, -math.pi * 0.5, 0.0),
            (dx, dy, 0.0, math.pi * 0.5),
            (-dx, dy, math.pi * 0.5, math.pi),
            (-dx, -dy, math.pi, 1.5 * math.pi),
        ]
        ring_xy: List[Tuple[float, float]] = []
        for cx, cy, a0, a1 in corners:
            for i in range(s + 1):
                ang = a0 + (a1 - a0) * (i / s)
                ring_xy.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))

        n = len(ring_xy)
        verts: List[List[float]] = []
        for x, y in ring_xy:
            verts.append([x, y, z0])
        for x, y in ring_xy:
            verts.append([x, y, z1])
        bot_center_idx = len(verts)
        verts.append([0.0, 0.0, z0])
        top_center_idx = len(verts)
        verts.append([0.0, 0.0, z1])

        faces: List[List[int]] = []
        for i in range(n):
            j = (i + 1) % n
            # Side quad
            faces.append([i, j, n + j])
            faces.append([i, n + j, n + i])
            # Bottom cap (-Z)
            faces.append([bot_center_idx, j, i])
            # Top cap (+Z)
            faces.append([top_center_idx, n + i, n + j])

        self._vertices = np.array(verts, dtype=np.float32)
        self._faces = np.array(faces, dtype=np.int32)
        self._mesh_cached = True
        self.recompute_normals()

    def signed_distance_local(self, points: np.ndarray) -> Union[float, np.ndarray]:
        pts = np.asarray(points, dtype=np.float64)
        is_single = pts.ndim == 1
        if is_single:
            pts = pts[None, :]

        r = min(self._radius, self._length * 0.499, self._width * 0.499)
        hx = self._length * 0.5 - r
        hy = self._width * 0.5 - r
        hz = self._height * 0.5
        z_mid = hz if self._origin_mode == "ground" else 0.0

        qx = np.abs(pts[:, 0]) - hx
        qy = np.abs(pts[:, 1]) - hy
        d_xy = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r
        d_z = np.abs(pts[:, 2] - z_mid) - hz
        d = np.hypot(np.maximum(d_xy, 0.0), np.maximum(d_z, 0.0)) + np.minimum(np.maximum(d_xy, d_z), 0.0)
        return float(d[0]) if is_single else d

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> Any:
        """Construct an exact analytic BRepObject for this RoundedBoxModel."""
        from ..brep.converters import rounded_box_to_brep

        brep = rounded_box_to_brep(
            length=self._length,
            width=self._width,
            height=self._height,
            radius=self._radius,
            origin_mode=self._origin_mode,
            name=self.name,
            color=self._color,
            mesh_resolution=self.mesh_resolution,
        )
        brep._transform = self._transform.copy()
        return brep


__all__ = ["RoundedBoxModel"]
