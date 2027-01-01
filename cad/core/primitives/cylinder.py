"""
CylinderModel Primitive Module.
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

class CylinderModel(MeshObject):
    """
    Parametric 3D Cylinder with end caps.
    """

    def _has_analytical_sdf_internal(self) -> bool:
        return True

    def __init__(
        self,
        radius: float = 18.0,
        height: float = 40.0,
        segments: int = 24,
        origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
        color: Tuple[int, int, int, int] = (80, 195, 210, 255),
        name: Optional[str] = None,
        user_data: Any = None,
    ):
        super().__init__(name=name or "Cylinder", color=color, user_data=user_data)
        self._radius: float = float(max(MIN_DIMENSION, radius))
        self._height: float = float(max(MIN_DIMENSION, height))
        self._segments: int = int(max(3, segments))
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        self.construct_mesh()

    @property
    def radius(self) -> float:
        return self._radius

    @radius.setter
    def radius(self, val: float) -> None:
        self._radius = float(max(MIN_DIMENSION, val))
        self.construct_mesh()

    @property
    def height(self) -> float:
        return self._height

    @height.setter
    def height(self, val: float) -> None:
        self._height = float(max(MIN_DIMENSION, val))
        self.construct_mesh()

    @property
    def segments(self) -> int:
        return self._segments

    @segments.setter
    def segments(self, val: int) -> None:
        self._segments = int(max(3, val))
        self.construct_mesh()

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
        segments: Optional[int] = None,
        origin_mode: Optional[Union[OriginMode, str]] = None
    ) -> None:
        if radius is not None:
            self._radius = float(max(MIN_DIMENSION, radius))
        if height is not None:
            self._height = float(max(MIN_DIMENSION, height))
        if segments is not None:
            self._segments = int(max(3, segments))
        if origin_mode is not None:
            self._origin_mode = OriginMode.from_value(origin_mode)
        self.construct_mesh()

    def construct_mesh(self) -> None:
        """Construct cylinder side walls and end caps in local space."""
        r = self._radius
        h = self._height
        segs = self._segments

        z0 = 0.0 if self._origin_mode == "ground" else -h / 2.0
        z1 = h if self._origin_mode == "ground" else h / 2.0

        verts = []
        faces = []

        # Center points for bottom cap (index 0) and top cap (index 1)
        verts.append([0.0, 0.0, z0])  # 0
        verts.append([0.0, 0.0, z1])  # 1

        # Circle perimeter vertices
        for i in range(segs):
            theta = 2.0 * math.pi * i / segs
            verts.append([r * math.cos(theta), r * math.sin(theta), z0])
        
        for i in range(segs):
            theta = 2.0 * math.pi * i / segs
            verts.append([r * math.cos(theta), r * math.sin(theta), z1])

        b_offset = 2
        t_offset = 2 + segs

        for i in range(segs):
            next_i = (i + 1) % segs
            b0 = b_offset + i
            b1 = b_offset + next_i
            t0 = t_offset + i
            t1 = t_offset + next_i

            # Side Wall (2 triangles)
            faces.append([b0, b1, t1])
            faces.append([b0, t1, t0])

            # Bottom Cap (normal -Z)
            faces.append([0, b1, b0])

            # Top Cap (normal +Z)
            faces.append([1, t0, t1])

        self._vertices = np.array(verts, dtype=np.float32)
        self._faces = np.array(faces, dtype=np.int32)
        self._mesh_cached = True
        self.recompute_normals()

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """Exact canonical signed distance for 3D Cylinder with caps."""
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts = p.reshape(-1, 3)

        zero = np.float32(0.0)
        r = np.float32(self._radius)
        hz = np.float32(self._height * 0.5)
        cz = hz if self._origin_mode == "ground" else zero

        x = pts[:, 0]
        y = pts[:, 1]
        z = pts[:, 2] - cz

        d_xy = np.sqrt(x * x + y * y) - r
        d_z = np.abs(z) - hz
        ox = np.maximum(d_xy, zero)
        oz = np.maximum(d_z, zero)
        outside = np.sqrt(ox * ox + oz * oz)
        inside = np.minimum(np.maximum(d_xy, d_z), zero)
        dist = outside + inside

        return float(dist[0]) if is_single else dist

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> Any:
        """Construct an exact analytic BRepObject for this CylinderModel."""
        from ..brep.converters import cylinder_to_brep

        brep = cylinder_to_brep(
            radius=self._radius,
            height=self._height,
            origin_mode=self._origin_mode,
            name=self.name,
            color=self._color,
            mesh_resolution=self.mesh_resolution,
        )
        brep._transform = self._transform.copy()
        return brep


__all__ = ["CylinderModel"]
