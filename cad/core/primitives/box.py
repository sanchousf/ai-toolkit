"""
BoxModel Primitive Module.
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

class BoxModel(MeshObject):
    """
    Parametric 3D Box with custom length, width, and height.
    """

    def _has_analytical_sdf_internal(self) -> bool:
        return True

    def __init__(
        self,
        length: float = 50.0,
        width: float = 35.0,
        height: float = 25.0,
        dx: Optional[float] = None,
        dy: Optional[float] = None,
        dz: Optional[float] = None,
        origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
        subdivide: bool = False,
        mesh_resolution: Union[int, Tuple[int, int, int]] = 16,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        name: Optional[str] = None,
        user_data: Any = None,
    ):
        if dx is not None:
            length = dx
        if dy is not None:
            width = dy
        if dz is not None:
            height = dz
        self._length: float = float(max(MIN_DIMENSION, length))
        self._width: float = float(max(MIN_DIMENSION, width))
        self._height: float = float(max(MIN_DIMENSION, height))
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        self._subdivide: bool = subdivide
        self._mesh_resolution: Union[int, Tuple[int, int, int]] = mesh_resolution
        self._init_done: bool = False
        super().__init__(name=name or "Box", color=color, mesh_resolution=mesh_resolution, user_data=user_data)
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
    def origin_mode(self) -> OriginMode:
        return self._origin_mode

    @origin_mode.setter
    def origin_mode(self, mode: Union[OriginMode, str]) -> None:
        self._origin_mode = OriginMode.from_value(mode)
        if getattr(self, "_init_done", False):
            self.construct_mesh()

    @property
    def subdivide(self) -> bool:
        return self._subdivide

    @subdivide.setter
    def subdivide(self, val: bool) -> None:
        self._subdivide = bool(val)
        if getattr(self, "_init_done", False):
            self.construct_mesh()

    @property
    def mesh_resolution(self) -> Union[int, Tuple[int, int, int]]:
        return self._mesh_resolution

    @mesh_resolution.setter
    def mesh_resolution(self, val: Union[int, Tuple[int, int, int]]) -> None:
        self._mesh_resolution = val
        if getattr(self, "_init_done", False) and getattr(self, "_subdivide", False):
            self.construct_mesh()

    def update_parameters(
        self,
        length: Optional[float] = None,
        width: Optional[float] = None,
        height: Optional[float] = None,
        origin_mode: Optional[Union[OriginMode, str]] = None,
        subdivide: Optional[bool] = None,
        mesh_resolution: Optional[Union[int, Tuple[int, int, int]]] = None,
    ) -> None:
        if length is not None:
            self._length = float(max(MIN_DIMENSION, length))
        if width is not None:
            self._width = float(max(MIN_DIMENSION, width))
        if height is not None:
            self._height = float(max(MIN_DIMENSION, height))
        if origin_mode is not None:
            self._origin_mode = OriginMode.from_value(origin_mode)
        if subdivide is not None:
            self._subdivide = subdivide
        if mesh_resolution is not None:
            self._mesh_resolution = mesh_resolution
        self.construct_mesh()

    def construct_mesh(self) -> None:
        """Construct Box canonical vertices and triangular faces with outward normals."""
        l, w, h = self._length, self._width, self._height
        hx, hy = l / 2.0, w / 2.0

        if self._origin_mode == "ground":
            z0, z1 = 0.0, h
        else:
            z0, z1 = -h / 2.0, h / 2.0

        if not self._subdivide:
            verts = [
                [-hx, -hy, z0],  # 0
                [ hx, -hy, z0],  # 1
                [ hx,  hy, z0],  # 2
                [-hx,  hy, z0],  # 3
                [-hx, -hy, z1],  # 4
                [ hx, -hy, z1],  # 5
                [ hx,  hy, z1],  # 6
                [-hx,  hy, z1],  # 7
            ]
            faces = [
                # Bottom face (-Z)
                [0, 2, 1], [0, 3, 2],
                # Top face (+Z)
                [4, 5, 6], [4, 6, 7],
                # Front face (-Y)
                [0, 1, 5], [0, 5, 4],
                # Right face (+X)
                [1, 2, 6], [1, 6, 5],
                # Back face (+Y)
                [2, 3, 7], [2, 7, 6],
                # Left face (-X)
                [3, 0, 4], [3, 4, 7],
            ]
            self._vertices = np.array(verts, dtype=np.float32)
            self._faces = np.array(faces, dtype=np.int32)
            self._mesh_cached = True
            self.recompute_normals()
            return

        # Subdivide planar spans according to mesh_resolution
        res = self._mesh_resolution
        if isinstance(res, (tuple, list, np.ndarray)) and len(res) == 3:
            nx = max(1, int(res[0]))
            ny = max(1, int(res[1]))
            nz = max(1, int(res[2]))
        elif isinstance(res, (int, np.integer, float)) and res > 0:
            r = max(1, int(res))
            max_d = max(l, w, h)
            nx = max(1, int(round((l / max_d) * r)))
            ny = max(1, int(round((w / max_d) * r)))
            nz = max(1, int(round((h / max_d) * r)))
        else:
            max_span = 20.0
            nx = max(1, min(24, int(math.ceil(l / max_span))))
            ny = max(1, min(24, int(math.ceil(w / max_span))))
            nz = max(1, min(24, int(math.ceil(h / max_span))))

        verts: List[np.ndarray] = []
        faces: List[List[int]] = []

        def add_quad_grid(p0: np.ndarray, u_vec: np.ndarray, v_vec: np.ndarray, nu: int, nv: int, flip: bool = False) -> None:
            base_idx = len(verts)
            for j in range(nv + 1):
                v_frac = j / nv
                for i in range(nu + 1):
                    u_frac = i / nu
                    pt = p0 + u_frac * u_vec + v_frac * v_vec
                    verts.append(pt)
            for j in range(nv):
                for i in range(nu):
                    v0 = base_idx + j * (nu + 1) + i
                    v1 = v0 + 1
                    v2 = v0 + (nu + 1) + 1
                    v3 = v0 + (nu + 1)
                    if not flip:
                        faces.append([v0, v1, v2])
                        faces.append([v0, v2, v3])
                    else:
                        faces.append([v0, v2, v1])
                        faces.append([v0, v3, v2])

        # Bottom face (-Z): normal [0, 0, -1]
        add_quad_grid(np.array([-hx, -hy, z0], dtype=np.float32), np.array([l, 0.0, 0.0], dtype=np.float32), np.array([0.0, w, 0.0], dtype=np.float32), nx, ny, flip=True)
        # Top face (+Z): normal [0, 0, +1]
        add_quad_grid(np.array([-hx, -hy, z1], dtype=np.float32), np.array([l, 0.0, 0.0], dtype=np.float32), np.array([0.0, w, 0.0], dtype=np.float32), nx, ny, flip=False)
        # Front face (-Y): normal [0, -1, 0]
        add_quad_grid(np.array([-hx, -hy, z0], dtype=np.float32), np.array([l, 0.0, 0.0], dtype=np.float32), np.array([0.0, 0.0, h], dtype=np.float32), nx, nz, flip=False)
        # Back face (+Y): normal [0, +1, 0]
        add_quad_grid(np.array([-hx,  hy, z0], dtype=np.float32), np.array([l, 0.0, 0.0], dtype=np.float32), np.array([0.0, 0.0, h], dtype=np.float32), nx, nz, flip=True)
        # Left face (-X): normal [-1, 0, 0]
        add_quad_grid(np.array([-hx, -hy, z0], dtype=np.float32), np.array([0.0, w, 0.0], dtype=np.float32), np.array([0.0, 0.0, h], dtype=np.float32), ny, nz, flip=True)
        # Right face (+X): normal [+1, 0, 0]
        add_quad_grid(np.array([ hx, -hy, z0], dtype=np.float32), np.array([0.0, w, 0.0], dtype=np.float32), np.array([0.0, 0.0, h], dtype=np.float32), ny, nz, flip=False)

        self._vertices = np.array(verts, dtype=np.float32)
        self._faces = np.array(faces, dtype=np.int32)
        self._mesh_cached = True
        self.recompute_normals()

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """Canonical signed distance for 3D Box in local frame."""
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts = p.reshape(-1, 3)

        zero = np.float32(0.0)
        hx = np.float32(self._length * 0.5)
        hy = np.float32(self._width * 0.5)
        hz = np.float32(self._height * 0.5)
        cz = hz if self._origin_mode == "ground" else zero

        qx = np.abs(pts[:, 0]) - hx
        qy = np.abs(pts[:, 1]) - hy
        qz = np.abs(pts[:, 2] - cz) - hz

        ox = np.maximum(qx, zero)
        oy = np.maximum(qy, zero)
        oz = np.maximum(qz, zero)
        outside = np.sqrt(ox * ox + oy * oy + oz * oz)
        inside = np.minimum(np.maximum(np.maximum(qx, qy), qz), zero)
        dist = outside + inside

        return float(dist[0]) if is_single else dist

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> Any:
        """Construct an exact analytic BRepObject for this BoxModel."""
        from ..brep.converters import box_to_brep

        brep = box_to_brep(
            length=self._length,
            width=self._width,
            height=self._height,
            origin_mode=self._origin_mode,
            name=self.name,
            color=self._color,
            mesh_resolution=self._mesh_resolution,
        )
        brep._transform = self._transform.copy()
        return brep


__all__ = ["BoxModel"]
