"""
Parametric 3D Primitives and Signed Distance Functions (SDF) Module.
Provides BoxModel, SphereModel, CylinderModel, CapsuleModel, ConeModel, and TorusModel.
All primitives generate canonical local geometry and evaluate canonical signed distance fields,
relying on MeshObject's hierarchical transformation pipeline.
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

from .polyline import PolylineModel, PolylineObject


class BoxModel(MeshObject):
    """
    Parametric 3D Box with custom length, width, and height.
    """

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

        center_z = self._height / 2.0 if self._origin_mode == "ground" else 0.0
        center = np.array([0.0, 0.0, center_z], dtype=np.float32)
        b = np.array([self._length / 2.0, self._width / 2.0, self._height / 2.0], dtype=np.float32)

        p_rel = pts - center
        q = np.abs(p_rel) - b
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
        inside = np.minimum(np.max(q, axis=-1), 0.0)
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


class SphereModel(MeshObject):
    """
    Parametric 3D UV Sphere with pole apex vertices.
    """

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


class CylinderModel(MeshObject):
    """
    Parametric 3D Cylinder with end caps.
    """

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

        center_z = self._height / 2.0 if self._origin_mode == "ground" else 0.0
        center = np.array([0.0, 0.0, center_z], dtype=np.float32)

        p_rel = pts - center
        d_xy = np.linalg.norm(p_rel[..., :2], axis=-1) - self._radius
        d_z = np.abs(p_rel[..., 2]) - self._height / 2.0
        outside = np.sqrt(np.maximum(d_xy, 0.0)**2 + np.maximum(d_z, 0.0)**2)
        inside = np.minimum(np.maximum(d_xy, d_z), 0.0)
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


class CapsuleModel(MeshObject):
    """
    Parametric 3D Capsule (Cylinder body + 2 seamless hemispherical caps).
    """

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


class ConeModel(MeshObject):
    """
    Parametric 3D Cone / Frustum (support sharp or truncated top).
    """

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


class TorusModel(MeshObject):
    """
    Parametric 3D Torus (Donut / Ring).
    """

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



class WedgeModel(MeshObject):
    """
    Parametric 3D Wedge / Right-Triangular Prism (Ramp) or Trapezoidal Incline.
    """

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


class RegularPrismModel(MeshObject):
    """
    Parametric Regular N-Gon Prism (Hexagonal, Triangular, Pentagonal, Octagonal, etc.).
    """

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


class RoundedBoxModel(MeshObject):
    """
    Parametric 3D Box with rounded vertical corners in XY.
    """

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


__all__ = [
    "BoxModel",
    "RoundedBoxModel",
    "SphereModel",
    "CylinderModel",
    "CapsuleModel",
    "ConeModel",
    "TorusModel",
    "PolylineModel",
    "PolylineObject",
    "WedgeModel",
    "RegularPrismModel",
    "OriginMode",
]

