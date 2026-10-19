"""
2D Sketching and Planar Profile Subsystem.
Powered by Shapely for robust 2D computational geometry, polygon boolean operations,
offsetting (buffering), hole subtraction, and 2D-to-3D coordinate transformations.
"""

from __future__ import annotations
import math
from typing import List, Tuple, Optional, Sequence, Union, Any, Iterator, TYPE_CHECKING
import numpy as np
import shapely.geometry as sg
import shapely.affinity as sa
import shapely.ops as so

if TYPE_CHECKING:
    from .operations import ExtrusionModel, RevolveModel, SweepModel

try:
    from ..common.constants import MIN_FEATURE_SIZE, GEOMETRIC_TOLERANCE
except ImportError:
    from core.common.constants import MIN_FEATURE_SIZE, GEOMETRIC_TOLERANCE



class WorkPlane:
    """
    Represents an arbitrary 2D sketch plane in 3D Euclidean space.
    Provides local (u, v) <-> world (x, y, z) coordinate conversions and transform matrices.
    """

    def __init__(
        self,
        origin: Union[str, Sequence[float]] = (0.0, 0.0, 0.0),
        normal: Sequence[float] = (0.0, 0.0, 1.0),
        x_dir: Optional[Sequence[float]] = None,
        name: str = "WorkPlane",
    ):
        if isinstance(origin, str):
            other = WorkPlane.from_value(origin)
            self.name = name if name != "WorkPlane" else other.name
            self.origin = other.origin.copy()
            self.normal = other.normal.copy()
            self.x_dir = other.x_dir.copy()
            self.y_dir = other.y_dir.copy()
            return

        self.name = name
        self.origin = np.asarray(origin, dtype=np.float32).reshape(3)

        n = np.asarray(normal, dtype=np.float32).reshape(3)
        n_len = float(np.linalg.norm(n))
        if n_len < 1e-6:
            n = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        else:
            n /= n_len
        self.normal = n

        if x_dir is not None:
            x = np.asarray(x_dir, dtype=np.float32).reshape(3)
            # Orthogonalize x against n
            x = x - np.dot(x, self.normal) * self.normal
            x_len = float(np.linalg.norm(x))
            if x_len < 1e-6:
                x = self._compute_orthogonal_x(self.normal)
            else:
                x /= x_len
        else:
            x = self._compute_orthogonal_x(self.normal)

        self.x_dir = x
        self.y_dir = np.cross(self.normal, self.x_dir)
        y_len = float(np.linalg.norm(self.y_dir))
        if y_len > 1e-6:
            self.y_dir /= y_len

    @staticmethod
    def _compute_orthogonal_x(normal: np.ndarray) -> np.ndarray:
        """Find a reliable perpendicular X vector for any normal direction."""
        if abs(normal[0]) < 0.8 and abs(normal[1]) < 0.8:
            v = np.cross(normal, np.array([1.0, 0.0, 0.0], dtype=np.float32))
        else:
            v = np.cross(normal, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        v_len = float(np.linalg.norm(v))
        return v / v_len if v_len > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float32)

    @classmethod
    def xy(cls, z: float = 0.0, name: str = "XY_Plane") -> WorkPlane:
        return cls(origin=(0.0, 0.0, z), normal=(0.0, 0.0, 1.0), x_dir=(1.0, 0.0, 0.0), name=name)

    @classmethod
    def xz(cls, y: float = 0.0, name: str = "XZ_Plane") -> WorkPlane:
        return cls(origin=(0.0, y, 0.0), normal=(0.0, -1.0, 0.0), x_dir=(1.0, 0.0, 0.0), name=name)

    @classmethod
    def yz(cls, x: float = 0.0, name: str = "YZ_Plane") -> WorkPlane:
        return cls(origin=(x, 0.0, 0.0), normal=(1.0, 0.0, 0.0), x_dir=(0.0, 1.0, 0.0), name=name)

    @classmethod
    def from_value(cls, val: Union[str, WorkPlane]) -> WorkPlane:
        if isinstance(val, WorkPlane):
            return val
        s = str(val).strip().upper()
        if "XZ" in s:
            return cls.xz()
        elif "YZ" in s:
            return cls.yz()
        return cls.xy()

    def to_world(self, uv_point: Union[Sequence[float], np.ndarray], z_offset: float = 0.0) -> np.ndarray:
        """Convert a 2D (u, v) sketch point into 3D world coordinates (x, y, z)."""
        uv = np.asarray(uv_point, dtype=np.float32)
        normal_off = float(z_offset) * self.normal
        if uv.ndim == 1:
            return self.origin + uv[0] * self.x_dir + uv[1] * self.y_dir + normal_off
        # Batch (N, 2)
        return (
            (self.origin + normal_off)[np.newaxis, :]
            + uv[:, 0:1] * self.x_dir[np.newaxis, :]
            + uv[:, 1:2] * self.y_dir[np.newaxis, :]
        )

    def to_3d(self, uv_point: Union[Sequence[float], np.ndarray], z_offset: float = 0.0) -> np.ndarray:
        """Alias for to_world."""
        return self.to_world(uv_point, z_offset=z_offset)

    def to_local(self, xyz_point: Union[Sequence[float], np.ndarray]) -> np.ndarray:
        """Project a 3D world coordinate point onto this plane as 2D (u, v)."""
        p = np.asarray(xyz_point, dtype=np.float32)
        d = p - self.origin
        if d.ndim == 1:
            return np.array([np.dot(d, self.x_dir), np.dot(d, self.y_dir)], dtype=np.float32)
        # Batch (N, 3)
        u = np.dot(d, self.x_dir)
        v = np.dot(d, self.y_dir)
        return np.stack([u, v], axis=-1).astype(np.float32)

    def to_2d(self, xyz_point: Union[Sequence[float], np.ndarray]) -> np.ndarray:
        """Alias for to_local."""
        return self.to_local(xyz_point)

    def get_transform_matrix(self) -> np.ndarray:
        """Return 4x4 matrix mapping local (u, v, w) to world (x, y, z)."""
        M = np.eye(4, dtype=np.float32)
        M[:3, 0] = self.x_dir
        M[:3, 1] = self.y_dir
        M[:3, 2] = self.normal
        M[:3, 3] = self.origin
        return M


class Sketch2D:
    """
    Parametric 2D Planar Sketch / Profile.
    Encapsulates Shapely Polygon/MultiPolygon geometry with boolean operations,
    offsetting, hole subtraction, and direct 3D extrusion/revolve/sweep dispatch.
    """

    def __init__(
        self,
        geometry: Optional[Union[sg.Polygon, sg.MultiPolygon]] = None,
        plane: Union[WorkPlane, str] = "XY",
    ):
        self.plane: WorkPlane = WorkPlane.from_value(plane)
        if geometry is None:
            self._geom: Union[sg.Polygon, sg.MultiPolygon] = sg.Polygon()
        elif isinstance(geometry, (sg.Polygon, sg.MultiPolygon)):
            self._geom = geometry
        else:
            raise TypeError(f"Expected shapely Polygon or MultiPolygon, got {type(geometry)}")

    @property
    def geometry(self) -> Union[sg.Polygon, sg.MultiPolygon]:
        return self._geom

    @property
    def polygon(self) -> sg.Polygon:
        """Returns the primary polygon (or largest if MultiPolygon)."""
        if isinstance(self._geom, sg.MultiPolygon):
            if not self._geom.geoms:
                return sg.Polygon()
            return max(self._geom.geoms, key=lambda p: p.area)
        return self._geom

    @property
    def polygons(self) -> List[sg.Polygon]:
        """List of all constituent polygons."""
        if isinstance(self._geom, sg.MultiPolygon):
            return list(self._geom.geoms)
        if isinstance(self._geom, sg.Polygon) and not self._geom.is_empty:
            return [self._geom]
        return []

    @property
    def is_empty(self) -> bool:
        return self._geom.is_empty

    @property
    def is_valid(self) -> bool:
        return self._geom.is_valid

    @property
    def area(self) -> float:
        return float(self._geom.area)

    @property
    def centroid(self) -> Tuple[float, float]:
        c = self._geom.centroid
        return (float(c.x), float(c.y))

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        """(min_u, min_v, max_u, max_v) bounding box."""
        b = self._geom.bounds
        return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))

    # ---------------- Factory Constructors ----------------

    @classmethod
    def circle(
        cls,
        radius: float,
        center: Tuple[float, float] = (0.0, 0.0),
        segments: int = 64,
        plane: Union[WorkPlane, str] = "XY",
    ) -> Sketch2D:
        """Create a circular sketch profile."""
        r = float(max(MIN_FEATURE_SIZE, radius))
        pt = sg.Point(center[0], center[1])
        # quad_segs = segments // 4 gives ~segments points around circle
        quad_segs = max(4, segments // 4)
        poly = pt.buffer(r, quad_segs=quad_segs)
        return cls(geometry=poly, plane=plane)

    @classmethod
    def rectangle(
        cls,
        width: float,
        height: float,
        center: Tuple[float, float] = (0.0, 0.0),
        centered: bool = True,
        plane: Union[WorkPlane, str] = "XY",
    ) -> Sketch2D:
        """Create a rectangular sketch profile."""
        w, h = float(max(MIN_FEATURE_SIZE, width)), float(max(MIN_FEATURE_SIZE, height))
        cx, cy = float(center[0]), float(center[1])
        if centered:
            minx, maxx = cx - w / 2.0, cx + w / 2.0
            miny, maxy = cy - h / 2.0, cy + h / 2.0
        else:
            minx, maxx = cx, cx + w
            miny, maxy = cy, cy + h
        poly = sg.box(minx, miny, maxx, maxy)
        return cls(geometry=poly, plane=plane)

    @classmethod
    def rounded_rectangle(
        cls,
        width: float,
        height: float,
        corner_radius: float,
        center: Tuple[float, float] = (0.0, 0.0),
        segments: int = 16,
        plane: Union[WorkPlane, str] = "XY",
    ) -> Sketch2D:
        """Create a rectangular profile with rounded corners."""
        w, h = float(max(MIN_FEATURE_SIZE, width)), float(max(MIN_FEATURE_SIZE, height))
        r = float(max(0.0, min(min(w, h) / 2.0 - MIN_FEATURE_SIZE, corner_radius)))
        if r <= GEOMETRIC_TOLERANCE:
            return cls.rectangle(width=w, height=h, center=center, centered=True, plane=plane)

        # Inset core rectangle by radius and buffer outward by radius
        core_w = w - 2.0 * r
        core_h = h - 2.0 * r
        core = cls.rectangle(width=core_w, height=core_h, center=center, centered=True, plane=plane)
        quad_segs = max(3, segments // 4)
        poly = core.geometry.buffer(r, quad_segs=quad_segs, join_style="round")
        return cls(geometry=poly, plane=plane)

    # Alias for convenience
    rounded_rect = rounded_rectangle

    @classmethod
    def slot(
        cls,
        length: float,
        width: Optional[float] = None,
        radius: Optional[float] = None,
        center: Tuple[float, float] = (0.0, 0.0),
        axis: str = "x",
        plane: Union[WorkPlane, str] = "XY",
    ) -> Sketch2D:
        """Create a standard engineering slot / pill shape with semicircular ends."""
        if width is None:
            if radius is not None:
                width = radius * 2.0
            else:
                width = 10.0
        l, w = float(max(MIN_FEATURE_SIZE, length)), float(max(MIN_FEATURE_SIZE, width))
        r = w / 2.0
        d = max(0.0, l - 2.0 * r)
        cx, cy = float(center[0]), float(center[1])

        if axis.lower() == "y":
            p1 = (cx, cy - d / 2.0)
            p2 = (cx, cy + d / 2.0)
        else:
            p1 = (cx - d / 2.0, cy)
            p2 = (cx + d / 2.0, cy)

        line = sg.LineString([p1, p2])
        poly = line.buffer(r, quad_segs=16, cap_style="round")
        return cls(geometry=poly, plane=plane)

    @classmethod
    def regular_polygon(
        cls,
        sides: int,
        radius: float,
        center: Tuple[float, float] = (0.0, 0.0),
        plane: Union[WorkPlane, str] = "XY",
    ) -> Sketch2D:
        """Create a regular N-gon (hexagon, triangle, pentagon, etc.)."""
        n = int(max(3, sides))
        r = float(max(MIN_FEATURE_SIZE, radius))
        cx, cy = float(center[0]), float(center[1])
        pts = [
            (cx + r * math.cos(2.0 * math.pi * i / n), cy + r * math.sin(2.0 * math.pi * i / n))
            for i in range(n)
        ]
        poly = sg.Polygon(pts)
        return cls(geometry=poly, plane=plane)

    @classmethod
    def from_points(
        cls,
        points: Sequence[Sequence[float]],
        holes: Optional[Sequence[Sequence[Sequence[float]]]] = None,
        plane: Union[WorkPlane, str] = "XY",
    ) -> Sketch2D:
        """Create an arbitrary 2D polygon with optional interior holes from point coordinates."""
        shell = [(float(p[0]), float(p[1])) for p in points]
        clean_holes = []
        if holes:
            for h in holes:
                clean_holes.append([(float(p[0]), float(p[1])) for p in h])
        poly = sg.Polygon(shell=shell, holes=clean_holes)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return cls(geometry=poly, plane=plane)

    # Alias for convenience
    polygon_profile = from_points

    # ---------------- Boolean & Geometric Operations ----------------

    def add_hole(self, hole: Union[Sketch2D, sg.Polygon]) -> Sketch2D:
        """Subtract a hole from this profile."""
        other_geom = hole.geometry if isinstance(hole, Sketch2D) else hole
        diff = self._geom.difference(other_geom)
        return Sketch2D(geometry=diff, plane=self.plane)

    def cut(self, other: Union[Sketch2D, sg.Polygon]) -> Sketch2D:
        """Boolean Difference / Cut: self - other."""
        return self.add_hole(other)

    def union(self, other: Union[Sketch2D, sg.Polygon]) -> Sketch2D:
        """Boolean Union: self + other."""
        other_geom = other.geometry if isinstance(other, Sketch2D) else other
        res = self._geom.union(other_geom)
        return Sketch2D(geometry=res, plane=self.plane)

    def intersect(self, other: Union[Sketch2D, sg.Polygon]) -> Sketch2D:
        """Boolean Intersection: self & other."""
        other_geom = other.geometry if isinstance(other, Sketch2D) else other
        res = self._geom.intersection(other_geom)
        return Sketch2D(geometry=res, plane=self.plane)

    difference = cut
    intersection = intersect

    def offset(self, distance: float, join_style: str = "round") -> Sketch2D:
        """Offset (buffer) profile outward (positive) or inward (negative)."""
        res = self._geom.buffer(float(distance), join_style=join_style)
        return Sketch2D(geometry=res, plane=self.plane)

    def translate(self, du: float, dv: float) -> Sketch2D:
        """Translate 2D sketch by (du, dv)."""
        res = sa.translate(self._geom, xoff=float(du), yoff=float(dv))
        return Sketch2D(geometry=res, plane=self.plane)

    def rotate(self, angle_deg: float, origin: Union[str, Tuple[float, float]] = "centroid") -> Sketch2D:
        """Rotate 2D sketch by angle in degrees."""
        res = sa.rotate(self._geom, angle=float(angle_deg), origin=origin)
        return Sketch2D(geometry=res, plane=self.plane)

    def scale(self, su: float, sv: Optional[float] = None, origin: str = "centroid") -> Sketch2D:
        """Scale 2D sketch."""
        sv_val = su if sv is None else sv
        res = sa.scale(self._geom, xfact=float(su), yfact=float(sv_val), origin=origin)
        return Sketch2D(geometry=res, plane=self.plane)

    def __add__(self, other: Union[Sketch2D, sg.Polygon]) -> Sketch2D:
        return self.union(other)

    def __sub__(self, other: Union[Sketch2D, sg.Polygon]) -> Sketch2D:
        return self.cut(other)

    def __and__(self, other: Union[Sketch2D, sg.Polygon]) -> Sketch2D:
        return self.intersect(other)

    # ---------------- 3D Procedural Dispatchers ----------------

    def extrude(
        self,
        height: float,
        taper_angle: float = 0.0,
        both_directions: bool = False,
        origin_mode: str = "ground",
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        name: Optional[str] = None,
    ) -> ExtrusionModel:
        """Extrude this 2D sketch into a 3D solid ExtrusionModel."""
        from .operations import ExtrusionModel
        return ExtrusionModel(
            sketch=self,
            height=height,
            taper_angle=taper_angle,
            both_directions=both_directions,
            origin_mode=origin_mode,
            color=color,
            name=name,
        )

    def revolve(
        self,
        axis: str = "Z",
        angle_deg: float = 360.0,
        sections: int = 64,
        origin_mode: str = "ground",
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        name: Optional[str] = None,
    ) -> RevolveModel:
        """Revolve this 2D sketch profile around an axis into a 3D solid RevolveModel."""
        from .operations import RevolveModel
        return RevolveModel(
            sketch=self,
            axis=axis,
            angle_deg=angle_deg,
            sections=sections,
            origin_mode=origin_mode,
            color=color,
            name=name,
        )

    def sweep(
        self,
        path: Any,
        origin_mode: str = "ground",
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        name: Optional[str] = None,
    ) -> SweepModel:
        """Sweep this 2D sketch profile along a 3D polyline path into a 3D SweepModel."""
        from .operations import SweepModel
        return SweepModel(
            sketch=self,
            path=path,
            origin_mode=origin_mode,
            color=color,
            name=name,
        )


__all__ = [
    "WorkPlane",
    "Sketch2D",
]
