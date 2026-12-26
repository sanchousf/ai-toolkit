"""
Core B-rep Topological & Geometric Entities (Point, Edge, Plane).
Backed by OpenCascade Technology (OCP) when available.
"""

from __future__ import annotations
from typing import Optional, Tuple, Sequence, Union, Any
import math
import numpy as np

try:
    import OCP  # noqa: F401
    from OCP.gp import gp_Pnt, gp_Dir, gp_Vec, gp_Ax2, gp_Ax3, gp_Pln, gp_Circ
    from OCP.TopoDS import TopoDS_Vertex, TopoDS_Edge, TopoDS_Face, TopoDS_Shape
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeVertex,
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
    )
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.GCPnts import GCPnts_QuasiUniformDeflection, GCPnts_UniformAbscissa
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import (
        GeomAbs_Line,
        GeomAbs_Circle,
        GeomAbs_Ellipse,
        GeomAbs_BSplineCurve,
        GeomAbs_BezierCurve,
        GeomAbs_Plane,
    )
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.TopExp import TopExp
    from OCP.TopAbs import TopAbs_VERTEX

    HAS_OCP = True
except ImportError:
    HAS_OCP = False
    gp_Pnt = Any  # type: ignore
    gp_Dir = Any  # type: ignore
    gp_Vec = Any  # type: ignore
    gp_Ax2 = Any  # type: ignore
    gp_Ax3 = Any  # type: ignore
    gp_Pln = Any  # type: ignore
    gp_Circ = Any  # type: ignore
    TopoDS_Vertex = Any  # type: ignore
    TopoDS_Edge = Any  # type: ignore
    TopoDS_Face = Any  # type: ignore
    TopoDS_Shape = Any  # type: ignore


def require_ocp() -> None:
    """Raise a clear ImportError if cadquery-ocp (OCP) is not installed."""
    if not HAS_OCP:
        raise ImportError(
            "OpenCascade B-rep support requires 'cadquery-ocp'. "
            "Install it with: pip install cadquery-ocp"
        )


def _to_vec3(p: Union[Sequence[float], np.ndarray, "BRepPoint"]) -> Tuple[float, float, float]:
    if isinstance(p, BRepPoint):
        return (p.x, p.y, p.z)
    arr = np.asarray(p, dtype=np.float64).reshape(3)
    return (float(arr[0]), float(arr[1]), float(arr[2]))


class BRepPoint:
    """
    B-rep 0D topological vertex / 3D point entity wrapping OCP TopoDS_Vertex and gp_Pnt.
    """

    def __init__(
        self,
        x: Union[float, Sequence[float], np.ndarray, "TopoDS_Vertex"] = 0.0,
        y: float = 0.0,
        z: float = 0.0,
    ):
        require_ocp()
        if isinstance(x, TopoDS_Vertex):
            self._vertex: TopoDS_Vertex = x
            pnt = BRep_Tool.Pnt_s(x)
            self._x = float(pnt.X())
            self._y = float(pnt.Y())
            self._z = float(pnt.Z())
        elif isinstance(x, gp_Pnt):
            self._x = float(x.X())
            self._y = float(x.Y())
            self._z = float(x.Z())
            self._vertex = BRepBuilderAPI_MakeVertex(x).Vertex()
        elif isinstance(x, (Sequence, np.ndarray)):
            arr = np.asarray(x, dtype=np.float64).reshape(3)
            self._x, self._y, self._z = float(arr[0]), float(arr[1]), float(arr[2])
            self._vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(self._x, self._y, self._z)).Vertex()
        else:
            self._x = float(x)
            self._y = float(y)
            self._z = float(z)
            self._vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(self._x, self._y, self._z)).Vertex()

    @property
    def x(self) -> float:
        return self._x

    @property
    def y(self) -> float:
        return self._y

    @property
    def z(self) -> float:
        return self._z

    @property
    def coords(self) -> np.ndarray:
        """Return (3,) float64 coordinate array."""
        return np.array([self._x, self._y, self._z], dtype=np.float64)

    @property
    def gp_pnt(self) -> "gp_Pnt":
        return gp_Pnt(self._x, self._y, self._z)

    @property
    def vertex(self) -> "TopoDS_Vertex":
        return self._vertex

    def distance_to(self, other: Union["BRepPoint", Sequence[float], np.ndarray]) -> float:
        """Euclidean distance to another BRepPoint or 3D coordinate."""
        ox, oy, oz = _to_vec3(other)
        return math.sqrt((self._x - ox) ** 2 + (self._y - oy) ** 2 + (self._z - oz) ** 2)

    def __repr__(self) -> str:
        return f"BRepPoint({self._x:.4f}, {self._y:.4f}, {self._z:.4f})"


class BRepEdge:
    """
    B-rep 1D topological edge entity wrapping OCP TopoDS_Edge.
    """

    def __init__(self, edge: "TopoDS_Edge"):
        require_ocp()
        if not isinstance(edge, TopoDS_Edge):
            raise TypeError(f"Expected TopoDS_Edge, got {type(edge).__name__}")
        self._edge: TopoDS_Edge = edge

    @classmethod
    def from_points(
        cls,
        start: Union[BRepPoint, Sequence[float], np.ndarray],
        end: Union[BRepPoint, Sequence[float], np.ndarray],
    ) -> "BRepEdge":
        """Create a straight line segment BRepEdge between two 3D points."""
        require_ocp()
        p1 = gp_Pnt(*_to_vec3(start))
        p2 = gp_Pnt(*_to_vec3(end))
        edge = BRepBuilderAPI_MakeEdge(p1, p2).Edge()
        return cls(edge)

    @classmethod
    def circle(
        cls,
        center: Union[BRepPoint, Sequence[float], np.ndarray] = (0.0, 0.0, 0.0),
        normal: Union[Sequence[float], np.ndarray] = (0.0, 0.0, 1.0),
        radius: float = 10.0,
    ) -> "BRepEdge":
        """Create a closed circular BRepEdge."""
        require_ocp()
        cx, cy, cz = _to_vec3(center)
        nx, ny, nz = _to_vec3(normal)
        ax2 = gp_Ax2(gp_Pnt(cx, cy, cz), gp_Dir(nx, ny, nz))
        circ = gp_Circ(ax2, float(radius))
        edge = BRepBuilderAPI_MakeEdge(circ).Edge()
        return cls(edge)

    @property
    def edge(self) -> "TopoDS_Edge":
        return self._edge

    @property
    def length(self) -> float:
        """Exact arc length of the edge."""
        props = GProp_GProps()
        BRepGProp.LinearProperties_s(self._edge, props)
        return float(props.Mass())

    @property
    def curve_type(self) -> str:
        """Human-readable curve type ('line', 'circle', 'ellipse', 'bspline', 'bezier', 'other')."""
        adaptor = BRepAdaptor_Curve(self._edge)
        ct = adaptor.GetType()
        mapping = {
            GeomAbs_Line: "line",
            GeomAbs_Circle: "circle",
            GeomAbs_Ellipse: "ellipse",
            GeomAbs_BSplineCurve: "bspline",
            GeomAbs_BezierCurve: "bezier",
        }
        return mapping.get(ct, "other")

    @property
    def start_point(self) -> BRepPoint:
        """Start vertex of the edge."""
        v_first = TopExp.FirstVertex_s(self._edge, True)
        return BRepPoint(v_first)

    @property
    def end_point(self) -> BRepPoint:
        """End vertex of the edge."""
        v_last = TopExp.LastVertex_s(self._edge, True)
        return BRepPoint(v_last)

    def discretize(
        self,
        num_points: Optional[int] = None,
        deflection: float = 0.1,
    ) -> np.ndarray:
        """
        Sample 3D points along the edge.
        If num_points is given, samples uniformly by arc length;
        otherwise uses curvature-adaptive quasi-uniform deflection.
        """
        adaptor = BRepAdaptor_Curve(self._edge)
        if num_points is not None and num_points >= 2:
            n_pts = int(num_points)
            algo = GCPnts_UniformAbscissa(adaptor, n_pts)
            if algo.IsDone() and algo.NbPoints() == n_pts:
                pts = []
                for i in range(1, algo.NbPoints() + 1):
                    p = adaptor.Value(algo.Parameter(i))
                    pts.append([p.X(), p.Y(), p.Z()])
                return np.asarray(pts, dtype=np.float64)

            # OCCT 8.0+ binds GCPnts_UniformAbscissa(C, float) ahead of (C, int),
            # so integer num_points can be interpreted as an abscissa step. Fall back
            # to exact arc-length sampling via GCPnts_AbscissaPoint (or uniform u).
            from OCP.GCPnts import GCPnts_AbscissaPoint

            u0 = adaptor.FirstParameter()
            u1 = adaptor.LastParameter()
            total_len = self.length
            pts = []
            for i in range(n_pts):
                if i == 0:
                    u = u0
                elif i == n_pts - 1:
                    u = u1
                else:
                    target_s = total_len * (i / (n_pts - 1))
                    ap = GCPnts_AbscissaPoint(adaptor, float(target_s), float(u0))
                    u = ap.Parameter() if ap.IsDone() else (u0 + (u1 - u0) * (i / (n_pts - 1)))
                p = adaptor.Value(u)
                pts.append([p.X(), p.Y(), p.Z()])
            return np.asarray(pts, dtype=np.float64)

        algo_def = GCPnts_QuasiUniformDeflection(adaptor, float(max(1e-5, deflection)))
        if algo_def.IsDone() and algo_def.NbPoints() > 0:
            pts = []
            for i in range(1, algo_def.NbPoints() + 1):
                p = algo_def.Value(i)
                pts.append([p.X(), p.Y(), p.Z()])
            return np.asarray(pts, dtype=np.float64)

        return np.vstack([self.start_point.coords, self.end_point.coords])

    def __repr__(self) -> str:
        return f"BRepEdge(type={self.curve_type}, length={self.length:.4f})"


class BRepPlane:
    """
    B-rep planar surface / bounded planar face entity wrapping OCP gp_Pln and optional TopoDS_Face.
    """

    def __init__(
        self,
        origin: Union[BRepPoint, Sequence[float], np.ndarray] = (0.0, 0.0, 0.0),
        normal: Union[Sequence[float], np.ndarray] = (0.0, 0.0, 1.0),
        x_dir: Optional[Union[Sequence[float], np.ndarray]] = None,
        face: Optional["TopoDS_Face"] = None,
        width: Optional[float] = None,
        height: Optional[float] = None,
    ):
        require_ocp()
        if face is not None:
            if not isinstance(face, TopoDS_Face):
                raise TypeError(f"Expected TopoDS_Face, got {type(face).__name__}")
            adaptor = BRepAdaptor_Surface(face)
            if adaptor.GetType() != GeomAbs_Plane:
                raise ValueError("Provided TopoDS_Face is not planar")
            pln = adaptor.Plane()
            self._pln: gp_Pln = pln
            self._face: Optional[TopoDS_Face] = face
        else:
            ox, oy, oz = _to_vec3(origin)
            nx, ny, nz = _to_vec3(normal)
            n_dir = gp_Dir(nx, ny, nz)
            if x_dir is not None:
                xx, xy, xz = _to_vec3(x_dir)
                ax3 = gp_Ax3(gp_Pnt(ox, oy, oz), n_dir, gp_Dir(xx, xy, xz))
            else:
                ax3 = gp_Ax3(gp_Pnt(ox, oy, oz), n_dir)
            self._pln = gp_Pln(ax3)
            if width is not None and height is not None:
                hw = float(width) * 0.5
                hh = float(height) * 0.5
                self._face = BRepBuilderAPI_MakeFace(self._pln, -hw, hw, -hh, hh).Face()
            else:
                self._face = None

    @classmethod
    def from_face(cls, face: "TopoDS_Face") -> "BRepPlane":
        """Construct BRepPlane from an existing planar TopoDS_Face."""
        return cls(face=face)

    @property
    def gp_pln(self) -> "gp_Pln":
        return self._pln

    @property
    def face(self) -> Optional["TopoDS_Face"]:
        return self._face

    @property
    def origin(self) -> np.ndarray:
        loc = self._pln.Location()
        return np.array([loc.X(), loc.Y(), loc.Z()], dtype=np.float64)

    @property
    def normal(self) -> np.ndarray:
        d = self._pln.Axis().Direction()
        return np.array([d.X(), d.Y(), d.Z()], dtype=np.float64)

    @property
    def x_dir(self) -> np.ndarray:
        d = self._pln.XAxis().Direction()
        return np.array([d.X(), d.Y(), d.Z()], dtype=np.float64)

    @property
    def y_dir(self) -> np.ndarray:
        d = self._pln.YAxis().Direction()
        return np.array([d.X(), d.Y(), d.Z()], dtype=np.float64)

    @property
    def area(self) -> float:
        """Surface area if bounded by a TopoDS_Face, else 0.0."""
        if self._face is None:
            return 0.0
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(self._face, props)
        return float(props.Mass())

    def to_face(self, width: float = 100.0, height: float = 100.0) -> "TopoDS_Face":
        """Return bounded TopoDS_Face (creating a centered rectangle of width x height if unbounded)."""
        if self._face is not None:
            return self._face
        hw = float(width) * 0.5
        hh = float(height) * 0.5
        return BRepBuilderAPI_MakeFace(self._pln, -hw, hw, -hh, hh).Face()

    def distance_to(self, point: Union[BRepPoint, Sequence[float], np.ndarray]) -> float:
        """Signed distance from a 3D point to the infinite plane."""
        px, py, pz = _to_vec3(point)
        p = np.array([px, py, pz], dtype=np.float64)
        return float(np.dot(p - self.origin, self.normal))

    def project_point(self, point: Union[BRepPoint, Sequence[float], np.ndarray]) -> BRepPoint:
        """Orthogonally project a 3D point onto this plane."""
        px, py, pz = _to_vec3(point)
        p = np.array([px, py, pz], dtype=np.float64)
        d = float(np.dot(p - self.origin, self.normal))
        proj = p - d * self.normal
        return BRepPoint(proj)

    def __repr__(self) -> str:
        o = self.origin
        n = self.normal
        return (
            f"BRepPlane(origin=({o[0]:.2f}, {o[1]:.2f}, {o[2]:.2f}), "
            f"normal=({n[0]:.2f}, {n[1]:.2f}, {n[2]:.2f}))"
        )
