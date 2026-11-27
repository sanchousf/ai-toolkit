"""
Cross-Section & Surface-to-Interior Centering Analysis Module.

Provides ``slice_center(mesh, point, normal)`` to slice a 3D mesh with a plane
passing through ``point``, isolate the closed cross-section contour nearest to
(or enclosing) ``point``, and return its interior centroid, bounding box, radius,
area, and signed distance / surface clearance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import trimesh
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import polygonize

from ..geometry.object import MeshObject


_AXIS_NORMALS: Dict[str, Tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0),
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}


def _parse_normal(normal: Union[str, Sequence[float], np.ndarray]) -> np.ndarray:
    """Parse a slice normal from an axis name ('X'/'Y'/'Z') or 3D vector into a unit float64 vector."""
    if isinstance(normal, str):
        key = normal.strip().lower()
        if key in _AXIS_NORMALS:
            return np.asarray(_AXIS_NORMALS[key], dtype=np.float64)
        parts = [p.strip() for p in key.replace(";", ",").split(",") if p.strip()]
        if len(parts) == 3:
            vec = np.array([float(p) for p in parts], dtype=np.float64)
        else:
            raise ValueError(f"Invalid slice normal specification: {normal!r}")
    else:
        vec = np.asarray(normal, dtype=np.float64).reshape(-1)
        if len(vec) != 3:
            raise ValueError(f"Slice normal must have 3 components, got {len(vec)}")

    norm = float(np.linalg.norm(vec))
    if norm < 1e-9:
        raise ValueError("Slice normal cannot be the zero vector.")
    return vec / norm


def _plane_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Construct an orthonormal (u, v) tangent basis for a plane with unit normal `normal`."""
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(normal, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = np.cross(normal, ref)
    u /= max(1e-12, float(np.linalg.norm(u)))
    v = np.cross(normal, u)
    v /= max(1e-12, float(np.linalg.norm(v)))
    return u, v


def _extract_trimesh(mesh: Union[MeshObject, trimesh.Trimesh]) -> trimesh.Trimesh:
    """Convert MeshObject / ObjectGroup / trimesh.Trimesh into a world-space trimesh.Trimesh."""
    if isinstance(mesh, trimesh.Trimesh):
        return mesh
    verts = mesh.get_vertices()
    faces = mesh.get_faces()
    if len(verts) == 0 or len(faces) == 0:
        return trimesh.Trimesh()
    return trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int32), process=False)


def _segments_to_polygons(segs_2d: np.ndarray, snap_decimals: int = 4) -> List[Polygon]:
    """Stitch 2D slice segments (M, 2, 2) into valid non-degenerate Shapely polygons."""
    lines: List[LineString] = []
    for seg in segs_2d:
        p0 = (round(float(seg[0, 0]), snap_decimals), round(float(seg[0, 1]), snap_decimals))
        p1 = (round(float(seg[1, 0]), snap_decimals), round(float(seg[1, 1]), snap_decimals))
        if p0 != p1:
            lines.append(LineString([p0, p1]))

    if not lines:
        return []

    polys = [p for p in polygonize(lines) if p.is_valid and p.area > 1e-4]
    if polys:
        return polys

    # Fallback for slightly open / non-watertight cross-sections: cluster connected endpoints and hull
    pts = segs_2d.reshape(-1, 2)
    if len(pts) >= 3:
        hull = MultiPoint(pts).convex_hull
        if isinstance(hull, Polygon) and hull.is_valid and hull.area > 1e-4:
            return [hull]
    return []


@dataclass
class SliceCenterResult:
    """Result of projecting a 3D surface or query point to the interior center of its mesh cross-section."""

    found: bool
    query_point: List[float]
    normal: List[float]
    centroid: List[float]
    bounds_min_mm: List[float]
    bounds_max_mm: List[float]
    extents_mm: List[float]
    area_mm2: float
    radius_mm: float
    distance_from_query_mm: float
    signed_distance_mm: Optional[float] = None
    is_inside: Optional[bool] = None
    surface_clearance_mm: Optional[float] = None
    loop_count: int = 0
    selected_loop_index: int = 0
    loops: List[Dict[str, Any]] = field(default_factory=list)
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "found": self.found,
            "query_point": list(self.query_point),
            "normal": list(self.normal),
            "centroid": list(self.centroid),
            "bounds_min_mm": list(self.bounds_min_mm),
            "bounds_max_mm": list(self.bounds_max_mm),
            "extents_mm": list(self.extents_mm),
            "area_mm2": self.area_mm2,
            "radius_mm": self.radius_mm,
            "distance_from_query_mm": self.distance_from_query_mm,
            "signed_distance_mm": self.signed_distance_mm,
            "is_inside": self.is_inside,
            "surface_clearance_mm": self.surface_clearance_mm,
            "loop_count": self.loop_count,
            "selected_loop_index": self.selected_loop_index,
            "loops": list(self.loops),
            "message": self.message,
        }

    def summary_text(self) -> str:
        if not self.found:
            return f"Slice center not found at {self.query_point} (normal={self.normal}): {self.message}"
        sd_str = (
            f"{self.signed_distance_mm:.3f} mm ({'inside' if self.is_inside else 'outside'})"
            if self.signed_distance_mm is not None
            else "n/a"
        )
        return "\n".join([
            "=== Slice Cross-Section Center ===",
            f"  * Query Point (mm)  : {self.query_point}",
            f"  * Plane Normal      : {self.normal}",
            f"  * Interior Centroid : {self.centroid}",
            f"  * Shift from Query  : {self.distance_from_query_mm:.3f} mm",
            f"  * Section Area/Rad  : {self.area_mm2:.2f} mm² (equiv. r={self.radius_mm:.2f} mm)",
            f"  * Bounds (mm)       : {self.bounds_min_mm} .. {self.bounds_max_mm}",
            f"  * Signed Distance   : {sd_str}",
            f"  * Contours on Slice : {self.loop_count} (selected #{self.selected_loop_index})",
        ])


def slice_center(
    mesh: Union[MeshObject, trimesh.Trimesh],
    point: Sequence[float],
    normal: Union[str, Sequence[float], np.ndarray] = (0.0, 0.0, 1.0),
    compute_signed_distance: bool = True,
) -> SliceCenterResult:
    """
    Slice ``mesh`` by the plane passing through ``point`` with normal ``normal`` and return
    the interior centroid, bounding box, radius, area, and signed distance of the closed
    cross-section contour enclosing (or closest to) ``point``.

    When a slice intersects multiple disjoint regions (such as five fingers or two legs at the
    same height), this selects the specific contour enclosing or nearest to ``point`` and also
    reports all detected contours in ``result.loops``.
    """
    origin = np.asarray(point, dtype=np.float64).reshape(-1)
    if len(origin) != 3:
        raise ValueError(f"Query point must have 3 coordinates, got {len(origin)}")
    n = _parse_normal(normal)
    u, v = _plane_basis(n)

    origin_list = [round(float(x), 4) for x in origin]
    normal_list = [round(float(x), 4) for x in n]

    tm = _extract_trimesh(mesh)
    if len(tm.vertices) == 0 or len(tm.faces) == 0:
        return SliceCenterResult(
            found=False,
            query_point=origin_list,
            normal=normal_list,
            centroid=origin_list,
            bounds_min_mm=origin_list,
            bounds_max_mm=origin_list,
            extents_mm=[0.0, 0.0, 0.0],
            area_mm2=0.0,
            radius_mm=0.0,
            distance_from_query_mm=0.0,
            message="Target mesh is empty.",
        )

    segs_3d = trimesh.intersections.mesh_plane(tm, plane_normal=n, plane_origin=origin)
    if segs_3d is None or len(segs_3d) == 0:
        return SliceCenterResult(
            found=False,
            query_point=origin_list,
            normal=normal_list,
            centroid=origin_list,
            bounds_min_mm=origin_list,
            bounds_max_mm=origin_list,
            extents_mm=[0.0, 0.0, 0.0],
            area_mm2=0.0,
            radius_mm=0.0,
            distance_from_query_mm=0.0,
            message="Slice plane did not intersect mesh geometry.",
        )

    rel = segs_3d - origin[None, None, :]
    segs_2d = np.stack([rel @ u, rel @ v], axis=-1)
    polys = _segments_to_polygons(segs_2d)

    if not polys:
        pts_3d = segs_3d.reshape(-1, 3)
        ctr = pts_3d.mean(axis=0)
        bmin = pts_3d.min(axis=0)
        bmax = pts_3d.max(axis=0)
        ext = bmax - bmin
        return SliceCenterResult(
            found=True,
            query_point=origin_list,
            normal=normal_list,
            centroid=[round(float(x), 4) for x in ctr],
            bounds_min_mm=[round(float(x), 4) for x in bmin],
            bounds_max_mm=[round(float(x), 4) for x in bmax],
            extents_mm=[round(float(x), 4) for x in ext],
            area_mm2=0.0,
            radius_mm=round(float(np.linalg.norm(ext) * 0.25), 4),
            distance_from_query_mm=round(float(np.linalg.norm(ctr - origin)), 4),
            loop_count=0,
            message="Open slice without closed polygons; returned raw intersection centroid.",
        )

    q2d = Point(0.0, 0.0)
    scored: List[Tuple[int, float, float, int, Polygon]] = []
    for idx, poly in enumerate(polys):
        contains = poly.contains(q2d) or poly.covers(q2d)
        dist = 0.0 if contains else float(poly.distance(q2d))
        # Prefer enclosing polygons (rank 0) over exterior polygons (rank 1),
        # breaking ties by proximity to query point and then smallest area (tightest contour).
        rank = 0 if contains else 1
        scored.append((rank, dist, float(poly.area), idx, poly))

    scored.sort(key=lambda item: (item[0], item[1], item[2]))

    loops_info: List[Dict[str, Any]] = []
    for loop_i, (_, dist_q, area_val, _, poly) in enumerate(scored):
        c2d = poly.centroid
        if not poly.covers(c2d):
            c2d = poly.representative_point()
        c3d = origin + float(c2d.x) * u + float(c2d.y) * v
        coords_2d = np.asarray(poly.exterior.coords, dtype=np.float64)
        coords_3d = origin[None, :] + coords_2d[:, 0:1] * u[None, :] + coords_2d[:, 1:2] * v[None, :]
        l_min = coords_3d.min(axis=0)
        l_max = coords_3d.max(axis=0)
        loops_info.append({
            "loop_index": loop_i,
            "centroid": [round(float(x), 4) for x in c3d],
            "area_mm2": round(float(area_val), 4),
            "radius_mm": round(math.sqrt(max(0.0, float(area_val)) / math.pi), 4),
            "distance_to_query_mm": round(float(dist_q), 4),
            "bounds_min_mm": [round(float(x), 4) for x in l_min],
            "bounds_max_mm": [round(float(x), 4) for x in l_max],
        })

    best_poly = scored[0][4]
    c2d = best_poly.centroid
    if not best_poly.covers(c2d):
        c2d = best_poly.representative_point()
    centroid_3d = origin + float(c2d.x) * u + float(c2d.y) * v

    best_coords_2d = np.asarray(best_poly.exterior.coords, dtype=np.float64)
    best_coords_3d = origin[None, :] + best_coords_2d[:, 0:1] * u[None, :] + best_coords_2d[:, 1:2] * v[None, :]
    bmin = best_coords_3d.min(axis=0)
    bmax = best_coords_3d.max(axis=0)
    ext = bmax - bmin
    area_mm2 = float(best_poly.area)
    radius_mm = math.sqrt(max(0.0, area_mm2) / math.pi)
    shift_mm = float(np.linalg.norm(centroid_3d - origin))

    signed_dist: Optional[float] = None
    is_inside: Optional[bool] = None
    clearance_mm: Optional[float] = None
    if compute_signed_distance:
        try:
            from ..sdf.mesh_sdf import TriangleMeshSDF

            sdf_eval = TriangleMeshSDF(
                np.asarray(tm.vertices, dtype=np.float32),
                np.asarray(tm.faces, dtype=np.int32),
            )
            sd_val = float(sdf_eval(centroid_3d.astype(np.float32)))
            signed_dist = round(sd_val, 4)
            is_inside = bool(sd_val < 0.0) if sdf_eval.is_watertight else True
            clearance_mm = round(abs(sd_val), 4)
        except Exception:
            pass

    return SliceCenterResult(
        found=True,
        query_point=origin_list,
        normal=normal_list,
        centroid=[round(float(x), 4) for x in centroid_3d],
        bounds_min_mm=[round(float(x), 4) for x in bmin],
        bounds_max_mm=[round(float(x), 4) for x in bmax],
        extents_mm=[round(float(x), 4) for x in ext],
        area_mm2=round(area_mm2, 4),
        radius_mm=round(radius_mm, 4),
        distance_from_query_mm=round(shift_mm, 4),
        signed_distance_mm=signed_dist,
        is_inside=is_inside,
        surface_clearance_mm=clearance_mm,
        loop_count=len(loops_info),
        selected_loop_index=0,
        loops=loops_info,
        message="ok",
    )


__all__ = [
    "SliceCenterResult",
    "slice_center",
]
