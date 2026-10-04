"""
High-Performance Triangle Mesh Signed Distance Field (SDF) Evaluator.
Computes exact Euclidean minimum distance to arbitrary 3D triangular meshes.
For watertight meshes, determines inside/outside parity using robust ray-casting
and returns negative distance inside, positive distance outside.
For non-watertight meshes, returns unsigned minimum distance to triangles.
"""

from __future__ import annotations
import math
from typing import Tuple, Optional, List, Union, Sequence, Any
import numpy as np
from scipy.spatial import cKDTree

try:
    import trimesh
except ImportError:
    trimesh = None  # type: ignore

try:
    import manifold3d
except ImportError:
    manifold3d = None  # type: ignore


# Oblique unit direction vector for ray casting to prevent parallel plane / edge grazing
DEFAULT_RAY_DIRS = [
    np.array([0.571428, 0.714285, 0.408248], dtype=np.float32) / np.linalg.norm([0.571428, 0.714285, 0.408248]),
    np.array([-0.612372, 0.353553, 0.707106], dtype=np.float32) / np.linalg.norm([-0.612372, 0.353553, 0.707106]),
    np.array([0.333333, -0.666666, 0.666666], dtype=np.float32) / np.linalg.norm([0.333333, -0.666666, 0.666666]),
]


def closest_points_on_triangles(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute exact closest points and Euclidean distances from query point p
    to an array of triangles defined by vertices a, b, c.
    
    Based on Christer Ericson's Real-Time Collision Detection algorithm.
    
    Args:
        p: Query point of shape (3,).
        a: Array of triangle first vertices of shape (N, 3).
        b: Array of triangle second vertices of shape (N, 3).
        c: Array of triangle third vertices of shape (N, 3).
        
    Returns:
        Tuple of (closest_points, distances) where closest_points is (N, 3)
        and distances is (N,).
    """
    n = len(a)
    if n == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.float32)

    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.sum(ab * ap, axis=-1)
    d2 = np.sum(ac * ap, axis=-1)

    bp = p - b
    d3 = np.sum(ab * bp, axis=-1)
    d4 = np.sum(ac * bp, axis=-1)

    cp = p - c
    d5 = np.sum(ab * cp, axis=-1)
    d6 = np.sum(ac * cp, axis=-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    closest = np.zeros_like(a)

    # 1. Vertex A region
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    closest[m_a] = a[m_a]

    # 2. Vertex B region
    m_b = (d3 >= 0.0) & (d4 <= d3) & ~m_a
    closest[m_b] = b[m_b]

    # 3. Edge AB region
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0) & ~m_a & ~m_b
    if np.any(m_ab):
        denom_ab = d1[m_ab] - d3[m_ab]
        v_ab = np.where(denom_ab != 0, d1[m_ab] / denom_ab, 0.0)[:, None]
        closest[m_ab] = a[m_ab] + v_ab * ab[m_ab]

    # 4. Vertex C region
    m_c = (d6 >= 0.0) & (d5 <= d6) & ~m_a & ~m_b & ~m_ab
    closest[m_c] = c[m_c]

    # 5. Edge AC region
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0) & ~m_a & ~m_b & ~m_ab & ~m_c
    if np.any(m_ac):
        denom_ac = d2[m_ac] - d6[m_ac]
        w_ac = np.where(denom_ac != 0, d2[m_ac] / denom_ac, 0.0)[:, None]
        closest[m_ac] = a[m_ac] + w_ac * ac[m_ac]

    # 6. Edge BC region
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0) & ~m_a & ~m_b & ~m_ab & ~m_c & ~m_ac
    if np.any(m_bc):
        denom_bc = (d4[m_bc] - d3[m_bc]) + (d5[m_bc] - d6[m_bc])
        w_bc = np.where(denom_bc != 0, (d4[m_bc] - d3[m_bc]) / denom_bc, 0.0)[:, None]
        closest[m_bc] = b[m_bc] + w_bc * (c[m_bc] - b[m_bc])

    # 7. Interior Face region
    m_face = ~m_a & ~m_b & ~m_ab & ~m_c & ~m_ac & ~m_bc
    if np.any(m_face):
        denom = va[m_face] + vb[m_face] + vc[m_face]
        inv_denom = np.where(denom != 0, 1.0 / denom, 0.0)[:, None]
        v = vb[m_face][:, None] * inv_denom
        w = vc[m_face][:, None] * inv_denom
        closest[m_face] = a[m_face] + ab[m_face] * v + ac[m_face] * w

    diff = closest - p
    dists = np.linalg.norm(diff, axis=-1)
    return closest, dists


def ray_mesh_intersections(
    ray_orig: np.ndarray,
    ray_dir: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> int:
    """
    Vectorized Möller-Trumbore ray-triangle intersection count.
    Tests ray from ray_orig along ray_dir against all triangles (a, b, c).
    """
    if len(a) == 0:
        return 0
    e1 = b - a
    e2 = c - a
    pvec = np.cross(ray_dir, e2)
    det = np.sum(e1 * pvec, axis=-1)
    det_safe = np.where(np.abs(det) < 1e-8, 1e-8, det)
    inv_det = 1.0 / det_safe
    tvec = ray_orig - a
    u = np.sum(tvec * pvec, axis=-1) * inv_det
    qvec = np.cross(tvec, e1)
    v = np.sum(ray_dir * qvec, axis=-1) * inv_det
    t = np.sum(e2 * qvec, axis=-1) * inv_det

    hits = (
        (np.abs(det) >= 1e-8)
        & (u >= 0.0)
        & (u <= 1.0)
        & (v >= 0.0)
        & (u + v <= 1.0)
        & (t > 1e-5)
    )
    return int(np.count_nonzero(hits))


class TriangleMeshSDF:
    """
    Exact Signed Distance Field evaluator over 3D triangular meshes.
    
    Features:
      - Spatial acceleration using scipy.spatial.cKDTree on vertices and centroids.
      - Exact point-to-triangle distance (Ericson 7-region Voronoi classification).
      - Watertightness detection via manifold3d and trimesh.
      - Sign determination (negative inside, positive outside) for watertight meshes.
      - Unsigned distance fallback (positive minimum distance) for open meshes.
      - Vectorized evaluation supporting both single (3,) points and (M, 3) arrays.
    """

    def __init__(
        self,
        vertices: Union[Sequence[Sequence[float]], np.ndarray],
        faces: Union[Sequence[Sequence[int]], np.ndarray],
        is_watertight: Optional[bool] = None,
    ):
        self.vertices = np.asarray(vertices, dtype=np.float32)
        self.faces = np.asarray(faces, dtype=np.int32)

        self._valid: bool = len(self.vertices) > 0 and len(self.faces) > 0
        if not self._valid:
            self.is_watertight: bool = False
            self.max_tri_rad: float = 0.0
            self.bbox_min: np.ndarray = np.zeros(3, dtype=np.float32)
            self.bbox_max: np.ndarray = np.zeros(3, dtype=np.float32)
            self.v_tree: Optional[cKDTree] = None
            self.c_tree: Optional[cKDTree] = None
            self._manifold: Optional[Any] = None
            return

        # Precompute triangle vertices
        self.a = self.vertices[self.faces[:, 0]]
        self.b = self.vertices[self.faces[:, 1]]
        self.c = self.vertices[self.faces[:, 2]]

        # Centroids and circumradii
        self.centroids = (self.a + self.b + self.c) / 3.0
        r_a = np.linalg.norm(self.a - self.centroids, axis=1)
        r_b = np.linalg.norm(self.b - self.centroids, axis=1)
        r_c = np.linalg.norm(self.c - self.centroids, axis=1)
        tri_rads = np.maximum(r_a, np.maximum(r_b, r_c))
        self.max_tri_rad = float(np.max(tri_rads)) if len(tri_rads) > 0 else 0.0

        # Bounding box
        self.bbox_min = np.min(self.vertices, axis=0)
        self.bbox_max = np.max(self.vertices, axis=0)

        # Spatial trees
        self.v_tree = cKDTree(self.vertices)
        self.c_tree = cKDTree(self.centroids)

        # Watertightness detection and manifold3d setup
        self._manifold: Optional[Any] = None
        if is_watertight is not None:
            self.is_watertight = bool(is_watertight)
        else:
            self.is_watertight = self._detect_watertight()

        if self.is_watertight and manifold3d is not None and self._manifold is None:
            try:
                m_mesh = manifold3d.Mesh(
                    vert_properties=self.vertices,
                    tri_verts=self.faces.astype(np.uint32),
                )
                m = manifold3d.Manifold(m_mesh)
                if m.status() == manifold3d.Error.NoError and not m.is_empty():
                    self._manifold = m
            except Exception:
                self._manifold = None

    def _detect_watertight(self) -> bool:
        """Detect whether this mesh is a closed watertight 2-manifold."""
        if len(self.faces) < 4:
            return False

        # 1. Try trimesh is_watertight
        if trimesh is not None:
            try:
                tm = trimesh.Trimesh(vertices=self.vertices, faces=self.faces, process=False)
                if tm.is_watertight:
                    return True
            except Exception:
                pass

        # 2. Try manifold3d
        if manifold3d is not None:
            try:
                m_mesh = manifold3d.Mesh(
                    vert_properties=self.vertices,
                    tri_verts=self.faces.astype(np.uint32),
                )
                m = manifold3d.Manifold(m_mesh)
                if m.status() == manifold3d.Error.NoError and not m.is_empty():
                    self._manifold = m
                    return True
            except Exception:
                pass

        return False

    def distance_to_mesh(self, point: np.ndarray) -> float:
        """
        Compute minimum Euclidean distance from query point p to the triangle mesh.
        Prunes candidate triangles using cKDTree.
        """
        if not self._valid or self.v_tree is None or self.c_tree is None:
            return float("inf")

        p = np.asarray(point, dtype=np.float32).reshape(3)
        # Upper bound: distance to closest vertex on mesh
        d_upper, _ = self.v_tree.query(p)

        # Candidate triangles whose centroids could possibly be closer than d_upper
        search_radius = float(d_upper + self.max_tri_rad + 1e-4)
        cand_indices = self.c_tree.query_ball_point(p, r=search_radius)

        if not cand_indices:
            # Fallback to all triangles if precision issue
            cand_indices = np.arange(len(self.faces))
        else:
            cand_indices = np.asarray(cand_indices, dtype=np.int32)

        _, dists = closest_points_on_triangles(
            p,
            self.a[cand_indices],
            self.b[cand_indices],
            self.c[cand_indices],
        )
        return float(np.min(dists)) if len(dists) > 0 else float(d_upper)

    def is_inside(self, point: np.ndarray) -> bool:
        """
        Determine if query point is strictly inside the watertight volume.
        Returns False for non-watertight meshes or points outside bounding box.
        """
        if not self.is_watertight or not self._valid:
            return False

        p = np.asarray(point, dtype=np.float32).reshape(3)
        # Quick bounding box rejection
        eps = 1e-4
        if np.any(p < self.bbox_min - eps) or np.any(p > self.bbox_max + eps):
            return False

        # 1. Use manifold3d ray_cast if available
        if self._manifold is not None:
            try:
                diag = float(np.linalg.norm(self.bbox_max - self.bbox_min)) + 100.0
                far = p + diag * DEFAULT_RAY_DIRS[0]
                hits = self._manifold.ray_cast(p, far)
                return bool(len(hits) % 2 == 1)
            except Exception:
                pass

        # 2. Robust multi-ray Möller-Trumbore ray casting with majority vote
        votes = 0
        for ray_dir in DEFAULT_RAY_DIRS:
            hits = ray_mesh_intersections(p, ray_dir, self.a, self.b, self.c)
            if hits % 2 == 1:
                votes += 1
        return votes >= 2

    def evaluate(self, point: Union[Sequence[float], np.ndarray]) -> Union[float, np.ndarray]:
        """
        Evaluate signed distance field at given point or array of points.
        
        Args:
            point: 3D point (3,) or array of 3D points (M, 3).
            
        Returns:
            float if single point, or np.ndarray of shape (M,) float32.
        """
        if not self._valid:
            p_arr = np.asarray(point, dtype=np.float32)
            if p_arr.ndim > 1:
                return np.full(len(p_arr), float("inf"), dtype=np.float32)
            return float("inf")

        pts = np.asarray(point, dtype=np.float32)
        if pts.ndim == 1:
            p = pts.reshape(3)
            d_unsigned = self.distance_to_mesh(p)
            if self.is_watertight and self.is_inside(p):
                return -d_unsigned
            return d_unsigned
        else:
            pts_2d = pts.reshape(-1, 3)
            m = len(pts_2d)
            results = np.empty(m, dtype=np.float32)
            for i in range(m):
                p = pts_2d[i]
                d_unsigned = self.distance_to_mesh(p)
                if self.is_watertight and self.is_inside(p):
                    results[i] = -d_unsigned
                else:
                    results[i] = d_unsigned
            return results

    def __call__(self, point: Union[Sequence[float], np.ndarray]) -> Union[float, np.ndarray]:
        """Callable functor alias for evaluate(point)."""
        return self.evaluate(point)


def compute_mesh_sdf(
    vertices: Union[Sequence[Sequence[float]], np.ndarray],
    faces: Union[Sequence[Sequence[int]], np.ndarray],
    points: Union[Sequence[float], np.ndarray],
    is_watertight: Optional[bool] = None,
) -> Union[float, np.ndarray]:
    """
    Convenience function to compute mesh SDF for query points.
    
    Args:
        vertices: Mesh vertices (N, 3).
        faces: Mesh triangle faces (M, 3).
        points: Query point (3,) or array of query points (K, 3).
        is_watertight: Optional flag override.
        
    Returns:
        Signed distance (float or np.ndarray).
    """
    sdf_evaluator = TriangleMeshSDF(vertices, faces, is_watertight=is_watertight)
    return sdf_evaluator.evaluate(points)


__all__ = [
    "TriangleMeshSDF",
    "compute_mesh_sdf",
    "closest_points_on_triangles",
    "ray_mesh_intersections",
]
