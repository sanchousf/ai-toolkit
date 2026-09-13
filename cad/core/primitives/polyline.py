"""
Parametric 3D Polyline Object and Signed Distance Field (SDF) Module.
Generates a 3D tubular mesh around a 3D piecewise-linear core line using exact signed distance to segments,
supporting both procedural SDF meshing and analytical swept mesh generation.
"""

from __future__ import annotations
import math
from typing import Tuple, Optional, List, Union, Any, Sequence
import numpy as np

try:
    from ..geometry.object import MeshObject
    from ..geometry.enums import OriginMode
    from ..sdf.sdf_mesher import SDFMesher
    from ..modeling.remesh import MeshSimplifier
except ImportError:
    from core.geometry.object import MeshObject
    from core.geometry.enums import OriginMode
    from core.sdf.sdf_mesher import SDFMesher
    from core.modeling.remesh import MeshSimplifier


class PolylineModel(MeshObject):
    """
    Parametric 3D Polyline Object defined by a sequence of 3D control points (core line).
    Evaluates exact signed distance to the core line segments: SDF(p) = dist(p, core) - radius.
    Supports both procedural SDF meshing (with smooth spherical elbow joints) and
    high-speed analytical swept tube meshing.
    """

    def __init__(
        self,
        points: Union[Sequence[Sequence[float]], np.ndarray],
        radius: float = 2.0,
        thickness: Optional[float] = None,
        closed: bool = False,
        capped: Union[bool, str] = True,
        mesh_mode: str = "sdf",
        resolution: Union[int, Tuple[int, int, int]] = 32,
        radial_segments: int = 16,
        simplify: bool = True,
        origin_mode: Union[OriginMode, str] = OriginMode.CENTER,
        color: Tuple[int, int, int, int] = (64, 180, 240, 255),
        name: Optional[str] = None,
        user_data: Any = None,
    ):
        super().__init__(name=name or "Polyline", color=color, user_data=user_data)

        # Parse and sanitize input points
        pts = np.asarray(points, dtype=np.float32)
        if pts.ndim == 1:
            pts = pts.reshape(-1, 3)
        if pts.shape[-1] == 2:
            # Promote 2D points to 3D with z=0
            zeros = np.zeros((len(pts), 1), dtype=np.float32)
            pts = np.hstack([pts, zeros])
        if len(pts) < 2:
            raise ValueError("Polyline requires at least 2 points to define segments.")

        self._raw_points: np.ndarray = pts
        self._radius: float = float(max(0.01, (thickness / 2.0) if thickness is not None else radius))
        self._closed: bool = bool(closed)
        self._capped: Union[bool, str] = capped
        self._mesh_mode: str = "sdf" if str(mesh_mode).lower() == "sdf" else "sweep"
        self._resolution: Union[int, Tuple[int, int, int]] = resolution
        self._radial_segments: int = int(max(4, radial_segments))
        self._simplify: bool = bool(simplify)
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)

        # Transformed canonical points in local space according to origin_mode
        self._local_points: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._segments: List[Tuple[np.ndarray, np.ndarray]] = []
        self._segment_starts: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._segment_ends: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._segment_vecs: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._segment_lens_sq: np.ndarray = np.empty(0, dtype=np.float32)
        self._offset: np.ndarray = np.zeros(3, dtype=np.float32)

        self._update_geometry_cache()
        self.construct_mesh()

    # ---------------- Properties ----------------

    @property
    def points(self) -> np.ndarray:
        """Original raw polyline control points."""
        return self._raw_points.copy()

    @points.setter
    def points(self, pts: Union[Sequence[Sequence[float]], np.ndarray]) -> None:
        arr = np.asarray(pts, dtype=np.float32)
        if arr.shape[-1] == 2:
            arr = np.hstack([arr, np.zeros((len(arr), 1), dtype=np.float32)])
        if len(arr) < 2:
            raise ValueError("Polyline requires at least 2 points.")
        self._raw_points = arr
        self._update_geometry_cache()
        self.construct_mesh()

    @property
    def local_points(self) -> np.ndarray:
        """Core line control points in local canonical space."""
        return self._local_points.copy()

    @property
    def radius(self) -> float:
        return self._radius

    @radius.setter
    def radius(self, val: float) -> None:
        self._radius = float(max(0.01, val))
        self._update_geometry_cache()
        self.construct_mesh()

    @property
    def thickness(self) -> float:
        return self._radius * 2.0

    @thickness.setter
    def thickness(self, val: float) -> None:
        self.radius = float(val) / 2.0

    @property
    def closed(self) -> bool:
        return self._closed

    @closed.setter
    def closed(self, val: bool) -> None:
        self._closed = bool(val)
        self._update_geometry_cache()
        self.construct_mesh()

    @property
    def capped(self) -> Union[bool, str]:
        return self._capped

    @capped.setter
    def capped(self, val: Union[bool, str]) -> None:
        self._capped = val
        self.construct_mesh()

    @property
    def mesh_mode(self) -> str:
        return self._mesh_mode

    @mesh_mode.setter
    def mesh_mode(self, mode: str) -> None:
        self._mesh_mode = "sdf" if str(mode).lower() == "sdf" else "sweep"
        self.construct_mesh()

    @property
    def resolution(self) -> Union[int, Tuple[int, int, int]]:
        return self._resolution

    @resolution.setter
    def resolution(self, val: Union[int, Tuple[int, int, int]]) -> None:
        self._resolution = val
        if self._mesh_mode == "sdf":
            self.construct_mesh()

    @property
    def radial_segments(self) -> int:
        return self._radial_segments

    @radial_segments.setter
    def radial_segments(self, val: int) -> None:
        self._radial_segments = int(max(4, val))
        if self._mesh_mode == "sweep":
            self.construct_mesh()

    @property
    def origin_mode(self) -> OriginMode:
        return self._origin_mode

    @origin_mode.setter
    def origin_mode(self, val: Union[OriginMode, str]) -> None:
        self._origin_mode = OriginMode.from_value(val)
        self._update_geometry_cache()
        self.construct_mesh()

    @property
    def segment_count(self) -> int:
        """Total number of line segments forming the core line."""
        return len(self._segments)

    @property
    def total_length(self) -> float:
        """Total Euclidean arc length of the polyline core line."""
        if len(self._segment_vecs) == 0:
            return 0.0
        return float(np.sum(np.sqrt(self._segment_lens_sq)))

    def update_parameters(
        self,
        points: Optional[Union[Sequence[Sequence[float]], np.ndarray]] = None,
        radius: Optional[float] = None,
        thickness: Optional[float] = None,
        closed: Optional[bool] = None,
        capped: Optional[Union[bool, str]] = None,
        mesh_mode: Optional[str] = None,
        resolution: Optional[Union[int, Tuple[int, int, int]]] = None,
        radial_segments: Optional[int] = None,
        simplify: Optional[bool] = None,
        origin_mode: Optional[Union[OriginMode, str]] = None,
    ) -> None:
        """Atomically update polyline parameters and rebuild canonical geometry once."""
        if points is not None:
            arr = np.asarray(points, dtype=np.float32)
            if arr.shape[-1] == 2:
                arr = np.hstack([arr, np.zeros((len(arr), 1), dtype=np.float32)])
            if len(arr) >= 2:
                self._raw_points = arr
        if thickness is not None:
            self._radius = float(max(0.01, thickness / 2.0))
        elif radius is not None:
            self._radius = float(max(0.01, radius))
        if closed is not None:
            self._closed = bool(closed)
        if capped is not None:
            self._capped = capped
        if mesh_mode is not None:
            self._mesh_mode = "sdf" if str(mesh_mode).lower() == "sdf" else "sweep"
        if resolution is not None:
            self._resolution = resolution
        if radial_segments is not None:
            self._radial_segments = int(max(4, radial_segments))
        if simplify is not None:
            self._simplify = bool(simplify)
        if origin_mode is not None:
            self._origin_mode = OriginMode.from_value(origin_mode)

        self._update_geometry_cache()
        self.construct_mesh()

    # ---------------- Core Line Geometry Setup ----------------

    def _update_geometry_cache(self) -> None:
        """Compute local origin-adjusted coordinates and precalculate segment vectors."""
        pts = self._raw_points.copy()
        min_xyz = np.min(pts, axis=0)
        max_xyz = np.max(pts, axis=0)

        # Compute translation offset based on origin mode
        if self._origin_mode == OriginMode.CENTER:
            self._offset = (min_xyz + max_xyz) / 2.0
        elif self._origin_mode == OriginMode.GROUND:
            self._offset = np.array([
                (min_xyz[0] + max_xyz[0]) / 2.0,
                (min_xyz[1] + max_xyz[1]) / 2.0,
                min_xyz[2] - self._radius
            ], dtype=np.float32)
        else:
            self._offset = np.zeros(3, dtype=np.float32)

        self._local_points = (pts - self._offset).astype(np.float32)

        # Build segment pairs
        starts = []
        ends = []
        n = len(self._local_points)
        num_segs = n if self._closed else n - 1

        for i in range(num_segs):
            starts.append(self._local_points[i])
            ends.append(self._local_points[(i + 1) % n])

        self._segment_starts = np.array(starts, dtype=np.float32)
        self._segment_ends = np.array(ends, dtype=np.float32)
        self._segment_vecs = self._segment_ends - self._segment_starts
        self._segment_lens_sq = np.sum(self._segment_vecs**2, axis=-1)
        self._segments = list(zip(self._segment_starts, self._segment_ends))

    # ---------------- Signed Distance Function (SDF) ----------------

    def distance_to_core(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Evaluate exact Euclidean distance from query point(s) to the polyline core line segments.
        Supports single point (3,) or batch of points (..., 3).
        """
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts_flat = p.reshape(-1, 3)
        n_pts = len(pts_flat)

        if len(self._segment_starts) == 0:
            return 0.0 if is_single else np.zeros(n_pts, dtype=np.float32)

        # Vectorized segment distance evaluation
        min_dist_sq = np.full(n_pts, np.inf, dtype=np.float32)

        for i in range(len(self._segment_starts)):
            a = self._segment_starts[i]
            v = self._segment_vecs[i]
            l2 = max(float(self._segment_lens_sq[i]), 1e-12)

            w = pts_flat - a
            t = np.clip((w[:, 0] * v[0] + w[:, 1] * v[1] + w[:, 2] * v[2]) / l2, 0.0, 1.0)

            dx = w[:, 0] - t * v[0]
            dy = w[:, 1] - t * v[1]
            dz = w[:, 2] - t * v[2]
            d_sq = dx * dx + dy * dy + dz * dz
            min_dist_sq = np.minimum(min_dist_sq, d_sq)

        res = np.sqrt(min_dist_sq)
        return float(res[0]) if is_single else res.reshape(p.shape[:-1])

    def closest_point_on_core(self, point: np.ndarray) -> np.ndarray:
        """
        Evaluate the closest 3D coordinate on the polyline core line for given query point(s).
        """
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts_flat = p.reshape(-1, 3)
        n_pts = len(pts_flat)

        closest_pts = np.zeros_like(pts_flat)
        min_dist_sq = np.full(n_pts, np.inf, dtype=np.float32)

        for i in range(len(self._segment_starts)):
            a = self._segment_starts[i]
            v = self._segment_vecs[i]
            l2 = max(float(self._segment_lens_sq[i]), 1e-12)

            w = pts_flat - a
            t = np.clip((w[:, 0] * v[0] + w[:, 1] * v[1] + w[:, 2] * v[2]) / l2, 0.0, 1.0)

            cand = a + t[:, None] * v
            diff = pts_flat - cand
            d_sq = np.sum(diff * diff, axis=-1)

            closer_mask = d_sq < min_dist_sq
            min_dist_sq[closer_mask] = d_sq[closer_mask]
            closest_pts[closer_mask] = cand[closer_mask]

        return closest_pts[0] if is_single else closest_pts.reshape(p.shape)

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Exact canonical Signed Distance Function (SDF) of the 3D Polyline in local space:
        SDF(p) = distance_to_core(p) - radius (for round caps),
        or exact segment-union SDF with flat end disks (for flat caps).
        Points inside the solid tube have SDF < 0; points on surface have SDF = 0; points outside have SDF > 0.
        """
        is_flat = (not self._closed) and (str(self._capped).lower() in ("flat", "none", "false", "open"))
        if not is_flat or len(self._local_points) < 2:
            dist = self.distance_to_core(point)
            return dist - self._radius

        # Flat end caps: evaluate exact segment-union SDF with flat end disks.
        # This bounds end-cap planes locally to the terminal segments so that bending,
        # looping, or spiraling curves are never sliced by global half-spaces.
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts_flat = p.reshape(-1, 3)
        n_pts = len(pts_flat)
        n_segs = len(self._segment_starts)

        if n_segs == 0:
            return 0.0 if is_single else np.zeros(n_pts, dtype=np.float32)

        min_sdf = np.full(n_pts, np.inf, dtype=np.float32)
        r = self._radius

        for i in range(n_segs):
            a = self._segment_starts[i]
            v = self._segment_vecs[i]
            l2 = max(float(self._segment_lens_sq[i]), 1e-12)

            w = pts_flat - a
            cap_a = "flat" if i == 0 else "round"
            cap_b = "flat" if i == n_segs - 1 else "round"

            if cap_a == "round" and cap_b == "round":
                # Intermediate segment: standard capsule distance
                t = np.clip((w[:, 0] * v[0] + w[:, 1] * v[1] + w[:, 2] * v[2]) / l2, 0.0, 1.0)
                dx = w[:, 0] - t * v[0]
                dy = w[:, 1] - t * v[1]
                dz = w[:, 2] - t * v[2]
                seg_sdf = np.sqrt(dx * dx + dy * dy + dz * dz) - r
            else:
                # Terminal segment with one or two flat end-caps
                L = math.sqrt(l2)
                v_hat = v / L

                y = w[:, 0] * v_hat[0] + w[:, 1] * v_hat[1] + w[:, 2] * v_hat[2]
                dx_perp = w[:, 0] - y * v_hat[0]
                dy_perp = w[:, 1] - y * v_hat[1]
                dz_perp = w[:, 2] - y * v_hat[2]
                x = np.sqrt(dx_perp * dx_perp + dy_perp * dy_perp + dz_perp * dz_perp)

                dx = x - r
                seg_sdf = np.zeros(n_pts, dtype=np.float32)

                # Region 1: y < 0 (behind a)
                m1 = y < 0
                if np.any(m1):
                    if cap_a == "flat":
                        dx_pos = np.maximum(dx[m1], 0.0)
                        seg_sdf[m1] = np.sqrt(dx_pos * dx_pos + y[m1] * y[m1])
                    else:
                        seg_sdf[m1] = np.sqrt(x[m1] * x[m1] + y[m1] * y[m1]) - r

                # Region 2: 0 <= y <= L (along segment body)
                m2 = (y >= 0) & (y <= L)
                if np.any(m2):
                    val = dx[m2]
                    if cap_a == "flat":
                        val = np.maximum(val, -y[m2])
                    if cap_b == "flat":
                        val = np.maximum(val, y[m2] - L)
                    seg_sdf[m2] = val

                # Region 3: y > L (ahead of b)
                m3 = y > L
                if np.any(m3):
                    dy_b = y[m3] - L
                    if cap_b == "flat":
                        dx_pos = np.maximum(dx[m3], 0.0)
                        seg_sdf[m3] = np.sqrt(dx_pos * dx_pos + dy_b * dy_b)
                    else:
                        seg_sdf[m3] = np.sqrt(x[m3] * x[m3] + dy_b * dy_b) - r

            min_sdf = np.minimum(min_sdf, seg_sdf)

        return float(min_sdf[0]) if is_single else min_sdf.reshape(p.shape[:-1])

    def signed_distance_gradient_local(self, point: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """
        Outward unit gradient vector of the polyline SDF in local frame.
        Uses exact analytical normal for rounded caps, and central numerical gradient for flat caps.
        """
        is_flat = (not self._closed) and (str(self._capped).lower() in ("flat", "none", "false", "open"))
        if is_flat:
            return self.compute_numerical_gradient_local(point, eps=eps)

        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts_flat = p.reshape(-1, 3)

        closest = self.closest_point_on_core(pts_flat)
        diff = pts_flat - closest
        norms = np.linalg.norm(diff, axis=-1, keepdims=True)

        safe_norms = np.where(norms < 1e-6, 1.0, norms)
        grad = diff / safe_norms

        zero_mask = (norms < 1e-6).squeeze(-1)
        if np.any(zero_mask):
            grad[zero_mask] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        return grad[0] if is_single else grad.reshape(p.shape)

    # ---------------- Mesh Construction ----------------

    def construct_mesh(self) -> None:
        """Construct the 3D surface mesh using either SDF contouring or analytical tube sweeping."""
        if self._mesh_mode == "sdf":
            self._construct_mesh_sdf()
        else:
            self._construct_mesh_sweep()

    def _construct_mesh_sdf(self) -> None:
        """
        Generate watertight, manifold triangular mesh by evaluating signed distance to core line via SDFMesher.
        Produces smooth spherical elbow blends at corners and seamless rounded caps.
        """
        pad = self._radius * 2.5
        min_p = np.min(self._local_points, axis=0) - pad
        max_p = np.max(self._local_points, axis=0) + pad
        bbox = (min_p, max_p, max_p - min_p)

        mesher = SDFMesher(default_resolution=self._resolution)
        verts, faces, v_norm, f_norm = mesher.mesh(
            sdf_func=self.signed_distance_local,
            bounding_box=bbox,
            resolution=self._resolution,
            gradient_func=self.signed_distance_gradient_local
        )

        if self._simplify and MeshSimplifier is not None and len(verts) > 0 and len(faces) > 0:
            res_val = self._resolution if isinstance(self._resolution, int) else max(self._resolution)
            bbox_dim = float(np.max(bbox[2]))
            voxel_size = bbox_dim / max(1, res_val - 1)
            simplifier = MeshSimplifier(
                min_edge_length=max(0.2, voxel_size * 0.7),
                min_triangle_area=max(0.005, 0.1 * (voxel_size**2)),
                coplanar_angle_deg=2.5,
                coplanar_dist_tol=max(0.02, voxel_size * 0.2),
            )
            verts, faces = simplifier.simplify(verts, faces)

        self._vertices = np.ascontiguousarray(verts, dtype=np.float32)
        self._faces = np.ascontiguousarray(faces, dtype=np.int32)
        self._mesh_cached = True
        self.recompute_normals()

    def _construct_mesh_sweep(self) -> None:
        """
        Generate explicit analytical swept tubular mesh with circular cross-sections
        aligned along the core line using Rotation-Minimizing Frames (RMF).
        """
        pts = self._local_points
        n = len(pts)
        segs = self._radial_segments
        r = self._radius

        # 1. Tangent vectors
        tangents = np.zeros_like(pts)
        if self._closed:
            prev_p = np.roll(pts, 1, axis=0)
            next_p = np.roll(pts, -1, axis=0)
            tangents = next_p - prev_p
        else:
            tangents[0] = pts[1] - pts[0]
            tangents[-1] = pts[-1] - pts[-2]
            if n > 2:
                tangents[1:-1] = pts[2:] - pts[:-2]

        norms = np.linalg.norm(tangents, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        tangents /= norms

        # 2. Reference Frame at P0
        t0 = tangents[0]
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if abs(float(np.dot(t0, up))) > 0.9:
            up = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        r0 = np.cross(t0, up)
        r0 /= np.linalg.norm(r0)
        u0 = np.cross(r0, t0)

        # 3. Parallel Transport along Polyline
        frames = [(r0, u0)]
        for i in range(1, n):
            t_prev = tangents[i - 1]
            t_curr = tangents[i]
            r_prev, u_prev = frames[-1]

            axis = np.cross(t_prev, t_curr)
            axis_len = float(np.linalg.norm(axis))
            if axis_len > 1e-6:
                axis /= axis_len
                dot_val = np.clip(float(np.dot(t_prev, t_curr)), -1.0, 1.0)
                angle = math.acos(dot_val)
                # Rodrigues rotation
                def rot(v, ax, ang):
                    return v * math.cos(ang) + np.cross(ax, v) * math.sin(ang) + ax * float(np.dot(ax, v)) * (1.0 - math.cos(ang))
                r_curr = rot(r_prev, axis, angle)
                u_curr = rot(u_prev, axis, angle)
            else:
                r_curr, u_curr = r_prev, u_prev

            r_curr /= np.linalg.norm(r_curr)
            u_curr = np.cross(r_curr, t_curr)
            u_curr /= np.linalg.norm(u_curr)
            frames.append((r_curr, u_curr))

        # 4. Generate Circular Rings
        theta = np.linspace(0, 2.0 * math.pi, segs, endpoint=False, dtype=np.float32)
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        verts = []
        for i in range(n):
            p = pts[i]
            r_vec, u_vec = frames[i]
            for j in range(segs):
                pos = p + r * (cos_t[j] * r_vec + sin_t[j] * u_vec)
                verts.append(pos)

        faces = []
        n_rings = n if self._closed else n - 1
        for i in range(n_rings):
            i_next = (i + 1) % n
            r0_idx = i * segs
            r1_idx = i_next * segs
            for j in range(segs):
                j_next = (j + 1) % segs
                v0 = r0_idx + j
                v1 = r1_idx + j
                v2 = r1_idx + j_next
                v3 = r0_idx + j_next
                faces.append([v0, v1, v2])
                faces.append([v0, v2, v3])

        # 5. End Caps if Open Polyline
        if not self._closed and self._capped:
            is_flat = str(self._capped).lower() == "flat"
            if is_flat:
                # Flat disc cap at start
                c_start = len(verts)
                verts.append(pts[0])
                for j in range(segs):
                    j_next = (j + 1) % segs
                    faces.append([c_start, j, j_next])

                # Flat disc cap at end
                c_end = len(verts)
                verts.append(pts[-1])
                r_last = (n - 1) * segs
                for j in range(segs):
                    j_next = (j + 1) % segs
                    faces.append([c_end, r_last + j_next, r_last + j])
            else:
                # Rounded hemispherical caps (3 rings)
                cap_rings = 3
                r0_frame, u0_frame = frames[0]
                t0_dir = -tangents[0]

                # Start hemisphere
                prev_ring_idx = list(range(segs))
                for ri in range(1, cap_rings):
                    phi = (math.pi / 2.0) * (ri / cap_rings)
                    ring_r = r * math.cos(phi)
                    ring_h = r * math.sin(phi)
                    curr_ring_idx = []
                    for j in range(segs):
                        pos = pts[0] + ring_r * (cos_t[j] * r0_frame + sin_t[j] * u0_frame) + ring_h * t0_dir
                        curr_ring_idx.append(len(verts))
                        verts.append(pos)
                    for j in range(segs):
                        j_next = (j + 1) % segs
                        faces.append([prev_ring_idx[j], prev_ring_idx[j_next], curr_ring_idx[j_next]])
                        faces.append([prev_ring_idx[j], curr_ring_idx[j_next], curr_ring_idx[j]])
                    prev_ring_idx = curr_ring_idx

                # Tip of start hemisphere
                tip_start_idx = len(verts)
                verts.append(pts[0] + r * t0_dir)
                for j in range(segs):
                    j_next = (j + 1) % segs
                    faces.append([tip_start_idx, prev_ring_idx[j], prev_ring_idx[j_next]])

                # End hemisphere
                rn_frame, un_frame = frames[-1]
                tn_dir = tangents[-1]
                r_last_ring = list(range((n - 1) * segs, n * segs))
                prev_ring_idx = r_last_ring
                for ri in range(1, cap_rings):
                    phi = (math.pi / 2.0) * (ri / cap_rings)
                    ring_r = r * math.cos(phi)
                    ring_h = r * math.sin(phi)
                    curr_ring_idx = []
                    for j in range(segs):
                        pos = pts[-1] + ring_r * (cos_t[j] * rn_frame + sin_t[j] * un_frame) + ring_h * tn_dir
                        curr_ring_idx.append(len(verts))
                        verts.append(pos)
                    for j in range(segs):
                        j_next = (j + 1) % segs
                        faces.append([prev_ring_idx[j], curr_ring_idx[j_next], prev_ring_idx[j_next]])
                        faces.append([prev_ring_idx[j], curr_ring_idx[j], curr_ring_idx[j_next]])
                    prev_ring_idx = curr_ring_idx

                # Tip of end hemisphere
                tip_end_idx = len(verts)
                verts.append(pts[-1] + r * tn_dir)
                for j in range(segs):
                    j_next = (j + 1) % segs
                    faces.append([tip_end_idx, prev_ring_idx[j_next], prev_ring_idx[j]])

        self._vertices = np.ascontiguousarray(verts, dtype=np.float32)
        self._faces = np.ascontiguousarray(faces, dtype=np.int32)
        self._mesh_cached = True
        self.recompute_normals()


# Alias for consistent naming
PolylineObject = PolylineModel

__all__ = [
    "PolylineModel",
    "PolylineObject",
]
