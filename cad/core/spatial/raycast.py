"""
3D Ray-Casting & Spatial Intersection Module for CAD & Interactive Viewports.
Provides vectorized Möller–Trumbore ray-triangle intersections, AABB slab tests,
hierarchical scene geometry ray-casting, and camera-parallel plane ray intersections.
"""

from __future__ import annotations
from typing import Optional, Tuple, List, Any, Dict
import numpy as np

from ..geometry.object import MeshObject
from ..geometry.object_group import ObjectGroup
from ..common.constants import GEOMETRIC_TOLERANCE



def raycast_surface_midpoint(
    model: Any,
    camera: Any,
    screen_x: float,
    screen_y: float,
    view_width: int,
    view_height: int,
    *,
    sample_radius_px: float = 5.0,
    clip_plane: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Optional[dict]:
    """
    Cast a multi-ray cluster around ``(screen_x, screen_y)`` through ``model``, detect the
    entry and exit surfaces of the struck body part (e.g. a finger, elbow, or shoulder),
    average the local entry/exit surface patches while rejecting background outliers, and
    return the interior volume midpoint.

    Returns ``None`` if no geometry is hit, else a dict with:
      ``midpoint``, ``entry``, ``exit``, ``thickness_mm``, ``sample_count``.
    """
    if model is None or camera is None:
        return None

    leaf_objects = collect_leaf_mesh_objects(model)
    if not leaf_objects:
        return None

    # Precompute world-space triangle arrays & AABBs once for all visible meshes
    mesh_entries: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for obj, parent_tf, _ in leaf_objects:
        if not getattr(obj, "visible", True):
            continue
        verts = obj.get_vertices(parent_tf)
        faces = obj.get_faces()
        if len(verts) == 0 or len(faces) == 0:
            continue
        v32 = np.asarray(verts, dtype=np.float32)
        f32 = np.asarray(faces, dtype=np.int32)
        mn = v32.min(axis=0)
        mx = v32.max(axis=0)
        mesh_entries.append((mn, mx, v32[f32[:, 0]], v32[f32[:, 1]], v32[f32[:, 2]]))

    if not mesh_entries:
        return None

    r_in = max(1.0, float(sample_radius_px) * 0.5)
    r_out = max(2.0, float(sample_radius_px))
    offsets = [
        (0.0, 0.0),
        (r_in, 0.0), (-r_in, 0.0), (0.0, r_in), (0.0, -r_in),
        (r_out, r_out), (-r_out, r_out), (r_out, -r_out), (-r_out, -r_out),
    ]

    pairs: List[Tuple[float, float, np.ndarray, np.ndarray]] = []
    singles: List[Tuple[float, np.ndarray]] = []

    for dx, dy in offsets:
        sx = float(screen_x) + dx
        sy = float(screen_y) + dy
        ray_origin, ray_dir = camera.screen_point_to_ray(
            sx, sy, view_width, view_height, origin_x=0.0, origin_y=0.0
        )
        ro = np.asarray(ray_origin, dtype=np.float32)
        rd = np.asarray(ray_dir, dtype=np.float32)

        all_ts: List[float] = []
        for mn, mx, v0, v1, v2 in mesh_entries:
            if not ray_aabb_intersection(ro, rd, mn, mx, padding=0.5):
                continue
            hit_t = ray_triangles_intersection(ro, rd, v0, v1, v2)
            valid = np.isfinite(hit_t)
            if not np.any(valid):
                continue
            ts = hit_t[valid]
            if clip_plane is not None:
                c_pt, c_n = clip_plane
                pts = ro[None, :] + ts[:, None] * rd[None, :]
                keep = np.einsum("ij,j->i", pts - c_pt[None, :], c_n) <= 1e-3
                ts = ts[keep]
            if len(ts) > 0:
                all_ts.extend(float(t) for t in ts)

        if not all_ts:
            continue
        all_ts.sort()
        # Deduplicate shared-edge double hits within 0.05 mm
        dedup: List[float] = [all_ts[0]]
        for t_val in all_ts[1:]:
            if t_val - dedup[-1] > 0.05:
                dedup.append(t_val)

        t0 = dedup[0]
        p0 = ro.astype(np.float64) + t0 * rd.astype(np.float64)
        if len(dedup) >= 2:
            t1 = dedup[1]
            p1 = ro.astype(np.float64) + t1 * rd.astype(np.float64)
            pairs.append((t0, t1 - t0, p0, p1))
        else:
            singles.append((t0, p0))

    if pairs:
        # Filter out grazing/background rays whose entry depth jumps far behind the front surface
        t0_vals = np.array([p[0] for p in pairs], dtype=np.float64)
        th_vals = np.array([p[1] for p in pairs], dtype=np.float64)
        t0_min = float(np.min(t0_vals))
        med_th = float(np.median(th_vals))
        depth_tol = max(3.0, 0.75 * med_th)
        inliers = [p for p in pairs if (p[0] - t0_min) <= depth_tol]
        if not inliers:
            inliers = pairs

        entries = np.array([p[2] for p in inliers], dtype=np.float64)
        exits = np.array([p[3] for p in inliers], dtype=np.float64)
        entry_ctr = np.median(entries, axis=0)
        exit_ctr = np.median(exits, axis=0)
        midpoint = 0.5 * (entry_ctr + exit_ctr)
        return {
            "midpoint": midpoint,
            "entry": entry_ctr,
            "exit": exit_ctr,
            "thickness_mm": float(np.linalg.norm(exit_ctr - entry_ctr)),
            "sample_count": len(inliers),
        }

    if singles:
        pts = np.array([s[1] for s in singles], dtype=np.float64)
        p_med = np.median(pts, axis=0)
        return {
            "midpoint": p_med,
            "entry": p_med,
            "exit": p_med,
            "thickness_mm": 0.0,
            "sample_count": len(singles),
        }

    return None


def ray_triangles_intersection(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray
) -> np.ndarray:
    """
    Vectorized Möller–Trumbore ray-triangle intersection algorithm for N triangles.
    
    Args:
        ray_origin: (3,) float32 world ray origin
        ray_dir: (3,) float32 world normalized ray direction
        v0: (N, 3) float32 first triangle vertices in world space
        v1: (N, 3) float32 second triangle vertices in world space
        v2: (N, 3) float32 third triangle vertices in world space
        
    Returns:
        hit_distances: (N,) float32 distance along ray, or inf if no intersection
    """
    N = len(v0)
    if N == 0:
        return np.empty(0, dtype=np.float32)

    e1 = v1 - v0
    e2 = v2 - v0
    pvec = np.cross(ray_dir, e2)
    det = np.einsum('ij,ij->i', e1, pvec)
    non_parallel = np.abs(det) > 1e-7

    inv_det = np.zeros(N, dtype=np.float32)
    inv_det[non_parallel] = 1.0 / det[non_parallel]

    tvec = ray_origin - v0
    u = np.einsum('ij,ij->i', tvec, pvec) * inv_det
    valid_u = non_parallel & (u >= -GEOMETRIC_TOLERANCE) & (u <= 1.0 + GEOMETRIC_TOLERANCE)

    qvec = np.cross(tvec, e1)
    v = (ray_dir[0] * qvec[:, 0] + ray_dir[1] * qvec[:, 1] + ray_dir[2] * qvec[:, 2]) * inv_det
    valid_uv = valid_u & (v >= -GEOMETRIC_TOLERANCE) & (u + v <= 1.0 + GEOMETRIC_TOLERANCE)

    t = np.einsum('ij,ij->i', e2, qvec) * inv_det
    valid_hit = valid_uv & (t > 1e-3)

    hit_t = np.full(N, np.inf, dtype=np.float32)
    hit_t[valid_hit] = t[valid_hit]
    return hit_t


def ray_aabb_intersection(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    min_xyz: np.ndarray,
    max_xyz: np.ndarray,
    padding: float = 1.0
) -> bool:
    """Fast slab test for ray-AABB intersection with slight padding."""
    inv_d = np.full_like(ray_dir, 1e8)
    valid = np.abs(ray_dir) > 1e-8
    inv_d[valid] = 1.0 / ray_dir[valid]
    t0 = ((min_xyz - padding) - ray_origin) * inv_d
    t1 = ((max_xyz + padding) - ray_origin) * inv_d
    tmin = np.minimum(t0, t1)
    tmax = np.maximum(t0, t1)
    t_enter = float(np.max(tmin))
    t_exit = float(np.min(tmax))
    return t_exit >= max(0.0, t_enter)


def ray_aabb_dist(
    ray_origin: np.ndarray,
    inv_dir: np.ndarray,
    min_xyz: np.ndarray,
    max_xyz: np.ndarray,
    padding: float = 0.5,
) -> float:
    """
    Robust slab test for a single AABB against a ray with precomputed inverse direction (1.0 / ray_dir).
    Returns entry distance t_enter (>= 0.0) if intersected, or inf if missed.
    """
    t0 = ((min_xyz - padding) - ray_origin) * inv_dir
    t1 = ((max_xyz + padding) - ray_origin) * inv_dir
    tmin = np.minimum(t0, t1)
    tmax = np.maximum(t0, t1)
    t_enter = max(0.0, float(np.max(tmin)))
    t_exit = float(np.min(tmax))
    if t_exit >= t_enter:
        return t_enter
    return float("inf")


def ray_aabbs_intersection(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    mins: np.ndarray,
    maxs: np.ndarray,
    padding: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized slab test across N bounding boxes in a single SIMD operation.

    Args:
        ray_origin: (3,) float32 world ray origin
        ray_dir: (3,) float32 world ray direction
        mins: (N, 3) float32 bounding box minimums
        maxs: (N, 3) float32 bounding box maximums
        padding: padding around bounding boxes

    Returns:
        (hit_mask, t_enter): boolean mask of hits (N,) and entry distances (N,)
    """
    N = len(mins)
    if N == 0:
        return np.empty(0, dtype=bool), np.empty(0, dtype=np.float32)
    safe_dir = np.where(np.abs(ray_dir) < 1e-8, np.sign(ray_dir + 1e-15) * 1e-8, ray_dir)
    inv_d = 1.0 / safe_dir
    t0 = ((mins - padding) - ray_origin) * inv_d
    t1 = ((maxs + padding) - ray_origin) * inv_d
    tmin = np.minimum(t0, t1)
    tmax = np.maximum(t0, t1)
    t_enter = np.maximum(0.0, np.max(tmin, axis=1))
    t_exit = np.min(tmax, axis=1)
    hit_mask = t_exit >= t_enter
    return hit_mask, t_enter


def collect_leaf_mesh_objects(
    node: MeshObject,
    parent_transform: Optional[np.ndarray] = None,
    parent_group: Optional[MeshObject] = None,
) -> List[Tuple[MeshObject, np.ndarray, Optional[MeshObject]]]:
    """
    Recursively collect all selectable MeshObjects with their cumulative parent transform matrix.
    Returns: list of (mesh_object, parent_transform_matrix, immediate_parent).
    """
    from ..geometry.transform import combine_transforms
    results = []

    if node is None or not getattr(node, "visible", True):
        return results

    has_children = isinstance(node, ObjectGroup) or (
        hasattr(node, "children") and len(getattr(node, "children", [])) > 0
    )

    is_sdf_group = hasattr(node, "_op")

    # If node is an SDFGroup or procedural leaf model, ensure its mesh is generated
    if (
        (not has_children or is_sdf_group)
        and hasattr(node, "construct_mesh")
        and (getattr(node, "_vertices", None) is None or len(getattr(node, "_vertices", [])) == 0)
    ):
        try:
            node.construct_mesh()
        except Exception:
            pass

    # Check if this node has its own distinct mesh geometry
    has_own_mesh = (
        getattr(node, "_vertices", None) is not None
        and len(node._vertices) > 0
        and getattr(node, "_faces", None) is not None
        and len(node._faces) > 0
    )

    if has_own_mesh:
        results.append((node, parent_transform, parent_group))
        # If node is an SDFGroup, its children are internal combination operands, not distinct leaf parts
        if is_sdf_group:
            return results

    # If node is a container group with children, recurse into children
    if isinstance(node, ObjectGroup) or hasattr(node, "children"):
        if hasattr(node, "get_child_transform"):
            child_parent_transform = node.get_child_transform(parent_transform)
        else:
            child_parent_transform = combine_transforms(parent_transform, node.transform_matrix)

        for child in getattr(node, "children", []):
            if child is None:
                continue
            results.extend(collect_leaf_mesh_objects(child, child_parent_transform, node))
    elif not has_own_mesh:
        results.append((node, parent_transform, parent_group))

    return results


class BVHNode:
    """Node in a Bounding Volume Hierarchy (BVH)."""
    __slots__ = ("min_xyz", "max_xyz", "left", "right", "indices")

    def __init__(
        self,
        min_xyz: np.ndarray,
        max_xyz: np.ndarray,
        left: Optional[BVHNode] = None,
        right: Optional[BVHNode] = None,
        indices: Optional[np.ndarray] = None,
    ):
        self.min_xyz = min_xyz
        self.max_xyz = max_xyz
        self.left = left
        self.right = right
        self.indices = indices

    @property
    def is_leaf(self) -> bool:
        return self.indices is not None


class BVHTree:
    """
    Bounding Volume Hierarchy spatial acceleration tree for 3D bounding boxes.
    Provides O(log N) hierarchical pruning, ray candidate traversal, and AABB range queries.
    """

    def __init__(
        self,
        root: Optional[BVHNode] = None,
        count: int = 0,
        mins: Optional[np.ndarray] = None,
        maxs: Optional[np.ndarray] = None,
    ):
        self.root = root
        self.count = count
        self.mins = mins
        self.maxs = maxs

    @classmethod
    def build(
        cls,
        mins: np.ndarray,
        maxs: np.ndarray,
        indices: Optional[np.ndarray] = None,
        max_leaf_size: int = 8,
    ) -> BVHTree:
        """
        Build a balanced BVH tree over N bounding boxes using spatial median splitting along the longest axis.
        """
        N = len(mins)
        if N == 0:
            return cls(root=None, count=0)
        if indices is None:
            indices = np.arange(N, dtype=np.int32)
        root = cls._build_node(indices, mins, maxs, max_leaf_size)
        return cls(root=root, count=N, mins=mins, maxs=maxs)

    @classmethod
    def _build_node(
        cls,
        indices: np.ndarray,
        mins: np.ndarray,
        maxs: np.ndarray,
        max_leaf_size: int,
    ) -> BVHNode:
        box_min = np.min(mins[indices], axis=0)
        box_max = np.max(maxs[indices], axis=0)
        if len(indices) <= max_leaf_size:
            return BVHNode(box_min, box_max, indices=indices)

        extent = box_max - box_min
        axis = int(np.argmax(extent))
        centers = 0.5 * (mins[indices, axis] + maxs[indices, axis])
        mid = float(np.median(centers))
        left_mask = centers <= mid
        if np.all(left_mask) or not np.any(left_mask):
            k = len(indices) // 2
            left_idx = indices[:k]
            right_idx = indices[k:]
        else:
            left_idx = indices[left_mask]
            right_idx = indices[~left_mask]

        left_node = cls._build_node(left_idx, mins, maxs, max_leaf_size)
        right_node = cls._build_node(right_idx, mins, maxs, max_leaf_size)
        return BVHNode(box_min, box_max, left=left_node, right=right_node)

    def query_aabb(self, query_min: np.ndarray, query_max: np.ndarray) -> List[int]:
        """Find all leaf box indices intersecting an AABB."""
        if self.root is None:
            return []
        hits: List[int] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            if np.any(node.min_xyz > query_max) or np.any(node.max_xyz < query_min):
                continue
            if node.indices is not None:
                if self.mins is not None and self.maxs is not None:
                    for idx in node.indices:
                        if not (np.any(self.mins[idx] > query_max) or np.any(self.maxs[idx] < query_min)):
                            hits.append(int(idx))
                else:
                    hits.extend(node.indices.tolist())
            else:
                if node.left is not None:
                    stack.append(node.left)
                if node.right is not None:
                    stack.append(node.right)
        return hits

    def raycast_candidates(
        self,
        ray_origin: np.ndarray,
        ray_dir: np.ndarray,
        max_t: float = 1e6,
        padding: float = 0.5,
    ) -> List[Tuple[float, int]]:
        """
        Traverse the BVH hierarchy and return all leaf box indices intersecting the ray,
        paired with entry distance: (t_enter, leaf_index).
        """
        if self.root is None:
            return []
        safe_dir = np.where(np.abs(ray_dir) < 1e-8, np.sign(ray_dir + 1e-15) * 1e-8, ray_dir)
        inv_dir = 1.0 / safe_dir
        hits: List[Tuple[float, int]] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            d = ray_aabb_dist(ray_origin, inv_dir, node.min_xyz, node.max_xyz, padding=padding)
            if d > max_t:
                continue
            if node.indices is not None:
                for idx in node.indices:
                    hits.append((d, int(idx)))
            else:
                d_l = (
                    ray_aabb_dist(ray_origin, inv_dir, node.left.min_xyz, node.left.max_xyz, padding=padding)
                    if node.left
                    else float("inf")
                )
                d_r = (
                    ray_aabb_dist(ray_origin, inv_dir, node.right.min_xyz, node.right.max_xyz, padding=padding)
                    if node.right
                    else float("inf")
                )
                if d_l < d_r:
                    if d_r <= max_t:
                        stack.append(node.right)
                    if d_l <= max_t:
                        stack.append(node.left)
                else:
                    if d_l <= max_t:
                        stack.append(node.left)
                    if d_r <= max_t:
                        stack.append(node.right)
        return hits


class SceneSpatialIndex:
    """
    Spatial acceleration index for hierarchical CAD models.
    Pre-computes world-space bounding boxes, constructs a Bounding Volume Hierarchy (BVH),
    pre-caches transformed triangle vertices, and provides sub-millisecond ray queries.
    """

    def __init__(
        self,
        model_id: int,
        structure_version: int,
        transform_version: int,
        leaf_entries: List[Tuple[MeshObject, np.ndarray, Optional[MeshObject], np.ndarray, np.ndarray, np.ndarray]],
        all_mins: np.ndarray,
        all_maxs: np.ndarray,
        bvh: BVHTree,
    ):
        self.model_id = model_id
        self.structure_version = structure_version
        self.transform_version = transform_version
        self.leaf_entries = leaf_entries
        self.all_mins = all_mins
        self.all_maxs = all_maxs
        self.bvh = bvh

    @property
    def leaf_count(self) -> int:
        return len(self.leaf_entries)

    def is_valid(self, model: Any) -> bool:
        """Check if this spatial index matches current scene structure and transform versions."""
        if model is None or id(model) != self.model_id:
            return False
        curr_struct = getattr(model, "structure_version", 0)
        curr_xform = getattr(model, "transform_version", 0)
        return self.structure_version == curr_struct and self.transform_version == curr_xform

    @classmethod
    def build(cls, model: Any) -> SceneSpatialIndex:
        """Construct a SceneSpatialIndex for a CAD model hierarchy."""
        leaves = collect_leaf_mesh_objects(model)
        leaf_entries = []
        mins_list = []
        maxs_list = []

        for child, M, parent_group in leaves:
            verts = child.get_vertices(M)
            faces = child.get_faces()
            if len(verts) == 0 or len(faces) == 0:
                continue
            min_xyz = np.min(verts, axis=0)
            max_xyz = np.max(verts, axis=0)
            v0 = verts[faces[:, 0]]
            v1 = verts[faces[:, 1]]
            v2 = verts[faces[:, 2]]
            mins_list.append(min_xyz)
            maxs_list.append(max_xyz)
            leaf_entries.append((child, M, parent_group, v0, v1, v2))

        if leaf_entries:
            all_mins = np.array(mins_list, dtype=np.float32)
            all_maxs = np.array(maxs_list, dtype=np.float32)
            bvh = BVHTree.build(all_mins, all_maxs, max_leaf_size=8)
        else:
            all_mins = np.empty((0, 3), dtype=np.float32)
            all_maxs = np.empty((0, 3), dtype=np.float32)
            bvh = BVHTree(root=None, count=0)

        struct_ver = getattr(model, "structure_version", 0)
        xform_ver = getattr(model, "transform_version", 0)
        return cls(
            model_id=id(model),
            structure_version=struct_ver,
            transform_version=xform_ver,
            leaf_entries=leaf_entries,
            all_mins=all_mins,
            all_maxs=all_maxs,
            bvh=bvh,
        )

    def raycast(
        self,
        ray_origin: np.ndarray,
        ray_dir: np.ndarray,
        min_t: float = 1e-3,
        max_t: float = 1e6,
        clip_plane: Optional[Tuple[np.ndarray, float]] = None,
        cap_triangles: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> Optional[Tuple[float, np.ndarray, MeshObject]]:
        """
        Accelerated raycast returning the closest intersected mesh object, or None.
        Accounts for live clipping planes (ignoring sliced-off triangles) and capping surfaces.
        """
        if len(self.leaf_entries) == 0 and (cap_triangles is None or len(cap_triangles[0]) == 0):
            return None

        best_t = max_t
        best_obj: Optional[MeshObject] = None

        # 1. Test Cross-Section Capping Surface first (if capping is enabled)
        if cap_triangles is not None and len(cap_triangles[0]) > 0:
            c_v0, c_v1, c_v2 = cap_triangles
            cap_hits = ray_triangles_intersection(ray_origin, ray_dir, c_v0, c_v1, c_v2)
            valid_cap = (cap_hits >= min_t) & (cap_hits < best_t)
            if np.any(valid_cap):
                m_cap = float(np.min(cap_hits[valid_cap]))
                if m_cap < best_t:
                    best_t = m_cap
                    cap_dummy = getattr(self, "_cap_dummy_obj", None)
                    if cap_dummy is None:
                        cap_dummy = MeshObject(name="Section_Cap")
                        self._cap_dummy_obj = cap_dummy
                    best_obj = cap_dummy

        # 2. Test Model Mesh Geometry
        if len(self.leaf_entries) > 0:
            hit_mask, t_enter = ray_aabbs_intersection(ray_origin, ray_dir, self.all_mins, self.all_maxs, padding=0.5)
            candidates = np.where(hit_mask & (t_enter <= max_t))[0]
            if len(candidates) > 0:
                order = candidates[np.argsort(t_enter[candidates])]

                if clip_plane is not None:
                    n_vec = np.asarray(clip_plane[0], dtype=np.float32)
                    d_val = float(clip_plane[1])
                    p_orig = float(np.dot(ray_origin, n_vec))
                    p_dir = float(np.dot(ray_dir, n_vec))
                else:
                    n_vec = None
                    d_val = 0.0
                    p_orig = 0.0
                    p_dir = 0.0

                for idx in order:
                    if t_enter[idx] >= best_t:
                        break
                    child, M, parent_group, v0, v1, v2 = self.leaf_entries[idx]
                    if len(v0) == 0:
                        continue
                    hits = ray_triangles_intersection(ray_origin, ray_dir, v0, v1, v2)
                    valid = (hits >= min_t) & (hits < best_t)
                    if clip_plane is not None:
                        # Reject points that are behind/sliced off by the clipping plane: n . p > d
                        valid = valid & ((p_orig + hits * p_dir) <= (d_val + 1e-4))

                    if np.any(valid):
                        m = float(np.min(hits[valid]))
                        if m < best_t:
                            best_t = m
                            best_obj = child

        if best_t < max_t and best_obj is not None:
            hit_pt = ray_origin + best_t * ray_dir
            return best_t, hit_pt.astype(np.float32), best_obj
        return None

    def pick_all(
        self,
        ray_origin: np.ndarray,
        ray_dir: np.ndarray,
        min_t: float = 1e-3,
        max_t: float = 1e6,
        clip_plane: Optional[Tuple[np.ndarray, float]] = None,
    ) -> List[Tuple[float, MeshObject, np.ndarray, Optional[MeshObject]]]:
        """
        Pick all objects intersected by a ray, sorted by ascending distance.
        Guarantees returned hit distances are finite (hit_distance < inf).
        Accounts for live clipping plane if specified.
        """
        if len(self.leaf_entries) == 0:
            return []

        hit_mask, t_enter = ray_aabbs_intersection(ray_origin, ray_dir, self.all_mins, self.all_maxs, padding=0.5)
        candidates = np.where(hit_mask & (t_enter <= max_t))[0]
        if len(candidates) == 0:
            return []

        if clip_plane is not None:
            n_vec = np.asarray(clip_plane[0], dtype=np.float32)
            d_val = float(clip_plane[1])
            p_orig = float(np.dot(ray_origin, n_vec))
            p_dir = float(np.dot(ray_dir, n_vec))
        else:
            n_vec = None
            d_val = 0.0
            p_orig = 0.0
            p_dir = 0.0

        hits: List[Tuple[float, MeshObject, np.ndarray, Optional[MeshObject]]] = []
        for idx in candidates:
            child, M, parent_group, v0, v1, v2 = self.leaf_entries[idx]
            if len(v0) == 0:
                continue
            tri_hits = ray_triangles_intersection(ray_origin, ray_dir, v0, v1, v2)
            valid = (tri_hits >= min_t) & (tri_hits <= max_t)
            if clip_plane is not None:
                valid = valid & ((p_orig + tri_hits * p_dir) <= (d_val + 1e-4))
            if np.any(valid):
                min_dist = float(np.min(tri_hits[valid]))
                if min_dist < float("inf"):
                    hits.append((min_dist, child, M, parent_group))

        hits.sort(key=lambda h: h[0])
        return hits

    def query_aabb(self, query_min: np.ndarray, query_max: np.ndarray) -> List[Tuple[MeshObject, np.ndarray, Optional[MeshObject]]]:
        """Find all leaf objects intersecting a query AABB using the BVH tree."""
        indices = self.bvh.query_aabb(query_min, query_max)
        return [(self.leaf_entries[i][0], self.leaf_entries[i][1], self.leaf_entries[i][2]) for i in indices]


def get_or_create_spatial_index(model: Optional[Any]) -> Optional[SceneSpatialIndex]:
    """Retrieve or build a cached SceneSpatialIndex for the given model hierarchy."""
    if model is None:
        return None
    cached = getattr(model, "_spatial_index", None)
    if isinstance(cached, SceneSpatialIndex) and cached.is_valid(model):
        return cached
    idx = SceneSpatialIndex.build(model)
    try:
        setattr(model, "_spatial_index", idx)
    except Exception:
        pass
    return idx


# Global cache for cross-section cap geometry: (model_id, target_id, normal_tuple, dist_val) -> (v0, v1, v2, verts, faces)
_CAP_GEOMETRY_CACHE: Dict[Tuple[int, int, Tuple[float, float, float], float], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def clear_cap_geometry_cache() -> None:
    """Clear all cached cross-section cap geometry."""
    _CAP_GEOMETRY_CACHE.clear()


def compute_section_cap_geometry(
    model: Any,
    clip_plane: Optional[Tuple[np.ndarray, float]],
    selected_object: Optional[Any] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Compute 3D triangulated cross-section cap geometry for a model cut by a clipping plane.
    
    Returns:
        (v0, v1, v2, cap_verts, cap_faces) or None if no cap geometry.
    """
    if model is None or clip_plane is None:
        return None

    try:
        n_vec = np.asarray(clip_plane[0], dtype=np.float32)
        n_len = float(np.linalg.norm(n_vec))
        if n_len < 1e-6:
            return None
        n_vec = n_vec / n_len
        d_val = float(clip_plane[1])

        cap_target = selected_object if (selected_object is not None and selected_object is not model) else model
        cache_key = (
            id(model),
            id(selected_object) if selected_object is not None else 0,
            (float(round(n_vec[0], 5)), float(round(n_vec[1], 5)), float(round(n_vec[2], 5))),
            float(round(d_val, 4))
        )
        if cache_key in _CAP_GEOMETRY_CACHE:
            return _CAP_GEOMETRY_CACHE[cache_key]

        from ..io.exporter import CADExporter
        from ..analysis.topology import resolve_planar_solid_polygons
        import trimesh

        origin = n_vec * d_val

        if hasattr(CADExporter, "_to_trimesh_leaves"):
            leaf_meshes = CADExporter._to_trimesh_leaves(cap_target)
        else:
            tm = CADExporter._to_trimesh(cap_target)
            leaf_meshes = [tm] if tm is not None and len(tm.vertices) > 0 else []

        if not leaf_meshes:
            return None

        all_v = []
        all_f = []
        v_off = 0
        for sub_tm in leaf_meshes:
            try:
                section = sub_tm.section(plane_normal=n_vec, plane_origin=origin)
                if section is None:
                    continue
                res = section.to_2D()
                slice_2d = res[0] if isinstance(res, tuple) else res
                to_3d = res[1] if isinstance(res, tuple) and len(res) > 1 else None
                if to_3d is None:
                    continue
                raw_closed = list(getattr(slice_2d, "polygons_closed", []))
                solid_polys = resolve_planar_solid_polygons(raw_closed)
                for p in solid_polys:
                    v2d, f2d = trimesh.creation.triangulate_polygon(p)
                    if len(v2d) == 0 or len(f2d) == 0:
                        continue
                    v3d = trimesh.transformations.transform_points(
                        np.column_stack([v2d, np.zeros(len(v2d), dtype=np.float32)]), to_3d
                    )
                    all_v.append(v3d)
                    all_f.append(f2d + v_off)
                    v_off += len(v3d)
            except Exception:
                continue

        if not all_v or not all_f:
            return None

        cap_verts = np.vstack(all_v).astype(np.float32)
        cap_faces = np.vstack(all_f).astype(np.int32)
        v0 = cap_verts[cap_faces[:, 0]]
        v1 = cap_verts[cap_faces[:, 1]]
        v2 = cap_verts[cap_faces[:, 2]]
        res = (v0, v1, v2, cap_verts, cap_faces)
        _CAP_GEOMETRY_CACHE[cache_key] = res
        return res
    except Exception:
        return None


def raycast_scene_geometry(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    model: Optional[Any],
    min_t: float = 1e-3,
    max_t: float = 1e6,
    clip_plane: Optional[Tuple[np.ndarray, float]] = None,
    cap_triangles: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Optional[Tuple[float, np.ndarray, MeshObject]]:
    """
    Raycast against all leaf mesh geometry in a model hierarchy using spatial acceleration.
    
    Args:
        ray_origin: (3,) float32 world ray origin
        ray_dir: (3,) float32 world normalized ray direction
        model: Root MeshObject or ObjectGroup
        min_t: Minimum valid hit distance along ray (avoids near-plane / behind-camera hits)
        max_t: Maximum valid hit distance along ray
        clip_plane: Optional (normal, offset) clipping plane. Points with n . p > offset are ignored.
        cap_triangles: Optional (v0, v1, v2) triangles representing cross-section cap surface.
        
    Returns:
        (hit_distance, hit_point_3d, hit_mesh_object) or None if no intersection
    """
    if model is None:
        return None

    index = get_or_create_spatial_index(model)
    if index is not None:
        return index.raycast(
            ray_origin,
            ray_dir,
            min_t=min_t,
            max_t=max_t,
            clip_plane=clip_plane,
            cap_triangles=cap_triangles,
        )
    return None


def raycast_camera_plane(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    camera: Any,
    ref_point: Optional[np.ndarray] = None,
    min_offset: float = 0.5
) -> np.ndarray:
    """
    Intersect a ray with a plane parallel to the camera view plane.
    
    Rules:
      1. The plane is parallel to the camera view plane (normal = camera.forward).
      2. If ref_point is given (e.g. the last point drawn in the current stroke),
         the plane passes through ref_point.
      3. If ref_point is None (e.g. the first point of a stroke), the plane passes
         through the camera's anchor (camera.target or camera.anchor).
      4. If the plane is behind the camera or too close to the near clipping plane,
         it is shifted forward to (near_clip + min_offset) in front of the camera.
         
    Args:
        ray_origin: (3,) float32 world ray origin
        ray_dir: (3,) float32 world normalized ray direction
        camera: Camera instance with .forward, .eye (or .position), .target (or .anchor), .near_clip
        ref_point: Optional 3D point the plane should pass through
        min_offset: Shift distance in front of near clipping plane (e.g. stroke line radius)
        
    Returns:
        (3,) float32 3D world intersection point
    """
    cam_eye = np.asarray(
        getattr(camera, "eye", getattr(camera, "position", np.zeros(3, dtype=np.float32))),
        dtype=np.float32
    )
    cam_forward = np.asarray(
        getattr(camera, "forward", np.array([0.0, 1.0, 0.0], dtype=np.float32)),
        dtype=np.float32
    )
    fwd_norm = np.linalg.norm(cam_forward)
    if fwd_norm > 1e-6:
        cam_forward = cam_forward / fwd_norm
    else:
        cam_forward = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    near_clip = float(getattr(camera, "near_clip", 1.0))
    min_dist_from_eye = max(0.1, near_clip + float(min_offset))

    if ref_point is None:
        # First point of stroke: plane goes through camera's anchor (rotation point)
        cam_anchor = getattr(camera, "target", getattr(camera, "anchor", None))
        if cam_anchor is not None:
            P_plane = np.asarray(cam_anchor, dtype=np.float32).copy()
        else:
            P_plane = cam_eye + max(50.0, min_dist_from_eye + 20.0) * cam_forward
    else:
        P_plane = np.asarray(ref_point, dtype=np.float32).copy()

    # Check if plane is behind the camera or inside the near clipping range
    dist_from_eye = float(np.dot(P_plane - cam_eye, cam_forward))
    if dist_from_eye < min_dist_from_eye:
        # Shift plane forward in front of near clipping plane
        P_plane = cam_eye + min_dist_from_eye * cam_forward

    # Intersect ray with camera-parallel plane: (P_plane - ray_origin) . cam_forward / (ray_dir . cam_forward)
    denom = float(np.dot(ray_dir, cam_forward))
    if abs(denom) > 1e-6:
        t = float(np.dot(P_plane - ray_origin, cam_forward)) / denom
        if t < near_clip:
            t = min_dist_from_eye
        hit = ray_origin + t * ray_dir
        return hit.astype(np.float32)

    return P_plane.astype(np.float32)
