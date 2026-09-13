"""
3D Ray-Casting & Spatial Intersection Module for CAD & Interactive Viewports.
Provides vectorized Möller–Trumbore ray-triangle intersections, AABB slab tests,
hierarchical scene geometry ray-casting, and camera-parallel plane ray intersections.
"""

from __future__ import annotations
from typing import Optional, Tuple, List, Any
import numpy as np

try:
    from ..geometry.object import MeshObject, ObjectGroup
    from ..common.constants import GEOMETRIC_TOLERANCE
except ImportError:
    from core.geometry.object import MeshObject, ObjectGroup
    from core.common.constants import GEOMETRIC_TOLERANCE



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
        v0, v1, v2: (N, 3) float32 triangle vertices in world space
        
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


def collect_leaf_mesh_objects(
    node: MeshObject,
    parent_transform: Optional[np.ndarray] = None,
    parent_group: Optional[MeshObject] = None
) -> List[Tuple[MeshObject, np.ndarray, Optional[MeshObject]]]:
    """
    Recursively collect all selectable MeshObjects with their cumulative parent transform matrix.
    Returns: list of (mesh_object, parent_transform_matrix, immediate_parent).
    """
    try:
        from ..geometry.transform import combine_transforms
    except ImportError:
        from core.geometry.transform import combine_transforms
    results = []

    if node is None:
        return results

    # If node is an SDFGroup or procedural model, ensure its mesh is generated
    if hasattr(node, "construct_mesh") and (getattr(node, "_vertices", None) is None or not getattr(node, "_mesh_cached", False)):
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


def raycast_scene_geometry(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    model: Optional[Any],
    min_t: float = 1e-3,
    max_t: float = 1e6
) -> Optional[Tuple[float, np.ndarray, MeshObject]]:
    """
    Raycast against all leaf mesh geometry in a model hierarchy.
    
    Args:
        ray_origin: (3,) float32 world ray origin
        ray_dir: (3,) float32 world normalized ray direction
        model: Root MeshObject or ObjectGroup
        min_t: Minimum valid hit distance along ray (avoids near-plane / behind-camera hits)
        max_t: Maximum valid hit distance along ray
        
    Returns:
        (hit_distance, hit_point_3d, hit_mesh_object) or None if no intersection
    """
    if model is None:
        return None

    leaf_objects = collect_leaf_mesh_objects(model)
    if not leaf_objects:
        return None

    best_t: float = float("inf")
    best_obj: Optional[MeshObject] = None

    for child, M, _ in leaf_objects:
        verts = child.get_vertices(M)
        faces = child.get_faces()
        if len(verts) == 0 or len(faces) == 0:
            continue

        # Quick AABB bounding box rejection
        min_xyz = np.min(verts, axis=0)
        max_xyz = np.max(verts, axis=0)
        if not ray_aabb_intersection(ray_origin, ray_dir, min_xyz, max_xyz, padding=0.5):
            continue

        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]

        hit_distances = ray_triangles_intersection(ray_origin, ray_dir, v0, v1, v2)
        if len(hit_distances) == 0:
            continue

        valid = (hit_distances >= min_t) & (hit_distances <= max_t)
        if np.any(valid):
            min_dist = float(np.min(hit_distances[valid]))
            if min_dist < best_t:
                best_t = min_dist
                best_obj = child

    if best_t < float("inf") and best_obj is not None:
        hit_pt = ray_origin + best_t * ray_dir
        return best_t, hit_pt.astype(np.float32), best_obj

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
