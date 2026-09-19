from __future__ import annotations
from typing import Any, List, Optional, Tuple
import numpy as np
from ..geometry.object import MeshObject

def ray_triangles_intersection(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
) -> np.ndarray: ...

def ray_aabb_intersection(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    b_min: np.ndarray,
    b_max: np.ndarray,
) -> Tuple[bool, float]: ...

def collect_leaf_mesh_objects(
    root: MeshObject,
    parent_transform: Optional[np.ndarray] = ...,
) -> List[Tuple[MeshObject, np.ndarray]]: ...

def raycast_scene_geometry(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    root_object: Optional[MeshObject],
) -> Tuple[Optional[MeshObject], Optional[np.ndarray], float]: ...

def raycast_camera_plane(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    camera: Any,
    ref_point: Optional[np.ndarray] = ...,
    min_offset: float = ...,
) -> np.ndarray: ...

__all__ = [
    "ray_triangles_intersection",
    "ray_aabb_intersection",
    "collect_leaf_mesh_objects",
    "raycast_scene_geometry",
    "raycast_camera_plane",
]

