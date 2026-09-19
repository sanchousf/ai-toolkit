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
    min_xyz: np.ndarray,
    max_xyz: np.ndarray,
    padding: float = ...,
) -> bool: ...

def ray_aabb_dist(
    ray_origin: np.ndarray,
    inv_dir: np.ndarray,
    min_xyz: np.ndarray,
    max_xyz: np.ndarray,
    padding: float = ...,
) -> float: ...

def ray_aabbs_intersection(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    mins: np.ndarray,
    maxs: np.ndarray,
    padding: float = ...,
) -> Tuple[np.ndarray, np.ndarray]: ...

class BVHNode:
    min_xyz: np.ndarray
    max_xyz: np.ndarray
    left: Optional[BVHNode]
    right: Optional[BVHNode]
    indices: Optional[np.ndarray]
    def __init__(
        self,
        min_xyz: np.ndarray,
        max_xyz: np.ndarray,
        left: Optional[BVHNode] = ...,
        right: Optional[BVHNode] = ...,
        indices: Optional[np.ndarray] = ...,
    ) -> None: ...
    @property
    def is_leaf(self) -> bool: ...

class BVHTree:
    root: Optional[BVHNode]
    count: int
    def __init__(self, root: Optional[BVHNode] = ..., count: int = ...) -> None: ...
    @classmethod
    def build(
        cls,
        mins: np.ndarray,
        maxs: np.ndarray,
        indices: Optional[np.ndarray] = ...,
        max_leaf_size: int = ...,
    ) -> BVHTree: ...
    def query_aabb(self, query_min: np.ndarray, query_max: np.ndarray) -> List[int]: ...
    def raycast_candidates(
        self,
        ray_origin: np.ndarray,
        ray_dir: np.ndarray,
        max_t: float = ...,
        padding: float = ...,
    ) -> List[Tuple[float, int]]: ...

class SceneSpatialIndex:
    model_id: int
    structure_version: int
    transform_version: int
    leaf_entries: List[Tuple[MeshObject, np.ndarray, Optional[MeshObject], np.ndarray, np.ndarray, np.ndarray]]
    all_mins: np.ndarray
    all_maxs: np.ndarray
    bvh: BVHTree
    def __init__(
        self,
        model_id: int,
        structure_version: int,
        transform_version: int,
        leaf_entries: List[Tuple[MeshObject, np.ndarray, Optional[MeshObject], np.ndarray, np.ndarray, np.ndarray]],
        all_mins: np.ndarray,
        all_maxs: np.ndarray,
        bvh: BVHTree,
    ) -> None: ...
    @property
    def leaf_count(self) -> int: ...
    def is_valid(self, model: Any) -> bool: ...
    @classmethod
    def build(cls, model: Any) -> SceneSpatialIndex: ...
    def raycast(
        self,
        ray_origin: np.ndarray,
        ray_dir: np.ndarray,
        min_t: float = ...,
        max_t: float = ...,
    ) -> Optional[Tuple[float, np.ndarray, MeshObject]]: ...
    def pick_all(
        self,
        ray_origin: np.ndarray,
        ray_dir: np.ndarray,
        min_t: float = ...,
        max_t: float = ...,
    ) -> List[Tuple[float, MeshObject, np.ndarray, Optional[MeshObject]]]: ...
    def query_aabb(
        self, query_min: np.ndarray, query_max: np.ndarray
    ) -> List[Tuple[MeshObject, np.ndarray, Optional[MeshObject]]]: ...

def get_or_create_spatial_index(model: Optional[Any]) -> Optional[SceneSpatialIndex]: ...

def collect_leaf_mesh_objects(
    node: MeshObject,
    parent_transform: Optional[np.ndarray] = ...,
    parent_group: Optional[MeshObject] = ...,
) -> List[Tuple[MeshObject, np.ndarray, Optional[MeshObject]]]: ...

def raycast_scene_geometry(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    model: Optional[Any],
    min_t: float = ...,
    max_t: float = ...,
) -> Optional[Tuple[float, np.ndarray, MeshObject]]: ...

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
    "ray_aabb_dist",
    "ray_aabbs_intersection",
    "BVHNode",
    "BVHTree",
    "SceneSpatialIndex",
    "get_or_create_spatial_index",
    "collect_leaf_mesh_objects",
    "raycast_scene_geometry",
    "raycast_camera_plane",
]
