"""
Core Spatial Subpackage.
Provides 3D raycasting, AABB slab tests, and spatial scene intersections.
"""

from .raycast import (
    ray_triangles_intersection,
    ray_aabb_intersection,
    collect_leaf_mesh_objects,
    raycast_scene_geometry,
    raycast_camera_plane,
)

__all__ = [
    "ray_triangles_intersection",
    "ray_aabb_intersection",
    "collect_leaf_mesh_objects",
    "raycast_scene_geometry",
    "raycast_camera_plane",
]

