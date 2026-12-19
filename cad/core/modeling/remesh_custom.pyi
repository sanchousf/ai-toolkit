"""
Type stub for Custom Mesh Simplifier (remesh_custom.py).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Tuple, List, Dict, Set, Optional, Union, Sequence, Any, ClassMethod
import numpy as np
from ..geometry.object import MeshObject
from ..geometry.object_group import ObjectGroup
from ..common.progress import ProgressManager

@dataclass
class PlanarPolygon:
    vertices: np.ndarray
    vertex_indices: List[int]
    normal: np.ndarray
    plane_distance: float
    area: float
    is_convex: bool = ...
    holes: List[List[int]] = field(default_factory=list)

def point_in_polygon_2d(
    pt: Union[Tuple[float, float], Sequence[float], np.ndarray],
    poly: np.ndarray,
    strictly_inside: bool = ...,
    eps: float = ...,
) -> bool: ...

class MeshSimplifier:
    min_edge_length: float
    min_triangle_area: float
    min_triangle_height: float
    coplanar_angle_deg: float
    coplanar_dist_tol: float
    collinear_angle_deg: float
    planar_edge_length: float

    def __init__(
        self,
        min_edge_length: float = ...,
        min_triangle_area: float = ...,
        min_triangle_height: float = ...,
        coplanar_angle_deg: float = ...,
        coplanar_dist_tol: float = ...,
        collinear_angle_deg: float = ...,
        planar_edge_length: float = ...,
    ) -> None: ...

    def merge_flat_surfaces(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        angle_tol_deg: Optional[float] = ...,
        dist_tol: Optional[float] = ...,
        collinear_tol_deg: Optional[float] = ...,
        triangulate: bool = ...,
        verbose: bool = ...,
        progress: Optional[ProgressManager] = ...,
    ) -> Tuple[np.ndarray, np.ndarray]: ...

    def extract_planar_polygons(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        angle_tol_deg: Optional[float] = ...,
        dist_tol: Optional[float] = ...,
        collinear_tol_deg: Optional[float] = ...,
    ) -> List[PlanarPolygon]: ...

    def merge_small_edges(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        min_edge_length: Optional[float] = ...,
        planar_edge_length: Optional[float] = ...,
        max_iterations: int = ...,
        progress: Optional[ProgressManager] = ...,
    ) -> Tuple[np.ndarray, np.ndarray]: ...

    def merge_small_triangles(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        min_area: Optional[float] = ...,
        min_height: Optional[float] = ...,
        max_iterations: int = ...,
        progress: Optional[ProgressManager] = ...,
    ) -> Tuple[np.ndarray, np.ndarray]: ...

    def simplify(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        merge_surfaces: bool = ...,
        merge_edges: bool = ...,
        merge_triangles: bool = ...,
        min_edge_length: Optional[float] = ...,
        planar_edge_length: Optional[float] = ...,
        min_triangle_area: Optional[float] = ...,
        verbose: bool = ...,
        progress: Optional[ProgressManager] = ...,
    ) -> Tuple[np.ndarray, np.ndarray]: ...

    @classmethod
    def simplify_mesh(
        cls,
        vertices: np.ndarray,
        faces: np.ndarray,
        min_edge_length: float = ...,
        min_triangle_area: float = ...,
        min_triangle_height: float = ...,
        coplanar_angle_deg: float = ...,
        coplanar_dist_tol: float = ...,
        collinear_angle_deg: float = ...,
        planar_edge_length: float = ...,
        merge_surfaces: bool = ...,
        merge_edges: bool = ...,
        merge_triangles: bool = ...,
        progress: Optional[ProgressManager] = ...,
    ) -> Tuple[np.ndarray, np.ndarray]: ...

    def simplify_object(self, mesh_obj: MeshObject, inplace: bool = ...) -> MeshObject: ...
    def simplify_group(self, group: ObjectGroup, inplace: bool = ...) -> ObjectGroup: ...

    @staticmethod
    def clean_mesh(vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]: ...

