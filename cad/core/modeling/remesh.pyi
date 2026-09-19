from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from ..geometry.enums import SimplifierBackend, DecimateMethod
from .remesh_custom import CustomMeshSimplifier, PlanarPolygon, point_in_polygon_2d

HAS_PYVISTA: bool

class MeshSimplifier:
    backend: SimplifierBackend
    target_reduction: float
    preserve_topology: bool
    feature_angle: float
    split_angle: float
    method: DecimateMethod
    def __init__(
        self,
        backend: Union[SimplifierBackend, str] = ...,
        target_reduction: float = ...,
        preserve_topology: bool = ...,
        feature_angle: float = ...,
        split_angle: float = ...,
        method: Union[DecimateMethod, str] = ...,
        coplanar_angle_deg: float = ...,
        distance_tolerance: float = ...,
        collinear_angle_deg: float = ...,
        min_edge_length: float = ...,
        min_triangle_area: float = ...,
        aspect_ratio_threshold: float = ...,
    ) -> None: ...
    def simplify(
        self,
        vertices: Union[Sequence[Sequence[float]], np.ndarray],
        faces: Union[Sequence[Sequence[int]], np.ndarray],
        target_reduction: Optional[float] = ...,
        min_edge_length: Optional[float] = ...,
        min_triangle_area: Optional[float] = ...,
        preserve_topology: Optional[bool] = ...,
        method: Optional[Union[DecimateMethod, str]] = ...,
        feature_angle: Optional[float] = ...,
        split_angle: Optional[float] = ...,
        verbose: bool = ...,
        progress: Optional[Any] = ...,
    ) -> Tuple[np.ndarray, np.ndarray]: ...
    @classmethod
    def simplify_mesh(
        cls,
        vertices: Union[Sequence[Sequence[float]], np.ndarray],
        faces: Union[Sequence[Sequence[int]], np.ndarray],
        target_reduction: float = ...,
        backend: Union[SimplifierBackend, str] = ...,
        preserve_topology: bool = ...,
        feature_angle: float = ...,
        split_angle: float = ...,
        method: Union[DecimateMethod, str] = ...,
        verbose: bool = ...,
        progress: Optional[Any] = ...,
    ) -> Tuple[np.ndarray, np.ndarray]: ...
    @staticmethod
    def clean_mesh(vertices: np.ndarray, faces: np.ndarray, tolerance: float = ...) -> Tuple[np.ndarray, np.ndarray]: ...

MeshRemesher = MeshSimplifier
RemeshHelper = MeshSimplifier

def simplify_mesh(
    vertices: Union[Sequence[Sequence[float]], np.ndarray],
    faces: Union[Sequence[Sequence[int]], np.ndarray],
    target_reduction: float = ...,
    backend: Union[SimplifierBackend, str] = ...,
    preserve_topology: bool = ...,
    feature_angle: float = ...,
    split_angle: float = ...,
    method: Union[DecimateMethod, str] = ...,
    verbose: bool = ...,
    progress: Optional[Any] = ...,
) -> Tuple[np.ndarray, np.ndarray]: ...

__all__: Sequence[str]

