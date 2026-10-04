from typing import Tuple, Optional, Sequence, Union
import numpy as np

def closest_points_on_triangles(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]: ...

def ray_mesh_intersections(
    ray_orig: np.ndarray,
    ray_dir: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> int: ...

class TriangleMeshSDF:
    vertices: np.ndarray
    faces: np.ndarray
    is_watertight: bool
    bbox_min: np.ndarray
    bbox_max: np.ndarray

    def __init__(
        self,
        vertices: Union[Sequence[Sequence[float]], np.ndarray],
        faces: Union[Sequence[Sequence[int]], np.ndarray],
        is_watertight: Optional[bool] = None,
    ) -> None: ...

    def distance_to_mesh(self, point: np.ndarray) -> float: ...
    def is_inside(self, point: np.ndarray) -> bool: ...
    def evaluate(self, point: Union[Sequence[float], np.ndarray]) -> Union[float, np.ndarray]: ...
    def __call__(self, point: Union[Sequence[float], np.ndarray]) -> Union[float, np.ndarray]: ...

def compute_mesh_sdf(
    vertices: Union[Sequence[Sequence[float]], np.ndarray],
    faces: Union[Sequence[Sequence[int]], np.ndarray],
    points: Union[Sequence[float], np.ndarray],
    is_watertight: Optional[bool] = None,
) -> Union[float, np.ndarray]: ...

__all__ = [
    "TriangleMeshSDF",
    "compute_mesh_sdf",
    "closest_points_on_triangles",
    "ray_mesh_intersections",
]
