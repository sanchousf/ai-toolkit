from __future__ import annotations
from typing import Any, List, Optional, Sequence, Tuple, Union
import numpy as np
from ..geometry.object import MeshObject
from ..geometry.part import CADAssembly

def linear_pattern(
    source: MeshObject,
    count_x: int = ...,
    spacing_x: float = ...,
    count_y: int = ...,
    spacing_y: float = ...,
    direction_x: Sequence[float] = ...,
    direction_y: Sequence[float] = ...,
    count: Optional[int] = ...,
    spacing: Optional[float] = ...,
    direction: Optional[Sequence[float]] = ...,
    center_pattern: bool = ...,
    name: Optional[str] = ...,
) -> CADAssembly: ...

def circular_pattern(
    source: MeshObject,
    count: int = ...,
    radius: Optional[float] = ...,
    center: Sequence[float] = ...,
    axis: Union[str, Sequence[float]] = ...,
    total_angle: float = ...,
    start_angle_deg: float = ...,
    rotate_children: bool = ...,
    name: Optional[str] = ...,
) -> CADAssembly: ...

def mirror_object(
    source: MeshObject,
    plane: str = ...,
    point: Sequence[float] = ...,
    copy_object: bool = ...,
) -> MeshObject: ...

def align_objects(
    source: MeshObject,
    target: Union[MeshObject, Tuple[np.ndarray, np.ndarray]],
    align_x: str = ...,
    align_y: str = ...,
    align_z: str = ...,
    apply: bool = ...,
) -> np.ndarray: ...

