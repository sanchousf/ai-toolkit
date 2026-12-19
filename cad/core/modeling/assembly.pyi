from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from ..geometry.object import MeshObject
from ..geometry.object_group import ObjectGroup

class AssemblyMate(ABC):
    name: str
    part_a: MeshObject
    part_b: MeshObject
    offset: float
    enabled: bool
    def __init__(
        self,
        name: str,
        part_a: MeshObject,
        part_b: MeshObject,
        offset: float = ...,
    ) -> None: ...
    @property
    def mate_type(self) -> str: ...
    @abstractmethod
    def solve_relative_transform(self) -> Tuple[np.ndarray, np.ndarray]: ...
    def to_dict(self) -> Dict[str, Any]: ...

class CoincidentMate(AssemblyMate):
    point_a: np.ndarray
    point_b: np.ndarray
    normal_a: np.ndarray
    normal_b: np.ndarray
    flipped: bool
    def __init__(
        self,
        name: str = ...,
        part_a: Optional[MeshObject] = ...,
        part_b: Optional[MeshObject] = ...,
        point_a: Sequence[float] = ...,
        point_b: Sequence[float] = ...,
        normal_a: Sequence[float] = ...,
        normal_b: Sequence[float] = ...,
        flipped: bool = ...,
        offset: float = ...,
    ) -> None: ...
    def solve_relative_transform(self) -> Tuple[np.ndarray, np.ndarray]: ...

class ConcentricMate(AssemblyMate):
    axis_point_a: np.ndarray
    axis_point_b: np.ndarray
    axis_dir_a: np.ndarray
    axis_dir_b: np.ndarray
    lock_rotation: bool
    def __init__(
        self,
        name: str = ...,
        part_a: Optional[MeshObject] = ...,
        part_b: Optional[MeshObject] = ...,
        axis_point_a: Sequence[float] = ...,
        axis_point_b: Sequence[float] = ...,
        axis_dir_a: Sequence[float] = ...,
        axis_dir_b: Sequence[float] = ...,
        lock_rotation: bool = ...,
        offset: float = ...,
    ) -> None: ...
    def solve_relative_transform(self) -> Tuple[np.ndarray, np.ndarray]: ...

class ParallelMate(AssemblyMate):
    dir_a: np.ndarray
    dir_b: np.ndarray
    def __init__(
        self,
        name: str = ...,
        part_a: Optional[MeshObject] = ...,
        part_b: Optional[MeshObject] = ...,
        dir_a: Sequence[float] = ...,
        dir_b: Sequence[float] = ...,
    ) -> None: ...
    def solve_relative_transform(self) -> Tuple[np.ndarray, np.ndarray]: ...

class DistanceMate(AssemblyMate):
    point_a: np.ndarray
    point_b: np.ndarray
    axis: Optional[np.ndarray]
    def __init__(
        self,
        name: str = ...,
        part_a: Optional[MeshObject] = ...,
        part_b: Optional[MeshObject] = ...,
        point_a: Sequence[float] = ...,
        point_b: Sequence[float] = ...,
        distance: float = ...,
        axis: Optional[Sequence[float]] = ...,
    ) -> None: ...
    def solve_relative_transform(self) -> Tuple[np.ndarray, np.ndarray]: ...

class Assembly(ObjectGroup):
    mates: List[AssemblyMate]
    grounded_part: Optional[MeshObject]
    def __init__(
        self,
        name: str = ...,
        parts: Optional[List[MeshObject]] = ...,
        color: Tuple[int, int, int, int] = ...,
        user_data: Any = ...,
    ) -> None: ...
    @property
    def parts(self) -> List[MeshObject]: ...
    def add_part(
        self,
        part: MeshObject,
        grounded: bool = ...,
        explode_dir: Optional[Sequence[float]] = ...,
        explode_distance: float = ...,
    ) -> Assembly: ...
    def add_mate(self, mate: AssemblyMate) -> Assembly: ...
    def solve_constraints(self) -> bool: ...
    def solve(self) -> bool: ...
    def set_exploded_ratio(self, ratio: float) -> None: ...
    @property
    def exploded_ratio(self) -> float: ...
    @exploded_ratio.setter
    def exploded_ratio(self, val: float) -> None: ...
    def to_dict(self) -> Dict[str, Any]: ...

CADAssembly = Assembly

