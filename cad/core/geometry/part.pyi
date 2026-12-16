from __future__ import annotations
from typing import Optional, Tuple, Union, Sequence, Any, List, TypeVar, TYPE_CHECKING
import numpy as np
from .object import MeshObject
from .object_group import ObjectGroup

if TYPE_CHECKING:
    from ..modeling.features import FeatureTree

T = TypeVar("T")

class CADPart(MeshObject):
    material: str
    fixed: bool
    def __init__(
        self,
        name: str = ...,
        material: str = ...,
        vertices: Optional[np.ndarray] = ...,
        faces: Optional[np.ndarray] = ...,
        base_object: Optional[MeshObject] = ...,
        color: Tuple[int, int, int, int] = ...,
        mesh_resolution: Union[int, Tuple[int, int, int]] = ...,
        user_data: Any = ...,
        fixed: bool = ...,
        visible: bool = ...,
    ) -> None: ...
    @property
    def base_object(self) -> Optional[MeshObject]: ...
    @base_object.setter
    def base_object(self, val: Optional[MeshObject]) -> None: ...
    def cast_as(self, target_type: type[T]) -> Optional[T]: ...
    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]: ...
    def signed_distance_gradient_local(self, point: np.ndarray, eps: float = ...) -> np.ndarray: ...
    @property
    def feature_tree(self) -> FeatureTree: ...
    def add_feature(self, feature: Any) -> CADPart: ...
    def add_hole(
        self,
        size: str = ...,
        hole_type: str = ...,
        depth: float = ...,
        position: Sequence[float] = ...,
        direction: Sequence[float] = ...,
        fit: str = ...,
        **kwargs: Any,
    ) -> CADPart: ...
    def shell(
        self,
        thickness: float = ...,
        open_face_dir: Optional[Sequence[float]] = ...,
    ) -> CADPart: ...
    def set_feature_param(self, feature_name: str, param_name: str, value: Any, rebuild: bool = ...) -> bool: ...
    def rebuild(self) -> None: ...
    def get_result_type(self) -> type: ...
    def to_brep(self, sew: bool = ..., tolerance: float = ...) -> Any: ...

class CADAssembly(ObjectGroup):
    mates: List[Any]
    def __init__(
        self,
        name: str = ...,
        objects: Optional[List[MeshObject]] = ...,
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
    ) -> CADAssembly: ...
    def solve(self) -> bool: ...
    def solve_constraints(self) -> None: ...
    def set_exploded_ratio(self, ratio: float) -> None: ...


