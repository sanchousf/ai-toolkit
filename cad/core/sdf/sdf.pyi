from __future__ import annotations
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union
import numpy as np
from ..geometry.object import MeshObject, ObjectGroup
from ..geometry.enums import OriginMode, CSGOperation
from ..modeling.remesh import MeshSimplifier

class SDFOperation:
    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]: ...

class UnionOp(SDFOperation): ...
class IntersectionOp(SDFOperation): ...
class DifferenceOp(SDFOperation): ...
class SmoothUnionOp(SDFOperation):
    k: float
    def __init__(self, k: float = ...) -> None: ...
class SmoothIntersectionOp(SDFOperation):
    k: float
    def __init__(self, k: float = ...) -> None: ...
class SmoothDifferenceOp(SDFOperation):
    k: float
    def __init__(self, k: float = ...) -> None: ...
class AddOp(SDFOperation): ...
class SubtractOp(SDFOperation): ...
class BlendOp(SDFOperation):
    factor: float
    def __init__(self, factor: float = ...) -> None: ...
class XorOp(SDFOperation): ...
class ChamferUnionOp(SDFOperation):
    r: float
    def __init__(self, r: float = ...) -> None: ...
class ChamferDifferenceOp(SDFOperation):
    r: float
    def __init__(self, r: float = ...) -> None: ...
class ChamferIntersectionOp(SDFOperation):
    r: float
    def __init__(self, r: float = ...) -> None: ...

class SDFOps:
    UNION: UnionOp
    INTERSECTION: IntersectionOp
    DIFFERENCE: DifferenceOp
    ADD: AddOp
    SUBTRACT: SubtractOp
    XOR: XorOp
    @staticmethod
    def smooth_union(k: float = ...) -> SmoothUnionOp: ...
    @staticmethod
    def smooth_intersection(k: float = ...) -> SmoothIntersectionOp: ...
    @staticmethod
    def smooth_difference(k: float = ...) -> SmoothDifferenceOp: ...
    @staticmethod
    def blend(factor: float = ...) -> BlendOp: ...
    @staticmethod
    def chamfer_union(r: float = ...) -> ChamferUnionOp: ...
    @staticmethod
    def chamfer_difference(r: float = ...) -> ChamferDifferenceOp: ...
    @staticmethod
    def chamfer_intersection(r: float = ...) -> ChamferIntersectionOp: ...

class SDFModel(MeshObject):
    def __init__(
        self,
        name: str = ...,
        sdf_func: Optional[Callable[[Union[Sequence[float], np.ndarray]], Union[float, np.ndarray]]] = ...,
        bounds: Optional[Tuple[Sequence[float], Sequence[float]]] = ...,
        resolution: Union[int, Tuple[int, int, int]] = ...,
        color: Tuple[int, int, int, int] = ...,
        simplify: bool = ...,
        origin_mode: Union[OriginMode, str] = ...,
        user_data: Any = ...,
    ) -> None: ...
    @property
    def resolution(self) -> Union[int, Tuple[int, int, int]]: ...
    @resolution.setter
    def resolution(self, val: Union[int, Tuple[int, int, int]]) -> None: ...
    def construct_mesh(
        self,
        resolution: Optional[Union[int, Tuple[int, int, int]]] = ...,
        simplify: Optional[bool] = ...,
        simplifier: Optional[MeshSimplifier] = ...,
    ) -> SDFModel: ...
    def sample_sdf(self, points: Union[Sequence[float], np.ndarray]) -> Union[float, np.ndarray]: ...

SDFObject = SDFModel

class SDFGroup(ObjectGroup):
    def __init__(
        self,
        name: str = ...,
        objects: Optional[List[MeshObject]] = ...,
        op: Union[CSGOperation, str, Callable[[List[Union[float, np.ndarray]]], Union[float, np.ndarray]], SDFOperation] = ...,
        resolution: Union[int, Tuple[int, int, int]] = ...,
        color: Tuple[int, int, int, int] = ...,
        simplify: bool = ...,
        simplifier: Optional[MeshSimplifier] = ...,
        origin_mode: Union[OriginMode, str] = ...,
        **op_kwargs: Any,
    ) -> None: ...
    @property
    def resolution(self) -> Union[int, Tuple[int, int, int]]: ...
    @resolution.setter
    def resolution(self, val: Union[int, Tuple[int, int, int]]) -> None: ...
    def set_operation(
        self,
        op: Union[CSGOperation, str, Callable[[List[Union[float, np.ndarray]]], Union[float, np.ndarray]], SDFOperation],
        **op_kwargs: Any,
    ) -> None: ...
    def construct_mesh(
        self,
        resolution: Optional[Union[int, Tuple[int, int, int]]] = ...,
        simplify: Optional[bool] = ...,
        simplifier: Optional[MeshSimplifier] = ...,
        chunk_size: Optional[int] = ...,
        workers: Optional[int] = ...,
        progress: Optional[Any] = ...,
    ) -> SDFGroup: ...
    def sample_sdf(self, points: Union[Sequence[float], np.ndarray]) -> Union[float, np.ndarray]: ...

SDFObjectsGroup = SDFGroup

def extract_leaf_objects(model: MeshObject) -> List[MeshObject]: ...

def merge_to_sdf_group(
    model: MeshObject,
    op: Union[CSGOperation, str, SDFOperation] = ...,
    resolution: Optional[Union[int, Tuple[int, int, int]]] = ...,
    voxel_size: Optional[float] = ...,
    color: Optional[Tuple[int, int, int, int]] = ...,
    origin_mode: Optional[Union[OriginMode, str]] = ...,
    simplify: bool = ...,
    simplifier: Optional[MeshSimplifier] = ...,
    name: Optional[str] = ...,
    chunk_size: Optional[int] = ...,
    workers: Optional[int] = ...,
    progress: Optional[Any] = ...,
    verbose: bool = ...,
    **op_kwargs: Any,
) -> SDFGroup: ...

__all__: Sequence[str]

