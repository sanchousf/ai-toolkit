from __future__ import annotations
from typing import Optional, List, Union, Any, Sequence
import numpy as np
from ...geometry.enums import CavityAlgorithm
from ...geometry.object import MeshObject
from ...geometry.vector import Vector3
from .base import SDFOperation

class CavitiesOp(SDFOperation):
    name: str
    is_sharp: bool
    def __init__(self, axis: Union[Vector3, Sequence[float], np.ndarray, str] = ..., min_volume: float = ..., step: float = ..., max_coord: Optional[float] = ..., min_coord: Optional[float] = ..., max_z: Optional[float] = ..., min_z: Optional[float] = ..., plug_index: Optional[int] = ..., algorithm: Union[CavityAlgorithm, str] = ..., interpolation: Optional[str] = ..., smooth: Optional[bool] = ..., auto_cap: bool = ...): ...
    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]: ...
    def construct_manifold(self, group: Any, parent_transform: Optional[np.ndarray] = ...) -> Optional[Any]: ...
    def eval_sdf(self, children: Sequence[MeshObject], point: np.ndarray) -> Union[float, np.ndarray]: ...
PlugOp = CavitiesOp
CavityOperation = CavitiesOp
PlugOperation = CavitiesOp
__all__: Sequence[str]
