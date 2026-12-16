from __future__ import annotations
import copy
import math
from typing import Tuple, Optional, List, Union, Callable, Dict, Any, Sequence
import numpy as np
from ..sdf_helpers import _is_valid_csg_child, _is_brep_capable_child
from ...geometry.enums import CavityAlgorithm, EvaluationPath
from ...geometry.vector import Vector3, Axis
from ...geometry.transform import combine_transforms
from ...modeling.remesh import MeshSimplifier
from ...common.progress import ProgressManager
from ...common.constants import MIN_FEATURE_SIZE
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
