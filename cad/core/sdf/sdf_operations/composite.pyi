from __future__ import annotations
import copy
import math
from typing import Tuple, Optional, List, Union, Callable, Dict, Any, Sequence
import numpy as np
from ..sdf_helpers import _is_valid_csg_child, _is_brep_capable_child
from ...geometry.enums import CavityAlgorithm, EvaluationPath
from ...geometry.part import CADPart
from ...geometry.object import ObjectGroup
from ...geometry.transform import combine_transforms
from ...modeling.remesh import MeshSimplifier
from ...common.progress import ProgressManager
from ...common.constants import MIN_FEATURE_SIZE
from .base import SDFOperation
from .callable_op import CallableOp

class CompositeOp(SDFOperation):
    @property
    def supports_csg(self) -> bool: ...
    name: str
    is_sharp: bool
    def __init__(self, operations: Sequence[Union[SDFOperation, str, Callable]]): ...
    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]: ...
    def construct_manifold(self, group: Any, parent_transform: Optional[np.ndarray] = ...) -> Optional[Any]: ...
    def construct_mesh(self, group: Any, resolution: Optional[Union[int, Tuple[int, int, int]]] = ..., simplify: Optional[bool] = ..., simplifier: Optional[MeshSimplifier] = ..., chunk_size: Optional[Union[int, Tuple[int, int, int]]] = ..., workers: Optional[int] = ..., progress: Optional[ProgressManager] = ...) -> Optional[Tuple[np.ndarray, np.ndarray]]: ...
    def eval_sdf(self, children: Sequence[MeshObject], point: np.ndarray) -> Union[float, np.ndarray]: ...
PipelineOp = CompositeOp
ChainOp = CompositeOp
__all__: Sequence[str]
