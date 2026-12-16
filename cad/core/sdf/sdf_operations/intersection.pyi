from __future__ import annotations
import copy
import math
from typing import Tuple, Optional, List, Union, Callable, Dict, Any, Sequence
import numpy as np
from ..sdf_helpers import _is_valid_csg_child, _is_brep_capable_child
from ...geometry.enums import CavityAlgorithm, EvaluationPath
from ...geometry.transform import combine_transforms
from ...modeling.remesh import MeshSimplifier
from ...common.progress import ProgressManager
from ...common.constants import MIN_FEATURE_SIZE
from .base import SDFOperation

class IntersectionOp(SDFOperation):
    name: str
    is_sharp: bool
    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]: ...
    def construct_manifold(self, group: Any, parent_transform: Optional[np.ndarray] = ...) -> Optional[Any]: ...
    def construct_brep(self, group: Any, parent_transform: Optional[np.ndarray] = ...) -> Optional[Any]: ...
IntersectionOperation = IntersectionOp
__all__: Sequence[str]
