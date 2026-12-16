"""
SubtractOp SDF Operation Module.
"""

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

class SubtractOp(SDFOperation):
    """Linear Field Subtraction: d = d0 - d1 - d2 - ..."""
    name: str = "Subtract"
    is_sharp: bool = False

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return 0.0
        res = dists[0]
        for d in dists[1:]:
            res = res - d
        return res

__all__ = ['SubtractOp']
