"""
SmoothIntersectionOp SDF Operation Module.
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

class SmoothIntersectionOp(SDFOperation):
    """Smooth Polynomial Blend Intersection: Smooth max with radius k."""
    name: str = "SmoothIntersection"
    is_sharp: bool = False

    def __init__(self, k: float = 4.0):
        self.k = float(max(MIN_FEATURE_SIZE, k))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("-inf")
        res = dists[0]
        for d in dists[1:]:
            h = np.clip(0.5 - 0.5 * (d - res) / self.k, 0.0, 1.0)
            res = (d * (1.0 - h) + res * h) + self.k * h * (1.0 - h)
        return res

__all__ = ['SmoothIntersectionOp']
