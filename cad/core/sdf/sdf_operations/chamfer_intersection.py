"""
ChamferIntersectionOp SDF Operation Module.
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

class ChamferIntersectionOp(SDFOperation):
    """Chamfer / Bevel Intersection with radius r."""

    def __init__(self, r: float = 4.0):
        self.r = float(max(MIN_FEATURE_SIZE, r))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("-inf")
        res = dists[0]
        for d in dists[1:]:
            u = np.maximum(res, d) if isinstance(res, np.ndarray) or isinstance(d, np.ndarray) else max(res, d)
            c = (res + d + self.r) * 0.70710678
            res = np.maximum(u, c) if isinstance(u, np.ndarray) or isinstance(c, np.ndarray) else max(u, c)
        return res

__all__ = ['ChamferIntersectionOp']
