"""
XorOp SDF Operation Module.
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

class XorOp(SDFOperation):
    """Symmetric Difference / XOR: d = max(min(d0, d1), -max(d0, d1))"""

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("inf")
        if len(dists) == 1:
            return dists[0]
        d0, d1 = dists[0], dists[1]
        u = np.minimum(d0, d1) if isinstance(d0, np.ndarray) or isinstance(d1, np.ndarray) else min(d0, d1)
        i = np.maximum(d0, d1) if isinstance(d0, np.ndarray) or isinstance(d1, np.ndarray) else max(d0, d1)
        return np.maximum(u, -i) if isinstance(u, np.ndarray) or isinstance(i, np.ndarray) else max(u, -i)

__all__ = ['XorOp']
