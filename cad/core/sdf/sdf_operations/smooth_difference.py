"""
SmoothDifferenceOp SDF Operation Module.
"""

from __future__ import annotations
from typing import List, Union
import numpy as np

from ...common.constants import MIN_FEATURE_SIZE

from .base import SDFOperation

class SmoothDifferenceOp(SDFOperation):
    """Smooth Difference / Subtraction with blend radius k."""
    name: str = "SmoothDifference"
    is_sharp: bool = False

    def __init__(self, k: float = 4.0):
        self.k = float(max(MIN_FEATURE_SIZE, k))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("inf")
        if len(dists) == 1:
            return dists[0]
        res = dists[0]
        for d in dists[1:]:
            neg_d = -d
            h = np.clip(0.5 - 0.5 * (neg_d - res) / self.k, 0.0, 1.0)
            res = (neg_d * (1.0 - h) + res * h) + self.k * h * (1.0 - h)
        return res

__all__ = ['SmoothDifferenceOp']
