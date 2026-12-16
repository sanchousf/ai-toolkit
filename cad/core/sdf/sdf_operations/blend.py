"""
BlendOp SDF Operation Module.
"""

from __future__ import annotations
from typing import List, Union
import numpy as np


from .base import SDFOperation

class BlendOp(SDFOperation):
    """Linear Interpolation / Morph between primary (d0) and secondary (d1) shapes."""
    name: str = "Blend"
    is_sharp: bool = False

    def __init__(self, factor: float = 0.5):
        self.factor = float(np.clip(factor, 0.0, 1.0))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("inf")
        if len(dists) == 1:
            return dists[0]
        d0, d1 = dists[0], dists[1]
        return d0 * (1.0 - self.factor) + d1 * self.factor

__all__ = ['BlendOp']
