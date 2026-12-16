"""
SubtractOp SDF Operation Module.
"""

from __future__ import annotations
from typing import List, Union
import numpy as np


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
