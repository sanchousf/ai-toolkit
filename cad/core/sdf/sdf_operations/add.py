"""
AddOp SDF Operation Module.
"""

from __future__ import annotations
from typing import List, Union
import numpy as np


from .base import SDFOperation

class AddOp(SDFOperation):
    """Linear Field Addition: d = d0 + d1 + ..."""
    name: str = "Add"
    is_sharp: bool = False

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return 0.0
        return sum(dists)

__all__ = ['AddOp']
