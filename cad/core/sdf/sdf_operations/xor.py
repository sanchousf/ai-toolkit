"""
XorOp SDF Operation Module.
"""

from __future__ import annotations
from typing import List, Union
import numpy as np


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
