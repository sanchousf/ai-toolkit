"""
CallableOp SDF Operation Module.
"""

from __future__ import annotations
from typing import List, Union, Callable
import numpy as np


from .base import SDFOperation

class CallableOp(SDFOperation):
    """Wrapper for custom callable combination functions."""
    name: str = "Custom"
    is_sharp: bool = False

    def __init__(self, func: Callable):
        self.func = func

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        return self.func(dists)

__all__ = ['CallableOp']
