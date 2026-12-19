from __future__ import annotations
from typing import List, Union, Callable, Sequence
import numpy as np
from .base import SDFOperation

class CallableOp(SDFOperation):
    name: str
    is_sharp: bool
    def __init__(self, func: Callable): ...
    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]: ...
__all__: Sequence[str]
