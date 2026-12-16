from __future__ import annotations
from typing import List, Union, Sequence
import numpy as np
from .base import SDFOperation

class AddOp(SDFOperation):
    name: str
    is_sharp: bool
    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]: ...
__all__: Sequence[str]
