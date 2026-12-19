from __future__ import annotations
from typing import Optional, List, Union, Any, Sequence
import numpy as np
from .base import SDFOperation

class IntersectionOp(SDFOperation):
    name: str
    is_sharp: bool
    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]: ...
    def construct_manifold(self, group: Any, parent_transform: Optional[np.ndarray] = ...) -> Optional[Any]: ...
    def construct_brep(self, group: Any, parent_transform: Optional[np.ndarray] = ...) -> Optional[Any]: ...
IntersectionOperation = IntersectionOp
__all__: Sequence[str]
