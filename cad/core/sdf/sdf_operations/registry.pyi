from __future__ import annotations
from typing import Sequence
from typing import Union, Callable, Dict, Any, List
import numpy as np
from ...geometry.enums import CSGOperation
from .base import SDFOperation
from .callable_op import CallableOp
from .union import UnionOp
from .intersection import IntersectionOp
from .difference import DifferenceOp
from .smooth_union import SmoothUnionOp
from .smooth_intersection import SmoothIntersectionOp
from .smooth_difference import SmoothDifferenceOp
from .add import AddOp
from .subtract import SubtractOp
from .blend import BlendOp
from .xor import XorOp
from .chamfer_union import ChamferUnionOp
from .chamfer_difference import ChamferDifferenceOp
from .chamfer_intersection import ChamferIntersectionOp
from .cavities import CavitiesOp
from .solidify import SolidifyOp
from .composite import CompositeOp

class SDFOps:
    @staticmethod
    def composite(*ops) -> CompositeOp: ...
    @staticmethod
    def pipeline(*ops) -> CompositeOp: ...
    @staticmethod
    def union() -> UnionOp: ...
    @staticmethod
    def intersection() -> IntersectionOp: ...
    @staticmethod
    def difference() -> DifferenceOp: ...
    @staticmethod
    def solidify(**kwargs) -> SolidifyOp: ...
    @staticmethod
    def cavities(**kwargs) -> CavitiesOp: ...
    @staticmethod
    def plug(**kwargs) -> CavitiesOp: ...
    @staticmethod
    def smooth_union(k: float = ...) -> SmoothUnionOp: ...
    @staticmethod
    def smooth_intersection(k: float = ...) -> SmoothIntersectionOp: ...
    @staticmethod
    def smooth_difference(k: float = ...) -> SmoothDifferenceOp: ...
    @staticmethod
    def blend(factor: float = ...) -> BlendOp: ...
    @staticmethod
    def chamfer_union(r: float = ...) -> ChamferUnionOp: ...
    @staticmethod
    def chamfer_difference(r: float = ...) -> ChamferDifferenceOp: ...
    @staticmethod
    def chamfer_intersection(r: float = ...) -> ChamferIntersectionOp: ...
    @classmethod
    def from_name(cls, name: Union[CSGOperation, str, SDFOperation], **kwargs) -> SDFOperation: ...
__all__: Sequence[str]
