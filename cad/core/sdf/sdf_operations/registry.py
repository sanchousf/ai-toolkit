"""
SDFOps Factory & Registry Module.
"""

from __future__ import annotations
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
    """Convenient registry of predefined SDF combination functors."""
    UNION = UnionOp()
    INTERSECTION = IntersectionOp()
    DIFFERENCE = DifferenceOp()
    XOR = XorOp()
    ADD = AddOp()
    SUBTRACT = SubtractOp()
    SOLIDIFY = SolidifyOp()
    CAVITIES = CavitiesOp()
    PLUG = CavitiesOp()

    @staticmethod
    def composite(*ops) -> CompositeOp:
        return CompositeOp(ops)

    @staticmethod
    def pipeline(*ops) -> CompositeOp:
        return CompositeOp(ops)


    @staticmethod
    def union() -> UnionOp:
        return UnionOp()

    @staticmethod
    def intersection() -> IntersectionOp:
        return IntersectionOp()

    @staticmethod
    def difference() -> DifferenceOp:
        return DifferenceOp()

    @staticmethod
    def solidify(**kwargs) -> SolidifyOp:
        return SolidifyOp(**kwargs)

    @staticmethod
    def cavities(**kwargs) -> CavitiesOp:
        return CavitiesOp(**kwargs)

    @staticmethod
    def plug(**kwargs) -> CavitiesOp:
        return CavitiesOp(**kwargs)

    @staticmethod
    def smooth_union(k: float = 4.0) -> SmoothUnionOp:
        return SmoothUnionOp(k=k)

    @staticmethod
    def smooth_intersection(k: float = 4.0) -> SmoothIntersectionOp:
        return SmoothIntersectionOp(k=k)

    @staticmethod
    def smooth_difference(k: float = 4.0) -> SmoothDifferenceOp:
        return SmoothDifferenceOp(k=k)

    @staticmethod
    def blend(factor: float = 0.5) -> BlendOp:
        return BlendOp(factor=factor)

    @staticmethod
    def chamfer_union(r: float = 4.0) -> ChamferUnionOp:
        return ChamferUnionOp(r=r)

    @staticmethod
    def chamfer_difference(r: float = 4.0) -> ChamferDifferenceOp:
        return ChamferDifferenceOp(r=r)

    @staticmethod
    def chamfer_intersection(r: float = 4.0) -> ChamferIntersectionOp:
        return ChamferIntersectionOp(r=r)

    @classmethod
    def from_name(cls, name: Union[CSGOperation, str, SDFOperation], **kwargs) -> SDFOperation:
        if isinstance(name, SDFOperation):
            return name
        if isinstance(name, type) and issubclass(name, SDFOperation):
            return name(**kwargs)
        if isinstance(name, CSGOperation):
            name_clean = name.value
        else:
            name_clean = str(name).strip().lower().replace("-", "_").replace(" ", "_")
        radius = float(kwargs.get("r", kwargs.get("k", 4.0)))
        k_val = float(kwargs.get("k", kwargs.get("r", 4.0)))
        registry: Dict[str, Callable] = {
            "union": lambda: cls.UNION,
            "min": lambda: cls.UNION,
            "intersection": lambda: cls.INTERSECTION,
            "max": lambda: cls.INTERSECTION,
            "difference": lambda: cls.DIFFERENCE,
            "subtraction": lambda: cls.DIFFERENCE,
            "subtract": lambda: cls.DIFFERENCE,
            "solidify": lambda: cls.solidify(**kwargs),
            "solid": lambda: cls.solidify(**kwargs),
            "cavities": lambda: cls.cavities(**kwargs),
            "cavity": lambda: cls.cavities(**kwargs),
            "plug": lambda: cls.plug(**kwargs),
            "smooth_union": lambda: cls.smooth_union(k_val),
            "smin": lambda: cls.smooth_union(k_val),
            "smooth_intersection": lambda: cls.smooth_intersection(k_val),
            "smax": lambda: cls.smooth_intersection(k_val),
            "smooth_difference": lambda: cls.smooth_difference(k_val),
            "ssub": lambda: cls.smooth_difference(k_val),
            "add": lambda: cls.ADD,
            "blend": lambda: cls.blend(kwargs.get("factor", 0.5)),
            "morph": lambda: cls.blend(kwargs.get("factor", 0.5)),
            "xor": lambda: cls.XOR,
            "chamfer_union": lambda: cls.chamfer_union(radius),
            "chamfer_difference": lambda: cls.chamfer_difference(radius),
            "chamfer_intersection": lambda: cls.chamfer_intersection(radius),
        }
        if name_clean in registry:
            return registry[name_clean]()
        return cls.UNION


# ==============================================================================
# SDFModel: Procedural Functional SDF Object
# ==============================================================================

__all__ = ["SDFOps"]
