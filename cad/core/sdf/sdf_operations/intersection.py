"""
IntersectionOp SDF Operation Module.
"""

from __future__ import annotations
import copy
import math
from typing import Tuple, Optional, List, Union, Callable, Dict, Any, Sequence
import numpy as np

from ..sdf_helpers import _is_valid_csg_child, _is_brep_capable_child
from ...geometry.enums import CavityAlgorithm, EvaluationPath
from ...geometry.transform import combine_transforms
from ...modeling.remesh import MeshSimplifier
from ...common.progress import ProgressManager
from ...common.constants import MIN_FEATURE_SIZE

from .base import SDFOperation

class IntersectionOp(SDFOperation):
    """Boolean Intersection / Maximum: d = max(d0, d1, ...)"""
    name: str = "Intersection"
    is_sharp: bool = True

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("-inf")
        if isinstance(dists[0], np.ndarray) and dists[0].ndim > 0:
            return np.maximum.reduce(dists)
        return float(max(dists))

    def construct_manifold(self, group: Any, parent_transform: Optional[np.ndarray] = None) -> Optional[Any]:
        import manifold3d
        from ...modeling.features import to_manifold
        child_M = parent_transform
        valid_children = [c for c in group.children if _is_valid_csg_child(c)]
        if not valid_children:
            return manifold3d.Manifold()
        manis = []
        for c in valid_children:
            m = to_manifold(c, parent_transform=child_M)
            if m is not None and not m.is_empty():
                manis.append(m)
        if not manis:
            return manifold3d.Manifold()
        res = manis[0]
        for m in manis[1:]:
            res = res ^ m
        return res

    def construct_brep(self, group: Any, parent_transform: Optional[np.ndarray] = None) -> Optional[Any]:
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
        from ...brep.brep_object import BRepObject

        valid_children = [c for c in group.children if _is_brep_capable_child(c)]
        if not valid_children:
            return None
        shapes = [c.to_brep().transformed_shape(parent_transform) for c in valid_children]
        res_shape = shapes[0]
        for s in shapes[1:]:
            algo = BRepAlgoAPI_Common(res_shape, s)
            algo.Build()
            if not algo.IsDone():
                raise RuntimeError("B-rep IntersectionOp failed")
            res_shape = algo.Shape()
        return BRepObject(res_shape, name=group.name, color=group.color, mesh_resolution=group.mesh_resolution)


IntersectionOperation = IntersectionOp

__all__ = ['IntersectionOp', 'IntersectionOperation']
