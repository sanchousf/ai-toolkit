"""
SolidifyOp SDF Operation Module.
"""

from __future__ import annotations
import copy
import math
from typing import Tuple, Optional, List, Union, Callable, Dict, Any, Sequence
import numpy as np

from ..sdf_helpers import _is_valid_csg_child, _is_brep_capable_child
from ...geometry.enums import CavityAlgorithm, EvaluationPath
from ...geometry.vector import Vector3, Axis
from ...geometry.part import CADPart
from ...geometry.transform import combine_transforms
from ...modeling.remesh import MeshSimplifier
from ...common.progress import ProgressManager
from ...common.constants import MIN_FEATURE_SIZE

from .base import SDFOperation
from .cavities import CavitiesOp

class SolidifyOp(SDFOperation):
    """
    Solidifies a hollow object or group by detecting and unioning internal cavity plug(s).

    Given a hollow model and optional closing/sealing objects (e.g. [hornet_base, bottom_seal]),
    unions the original geometry with the cavity plug(s) to produce a 100% solid watertight body.
    """
    name: str = "Solidify"
    is_sharp: bool = True

    def __init__(
        self,
        axis: Union[Vector3, Sequence[float], np.ndarray, str] = Axis.Z,
        min_volume: float = 50.0,
        step: float = 0.5,
        max_coord: Optional[float] = None,
        min_coord: Optional[float] = None,
        max_z: Optional[float] = None,
        min_z: Optional[float] = None,
        plug_index: Optional[int] = None,
        algorithm: Union[CavityAlgorithm, str] = CavityAlgorithm.LINEAR_SLICE,
        interpolation: Optional[str] = None,
        smooth: Optional[bool] = None,
        auto_cap: bool = False,
    ):
        self.axis: Vector3 = Axis.to_vector(axis)
        self.min_volume = float(min_volume)
        self.step = float(step)
        self.max_coord = float(max_z if max_z is not None else (max_coord if max_coord is not None else float("inf")))
        self.min_coord = float(min_z if min_z is not None else (min_coord if min_coord is not None else float("-inf")))
        self.plug_index = plug_index
        if interpolation is not None:
            self.algorithm = CavityAlgorithm.from_value(interpolation)
        else:
            self.algorithm = CavityAlgorithm.from_value(algorithm)
        if smooth is False and self.algorithm == CavityAlgorithm.LINEAR_SLICE:
            self.algorithm = CavityAlgorithm.STEP_SLICE
        self.interpolation = str(self.algorithm.value)
        self.smooth = (self.algorithm == CavityAlgorithm.LINEAR_SLICE)
        self.auto_cap = bool(auto_cap)
        self._cavities_op = CavitiesOp(
            axis=self.axis,
            min_volume=min_volume,
            step=step,
            max_coord=max_coord,
            min_coord=min_coord,
            max_z=max_z,
            min_z=min_z,
            plug_index=plug_index,
            algorithm=self.algorithm,
            auto_cap=auto_cap,
        )

    def construct_manifold(self, group: Any, parent_transform: Optional[np.ndarray] = None) -> Optional[Any]:
        import manifold3d
        from ...modeling.features import to_manifold

        child_M = parent_transform
        manis = [to_manifold(c, parent_transform=child_M) for c in group.children if _is_valid_csg_child(c)]
        manis = [m for m in manis if not m.is_empty()]
        if not manis:
            return manifold3d.Manifold()

        if len(manis) == 1:
            base_m = manis[0]
        else:
            try:
                base_m = manifold3d.Manifold.batch_boolean(manis, manifold3d.OpType.Add)
            except Exception:
                base_m = manis[0]
                for m in manis[1:]:
                    base_m = base_m + m

        plug_m = self._cavities_op.construct_manifold(group, parent_transform=parent_transform)
        if plug_m is None or plug_m.is_empty():
            return base_m

        return base_m + plug_m

    def eval_sdf(self, children: Sequence[MeshObject], point: np.ndarray) -> Union[float, np.ndarray]:
        """Solid SDF: min distance between base shell and cavity plug."""
        d_base = [c.signed_distance(point) for c in children]
        d_base_val = np.minimum.reduce(d_base) if (d_base and isinstance(d_base[0], np.ndarray)) else min(d_base)
        d_plug_val = self._cavities_op.eval_sdf(children, point)
        if isinstance(d_base_val, np.ndarray) or isinstance(d_plug_val, np.ndarray):
            return np.minimum(d_base_val, d_plug_val)
        return min(d_base_val, d_plug_val)


SolidifyOperation = SolidifyOp

__all__ = ['SolidifyOp', 'SolidifyOperation']
