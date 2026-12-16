"""
CompositeOp SDF Operation Module.
"""

from __future__ import annotations
import copy
import math
from typing import Tuple, Optional, List, Union, Callable, Dict, Any, Sequence
import numpy as np

from ..sdf_helpers import _is_valid_csg_child, _is_brep_capable_child
from ...geometry.enums import CavityAlgorithm, EvaluationPath
from ...geometry.part import CADPart
from ...geometry.object import ObjectGroup
from ...geometry.transform import combine_transforms
from ...modeling.remesh import MeshSimplifier
from ...common.progress import ProgressManager
from ...common.constants import MIN_FEATURE_SIZE

from .base import SDFOperation
from .callable_op import CallableOp

class CompositeOp(SDFOperation):
    """
    Executes multiple SDF operations in a sequential pipeline.

    Combines children via the first operation, then passes the resulting geometry
    through each subsequent operation in order.

    Examples:
        op = UnionOp() + SolidifyOp(axis=Axis.Z, max_z=16.0, auto_cap=True)
        op = UnionOp() + PlugOp(axis=Axis.Z, max_z=16.0, auto_cap=True)
        op = CompositeOp([UnionOp(), SolidifyOp(...)])
    """

    @property
    def supports_csg(self) -> bool:
        if not getattr(self, "operations", []):
            return False
        return all(getattr(op, "supports_csg", False) for op in self.operations)
    name: str = "Composite"
    is_sharp: bool = True

    def __init__(self, operations: Sequence[Union[SDFOperation, str, Callable]]):
        self.operations: List[SDFOperation] = []
        for op in operations:
            if isinstance(op, CompositeOp):
                self.operations.extend(op.operations)
            else:
                self.operations.append(op if isinstance(op, SDFOperation) else SDFOperation.from_op(op))
        self.is_sharp = all(getattr(op, "is_sharp", False) for op in self.operations)
        self.name = " + ".join(getattr(op, "name", op.__class__.__name__) for op in self.operations)

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        res = dists
        for op in self.operations:
            res = op(res) if isinstance(res, list) else op([res])
        return res

    def construct_manifold(self, group: Any, parent_transform: Optional[np.ndarray] = None) -> Optional[Any]:
        import manifold3d
        from ...modeling.features import to_manifold

        if not self.operations:
            return manifold3d.Manifold()

        current_m = self.operations[0].construct_manifold(group, parent_transform=parent_transform)
        if current_m is None or current_m.is_empty():
            return current_m

        for op in self.operations[1:]:
            dm = current_m.to_mesh()
            intermediate_part = CADPart(
                name=f"{group.name}_Stage",
                vertices=np.asarray(dm.vert_properties[:, :3], dtype=np.float32),
                faces=np.asarray(dm.tri_verts, dtype=np.int32),
            )
            stage_group = ObjectGroup(name=f"{group.name}_StageGroup", objects=[intermediate_part])
            if hasattr(op, "construct_manifold"):
                next_m = op.construct_manifold(stage_group, parent_transform=None)
                if next_m is not None:
                    current_m = next_m
            else:
                break

        return current_m

    def construct_mesh(
        self,
        group: Any,
        resolution: Optional[Union[int, Tuple[int, int, int]]] = None,
        simplify: Optional[bool] = None,
        simplifier: Optional[MeshSimplifier] = None,
        chunk_size: Optional[Union[int, Tuple[int, int, int]]] = None,
        workers: Optional[int] = None,
        progress: Optional[ProgressManager] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        m = self.construct_manifold(group)
        if m is not None and not m.is_empty():
            dm = m.to_mesh()
            v = np.ascontiguousarray(dm.vert_properties[:, :3], dtype=np.float32)
            f = np.ascontiguousarray(dm.tri_verts, dtype=np.int32)
            return v, f
        return None

    def eval_sdf(self, children: Sequence[MeshObject], point: np.ndarray) -> Union[float, np.ndarray]:
        if not self.operations:
            return float("inf")
        for op in reversed(self.operations):
            if hasattr(op, "eval_sdf") and callable(op.eval_sdf):
                return op.eval_sdf(children, point)
        return self(point)


PipelineOp = CompositeOp
ChainOp = CompositeOp


# ==============================================================================
# Helper Factory for SDF Combiner Functors
# ==============================================================================

__all__ = ['CompositeOp', 'PipelineOp', 'ChainOp']
