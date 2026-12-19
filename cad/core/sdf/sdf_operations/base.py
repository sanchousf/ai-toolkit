"""
Base SDFOperation Class Module.
"""

from __future__ import annotations
from typing import Optional, List, Union, Any, Sequence, Tuple
import numpy as np

from ...geometry.enums import EvaluationPath, CSGOperation
from ...geometry.object import MeshObject
from ...modeling.remesh import MeshSimplifier
from ...common.progress import ProgressManager
from ..sdf_helpers import resolve_evaluation_path

class SDFOperation:
    """
    Unified base class for Signed Distance Field (SDF) and CSG Operations.

    Subclasses define:
    1. SDF Evaluation:
       - eval_sdf(children, point): Computes signed distance across children at query point(s).
       - __call__(dists): Combines list of signed distances.
    2. Geometry & Mesh Construction:
       - construct_manifold(group, parent_transform): Returns exact Manifold3D geometry if sharp CSG.
         Returns None if operation is organic/smooth and requires voxelized SDF meshing (Marching Cubes).
       - construct_mesh(group, ...): Constructs resulting mesh (vertices, faces).
    """
    name: str = "Operation"
    is_sharp: bool = True
    path: EvaluationPath = EvaluationPath.AUTO
    k: float = 0.0
    r: float = 0.0

    @property
    def supports_csg(self) -> bool:
        """Return True if this operation can be evaluated exactly via Manifold3D CSG."""
        return (self.__class__.construct_manifold is not SDFOperation.construct_manifold)

    @property
    def supports_brep(self) -> bool:
        """Return True if this operation can be evaluated exactly via OpenCascade B-rep."""
        return (self.__class__.construct_brep is not SDFOperation.construct_brep)

    def construct_brep(self, group: Any, parent_transform: Optional[np.ndarray] = None) -> Optional[Any]:
        """Construct exact BRepObject for this operation, or return None if unsupported."""
        return None

    def resolve_path(self, children: Sequence[Any], requested_path: Union[EvaluationPath, str, None] = None) -> EvaluationPath:
        """Universal check method to determine execution path for this operation and given children."""
        return resolve_evaluation_path(self, children, requested_path)

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        """Combine child signed distance values."""
        raise NotImplementedError(f"{self.__class__.__name__} must implement __call__ or eval_sdf")

    def eval_sdf(self, children: Sequence[MeshObject], point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Evaluate signed distance field across child objects at query point(s).
        Delegates to child.signed_distance(point) and combines using self.__call__(dists).
        """
        if not children:
            p = np.asarray(point, dtype=np.float32)
            return float("inf") if p.ndim == 1 else np.full(len(p), float("inf"), dtype=np.float32)
        child_dists = [child.signed_distance(point) for child in children]
        return self(child_dists)

    def construct_manifold(self, group: Any, parent_transform: Optional[np.ndarray] = None) -> Optional[Any]:
        """
        Construct exact Manifold3D geometry for this operation on group's children.
        Default returns None (voxelized marching cubes fallback).
        """
        return None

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
        """
        Construct mesh (vertices, faces) for group.
        If construct_manifold() produces a manifold, converts to mesh.
        Returns None to fall back to Marching Cubes SDF mesher.
        """
        m = self.construct_manifold(group)
        if m is not None and not m.is_empty():
            res_mesh = m.to_mesh()
            verts = np.ascontiguousarray(res_mesh.vert_properties[:, :3], dtype=np.float32)
            faces = np.ascontiguousarray(res_mesh.tri_verts, dtype=np.int32)
            return verts, faces
        return None

    def __add__(self, other: Any) -> Any:
        """Compose two operations into a sequential CompositeOp pipeline."""
        from .composite import CompositeOp
        ops: List[SDFOperation] = [self]
        if isinstance(other, CompositeOp):
            ops.extend(other.operations)
        else:
            ops.append(SDFOperation.from_op(other))
        return CompositeOp(ops)

    @classmethod
    def from_op(cls, op: Any, **kwargs) -> SDFOperation:
        """Coerce enum, string, callable, composite list/tuple, or SDFOperation into an SDFOperation instance."""
        from .composite import CompositeOp
        from .callable_op import CallableOp
        from .registry import SDFOps
        from .union import UnionOp

        if isinstance(op, SDFOperation) or (hasattr(op, "__class__") and any(b.__name__ == "SDFOperation" for b in op.__class__.__mro__)):
            return op
        if isinstance(op, (list, tuple)):
            return CompositeOp([cls.from_op(sub, **kwargs) for sub in op])
        if isinstance(op, type) and (issubclass(op, SDFOperation) or any(b.__name__ == "SDFOperation" for b in op.__mro__)):
            return op(**kwargs)
        if isinstance(op, CSGOperation):
            return SDFOps.from_name(op, **kwargs)
        if isinstance(op, str):
            return SDFOps.from_name(op, **kwargs)
        if callable(op):
            return CallableOp(op)
        return UnionOp()



OperationBase = SDFOperation

__all__ = ["SDFOperation", "OperationBase"]
