"""
Signed Distance Field (SDF) Models, SDF Combiner Functors, and SDFGroup Container Module.
Provides procedural SDFModel, SDFGroup (boolean/blended mesh synthesis), and CSG functors
(Union, Intersection, Difference, Smooth Union/Difference/Intersection, Blend, Add, Sub, XOR, Chamfer).
"""

from __future__ import annotations
import copy
import math
from typing import Tuple, Optional, List, Union, Callable, Iterator, Dict, Any, Sequence
import numpy as np

from ..geometry.object import MeshObject, ObjectGroup
from ..geometry.part import CADPart
from ..geometry.enums import OriginMode, CSGOperation, CavityAlgorithm, EvaluationPath, BooleanPath
from ..geometry.vector import Vector3, Axis
from ..geometry.transform import combine_transforms, compose_transform_matrix
from ..modeling.remesh import MeshSimplifier
from ..common.progress import ProgressManager
from ..common.constants import MIN_FEATURE_SIZE
from .sdf_mesher import SDFMesher



# ==============================================================================
# Predefined SDF Combination Functors (CSG & Blending Operators)
# ==============================================================================



# ==============================================================================
# Evaluation Path Resolver & Inspection Helpers
# ==============================================================================

def is_sdf_object(obj: Any) -> bool:
    """
    Check if an object is a procedural SDF object rather than an exact polygonal mesh.

    Returns True for:
      - SDFModel instances.
      - SDFGroup instances that were evaluated via the SDF path.
      - Objects lacking faces/vertices that rely on SDF callbacks.
    Returns False for standard MeshObjects, primitives, CADParts, and SDFGroups evaluated via CSG.
    """
    if obj is None:
        return False
    if hasattr(obj, "is_sdf_object") and getattr(obj, "is_sdf_object", False):
        return True
    if obj.__class__.__name__ == "SDFModel":
        return True
    if hasattr(obj, "get_result_type") and callable(obj.get_result_type):
        try:
            return obj.get_result_type() == "sdf"
        except Exception:
            pass
    # An object without faces/vertices that only provides an SDF callback
    faces = getattr(obj, "faces", None)
    if (faces is None or len(faces) == 0) and (
        hasattr(obj, "signed_distance_local") or hasattr(obj, "sdf_func")
    ):
        return True
    return False


def _is_brep_object(obj: Any) -> bool:
    """Return True if obj is a BRepObject, wraps one, or is an SDFGroup evaluated via BREP."""
    if obj is None:
        return False
    if obj.__class__.__name__ == "BRepObject":
        return True
    base = getattr(obj, "_base_object", None)
    if base is not None and base.__class__.__name__ == "BRepObject":
        return True
    if hasattr(obj, "get_result_type") and callable(obj.get_result_type):
        try:
            return obj.get_result_type() == "brep"
        except Exception:
            pass
    return False


def _is_brep_capable_child(obj: Any) -> bool:
    """Return True if obj can provide a B-rep representation without falling back to SDF voxelization."""
    if obj is None or is_sdf_object(obj):
        return False
    return hasattr(obj, "to_brep") and callable(obj.to_brep)


def resolve_evaluation_path(
    op: Any,
    children: Sequence[Any],
    requested_path: Union[EvaluationPath, str, None] = None,
) -> EvaluationPath:
    """
    Universal evaluation path resolver for geometric operations and SDFGroups.

    Determines whether an operation should execute via exact Manifold3D CSG
    or Signed Distance Field (SDF) voxelization mesher.

    Rules:
    1. If requested_path is explicitly EvaluationPath.CSG or EvaluationPath.SDF, enforce it.
    2. If op specifies an explicit path (other than AUTO), use that.
    3. If AUTO:
       a. If any operand is an SDF object (is_sdf_object(c) == True), choose SDF.
       b. If the operation inherently requires SDF (e.g. smooth polynomial blends,
          chamfers, linear blend/morph, or lacks construct_manifold), choose SDF.
       c. If all operands are polygonal meshes and operation supports CSG
          (UnionOp, DifferenceOp, IntersectionOp, SolidifyOp, CavitiesOp, CompositeOp of CSG ops),
          choose CSG.
       d. Otherwise, fallback to SDF.
    """
    # 1. Explicit requested path override
    if requested_path is not None:
        p = EvaluationPath.from_value(requested_path)
        if p != EvaluationPath.AUTO:
            return p

    # 2. Explicit op path override
    op_path = getattr(op, "path", None)
    if op_path is not None:
        p = EvaluationPath.from_value(op_path)
        if p != EvaluationPath.AUTO:
            return p

    # 3. AUTO resolution:
    # Rule a: If any operand is an SDF object, choose SDF path
    if any(is_sdf_object(c) for c in children):
        return EvaluationPath.SDF

    # Rule b: If any operand is a BRepObject and all operands + op support B-rep, choose BREP path
    op_supports_brep = bool(getattr(op, "supports_brep", False))
    if op_supports_brep and children and any(_is_brep_object(c) for c in children):
        try:
            from ..brep import HAS_OCP
            if HAS_OCP and all(_is_brep_capable_child(c) for c in children):
                return EvaluationPath.BREP
        except Exception:
            pass

    # Rule c: Check if the operation supports exact CSG boolean evaluation
    op_supports_csg = False
    if hasattr(op, "supports_csg"):
        op_supports_csg = bool(op.supports_csg)
    elif isinstance(op, CompositeOp):
        op_supports_csg = all(
            getattr(sub_op, "supports_csg", False)
            for sub_op in getattr(op, "operations", [])
        ) if getattr(op, "operations", []) else False
    elif hasattr(op, "construct_manifold") and op.__class__.construct_manifold is not SDFOperation.construct_manifold:
        op_supports_csg = True

    if not op_supports_csg:
        return EvaluationPath.SDF

    # Rule c: If all operands are valid CSG children, choose CSG path
    if children and all(_is_valid_csg_child(c) for c in children):
        return EvaluationPath.CSG

    return EvaluationPath.SDF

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

    def __add__(self, other: Any) -> CompositeOp:
        """Compose two operations into a sequential CompositeOp pipeline."""
        ops: List[SDFOperation] = [self]
        if isinstance(other, CompositeOp):
            ops.extend(other.operations)
        else:
            ops.append(SDFOperation.from_op(other))
        return CompositeOp(ops)

    @classmethod
    def from_op(cls, op: Any, **kwargs) -> SDFOperation:
        """Coerce enum, string, callable, composite list/tuple, or SDFOperation into an SDFOperation instance."""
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


class CallableOp(SDFOperation):
    """Wrapper for custom callable combination functions."""
    name: str = "Custom"
    is_sharp: bool = False

    def __init__(self, func: Callable):
        self.func = func

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        return self.func(dists)


def _is_valid_csg_child(c: Any) -> bool:
    if c is None:
        return False
    if getattr(c, "vertex_count", 0) > 0:
        return True
    if hasattr(c, "_op") or hasattr(c, "construct_manifold") or hasattr(c, "children"):
        return True
    return False


class UnionOp(SDFOperation):
    """Boolean Union / Minimum: d = min(d0, d1, ...)"""
    name: str = "Union"
    is_sharp: bool = True

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("inf")
        if isinstance(dists[0], np.ndarray) and dists[0].ndim > 0:
            return np.minimum.reduce(dists)
        return float(min(dists))

    def construct_manifold(self, group: Any, parent_transform: Optional[np.ndarray] = None) -> Optional[Any]:
        import manifold3d
        from ..modeling.features import to_manifold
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
        if len(manis) == 1:
            return manis[0]
        try:
            return manifold3d.Manifold.batch_boolean(manis, manifold3d.OpType.Add)
        except Exception:
            res = manis[0]
            for m in manis[1:]:
                res = res + m
            return res

    def construct_brep(self, group: Any, parent_transform: Optional[np.ndarray] = None) -> Optional[Any]:
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
        from ..brep.brep_object import BRepObject

        valid_children = [c for c in group.children if _is_brep_capable_child(c)]
        if not valid_children:
            return None
        shapes = [c.to_brep().transformed_shape(parent_transform) for c in valid_children]
        res_shape = shapes[0]
        for s in shapes[1:]:
            algo = BRepAlgoAPI_Fuse(res_shape, s)
            algo.Build()
            if not algo.IsDone():
                raise RuntimeError("B-rep UnionOp failed")
            res_shape = algo.Shape()
        return BRepObject(res_shape, name=group.name, color=group.color, mesh_resolution=group.mesh_resolution)


UnionOperation = UnionOp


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
        from ..modeling.features import to_manifold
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
        from ..brep.brep_object import BRepObject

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


class DifferenceOp(SDFOperation):
    """Boolean Difference / Subtraction: d = max(d0, -d1, -d2, ...)"""
    name: str = "Difference"
    is_sharp: bool = True

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("inf")
        if len(dists) == 1:
            return dists[0]
        res = dists[0]
        for d in dists[1:]:
            res = np.maximum(res, -d) if isinstance(res, np.ndarray) or isinstance(d, np.ndarray) else max(res, -d)
        return res

    def construct_manifold(self, group: Any, parent_transform: Optional[np.ndarray] = None) -> Optional[Any]:
        import manifold3d
        from ..modeling.features import to_manifold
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
            res = res - m
        return res

    def construct_brep(self, group: Any, parent_transform: Optional[np.ndarray] = None) -> Optional[Any]:
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
        from ..brep.brep_object import BRepObject

        valid_children = [c for c in group.children if _is_brep_capable_child(c)]
        if not valid_children:
            return None
        shapes = [c.to_brep().transformed_shape(parent_transform) for c in valid_children]
        res_shape = shapes[0]
        for s in shapes[1:]:
            algo = BRepAlgoAPI_Cut(res_shape, s)
            algo.Build()
            if not algo.IsDone():
                raise RuntimeError("B-rep DifferenceOp failed")
            res_shape = algo.Shape()
        return BRepObject(res_shape, name=group.name, color=group.color, mesh_resolution=group.mesh_resolution)


DifferenceOperation = DifferenceOp


class SmoothUnionOp(SDFOperation):
    """Smooth Polynomial Blend Union: Smooth min with radius k (Inigo Quilez smin)."""
    name: str = "SmoothUnion"
    is_sharp: bool = False

    def __init__(self, k: float = 4.0):
        self.k = float(max(MIN_FEATURE_SIZE, k))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("inf")
        res = dists[0]
        for d in dists[1:]:
            h = np.clip(0.5 + 0.5 * (d - res) / self.k, 0.0, 1.0)
            res = (d * (1.0 - h) + res * h) - self.k * h * (1.0 - h)
        return res


class SmoothIntersectionOp(SDFOperation):
    """Smooth Polynomial Blend Intersection: Smooth max with radius k."""
    name: str = "SmoothIntersection"
    is_sharp: bool = False

    def __init__(self, k: float = 4.0):
        self.k = float(max(MIN_FEATURE_SIZE, k))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("-inf")
        res = dists[0]
        for d in dists[1:]:
            h = np.clip(0.5 - 0.5 * (d - res) / self.k, 0.0, 1.0)
            res = (d * (1.0 - h) + res * h) + self.k * h * (1.0 - h)
        return res


class SmoothDifferenceOp(SDFOperation):
    """Smooth Difference / Subtraction with blend radius k."""
    name: str = "SmoothDifference"
    is_sharp: bool = False

    def __init__(self, k: float = 4.0):
        self.k = float(max(MIN_FEATURE_SIZE, k))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("inf")
        if len(dists) == 1:
            return dists[0]
        res = dists[0]
        for d in dists[1:]:
            neg_d = -d
            h = np.clip(0.5 - 0.5 * (neg_d - res) / self.k, 0.0, 1.0)
            res = (neg_d * (1.0 - h) + res * h) + self.k * h * (1.0 - h)
        return res


class AddOp(SDFOperation):
    """Linear Field Addition: d = d0 + d1 + ..."""
    name: str = "Add"
    is_sharp: bool = False

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return 0.0
        return sum(dists)


class SubtractOp(SDFOperation):
    """Linear Field Subtraction: d = d0 - d1 - d2 - ..."""
    name: str = "Subtract"
    is_sharp: bool = False

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return 0.0
        res = dists[0]
        for d in dists[1:]:
            res = res - d
        return res


class BlendOp(SDFOperation):
    """Linear Interpolation / Morph between primary (d0) and secondary (d1) shapes."""
    name: str = "Blend"
    is_sharp: bool = False

    def __init__(self, factor: float = 0.5):
        self.factor = float(np.clip(factor, 0.0, 1.0))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("inf")
        if len(dists) == 1:
            return dists[0]
        d0, d1 = dists[0], dists[1]
        return d0 * (1.0 - self.factor) + d1 * self.factor


class XorOp(SDFOperation):
    """Symmetric Difference / XOR: d = max(min(d0, d1), -max(d0, d1))"""

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("inf")
        if len(dists) == 1:
            return dists[0]
        d0, d1 = dists[0], dists[1]
        u = np.minimum(d0, d1) if isinstance(d0, np.ndarray) or isinstance(d1, np.ndarray) else min(d0, d1)
        i = np.maximum(d0, d1) if isinstance(d0, np.ndarray) or isinstance(d1, np.ndarray) else max(d0, d1)
        return np.maximum(u, -i) if isinstance(u, np.ndarray) or isinstance(i, np.ndarray) else max(u, -i)


class ChamferUnionOp(SDFOperation):
    """Chamfer / Bevel Union: blends sharp corners at a 45-degree angle with radius r."""

    def __init__(self, r: float = 4.0):
        self.r = float(max(MIN_FEATURE_SIZE, r))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("inf")
        res = dists[0]
        for d in dists[1:]:
            u = np.minimum(res, d) if isinstance(res, np.ndarray) or isinstance(d, np.ndarray) else min(res, d)
            c = (res + d - self.r) * 0.70710678
            res = np.minimum(u, c) if isinstance(u, np.ndarray) or isinstance(c, np.ndarray) else min(u, c)
        return res


class ChamferDifferenceOp(SDFOperation):
    """Chamfer / Bevel Difference with radius r."""

    def __init__(self, r: float = 4.0):
        self.r = float(max(MIN_FEATURE_SIZE, r))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists or len(dists) == 1:
            return dists[0] if dists else float("inf")
        d0, d1 = dists[0], -dists[1]
        u = np.maximum(d0, d1) if isinstance(d0, np.ndarray) or isinstance(d1, np.ndarray) else max(d0, d1)
        c = (d0 + d1 + self.r) * 0.70710678
        return np.maximum(u, c) if isinstance(u, np.ndarray) or isinstance(c, np.ndarray) else max(u, c)


class ChamferIntersectionOp(SDFOperation):
    """Chamfer / Bevel Intersection with radius r."""

    def __init__(self, r: float = 4.0):
        self.r = float(max(MIN_FEATURE_SIZE, r))

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        if not dists:
            return float("-inf")
        res = dists[0]
        for d in dists[1:]:
            u = np.maximum(res, d) if isinstance(res, np.ndarray) or isinstance(d, np.ndarray) else max(res, d)
            c = (res + d + self.r) * 0.70710678
            res = np.maximum(u, c) if isinstance(u, np.ndarray) or isinstance(c, np.ndarray) else max(u, c)
        return res


class CavitiesOp(SDFOperation):
    """
    Extracts enclosed hollow cavity plug(s) from a hollow model or sealed group.

    Given a hollow model and optional closing/sealing objects (e.g. [hornet_base, bottom_seal]),
    detects enclosed interior negative voids and constructs the 3D solid cavity plug.
    """
    name: str = "Cavities / Plug"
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
        self._cached_mesh_sdf = None

    def __call__(self, dists: List[Union[float, np.ndarray]]) -> Union[float, np.ndarray]:
        """SDF functor stub for CavitiesOp."""
        if not dists:
            return float("inf")
        if isinstance(dists[0], np.ndarray):
            return np.full_like(dists[0], float("inf"))
        return float("inf")

    def construct_manifold(self, group: Any, parent_transform: Optional[np.ndarray] = None) -> Optional[Any]:
        import manifold3d
        from ..analysis.topology import detect_hollow_spaces
        from ..modeling.features import to_manifold

        child_M = parent_transform
        manis = [to_manifold(c, parent_transform=child_M) for c in group.children if _is_valid_csg_child(c)]
        manis = [m for m in manis if not m.is_empty()]
        if not manis:
            return manifold3d.Manifold()

        if len(manis) == 1:
            sealed_m = manis[0]
        else:
            try:
                sealed_m = manifold3d.Manifold.batch_boolean(manis, manifold3d.OpType.Add)
            except Exception:
                sealed_m = manis[0]
                for m in manis[1:]:
                    sealed_m = sealed_m + m

        mesh = sealed_m.to_mesh()
        sealed_part = CADPart(
            name=f"{group.name}_Sealed",
            vertices=np.asarray(mesh.vert_properties[:, :3], dtype=np.float32),
            faces=np.asarray(mesh.tri_verts, dtype=np.int32),
        )

        cav_infos = detect_hollow_spaces(
            sealed_part,
            axis=self.axis,
            step=self.step,
            min_volume=self.min_volume,
            min_coord=self.min_coord if math.isfinite(self.min_coord) else None,
            max_coord=self.max_coord if math.isfinite(self.max_coord) else None,
            algorithm=self.algorithm,
            auto_cap=self.auto_cap,
        )

        if not cav_infos:
            return manifold3d.Manifold()

        if self.plug_index is not None and 0 <= self.plug_index < len(cav_infos):
            selected = [cav_infos[self.plug_index]]
        else:
            selected = cav_infos

        plug_manis = []
        for c in selected:
            m = to_manifold(c.mesh)
            if not m.is_empty():
                plug_manis.append(m)

        if not plug_manis:
            return manifold3d.Manifold()
        if len(plug_manis) == 1:
            res_m = plug_manis[0]
        else:
            try:
                res_m = manifold3d.Manifold.batch_boolean(plug_manis, manifold3d.OpType.Add)
            except Exception:
                res_m = plug_manis[0]
                for m in plug_manis[1:]:
                    res_m = res_m + m

        # Initialize mesh SDF cache for exact distance queries
        try:
            from .mesh_sdf import TriangleMeshSDF
            dm = res_m.to_mesh()
            pv = np.asarray(dm.vert_properties[:, :3], dtype=np.float32)
            pf = np.asarray(dm.tri_verts, dtype=np.int32)
            self._cached_mesh_sdf = TriangleMeshSDF(pv, pf)
        except Exception:
            pass

        return res_m

    def eval_sdf(self, children: Sequence[MeshObject], point: np.ndarray) -> Union[float, np.ndarray]:
        if self._cached_mesh_sdf is not None:
            return self._cached_mesh_sdf.signed_distance(point)
        p = np.asarray(point, dtype=np.float32)
        return float("inf") if p.ndim == 1 else np.full(len(p), float("inf"), dtype=np.float32)


PlugOp = CavitiesOp
CavityOperation = CavitiesOp
PlugOperation = CavitiesOp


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
        from ..modeling.features import to_manifold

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
        from ..modeling.features import to_manifold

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

class SDFModel(MeshObject):
    """
    Procedural 3D Object defined directly by a Signed Distance Function callback.
    Uses SDFMesher (Walking / Marching Cubes) to extract its canonical mesh and normals.
    """

    @property
    def is_sdf_object(self) -> bool:
        return True

    def get_result_type(self) -> str:
        return "sdf"

    def __init__(
        self,
        sdf_func: Callable[[np.ndarray], Union[float, np.ndarray]],
        bounding_box: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
        gradient_func: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        resolution: Union[int, Tuple[int, int, int]] = 32,
        name: str = "SDFObject",
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        simplify: bool = True,
        simplifier: Optional[MeshSimplifier] = None,
        origin_mode: Union[OriginMode, str] = OriginMode.CENTER,
    ):
        self.sdf_func: Callable[[np.ndarray], Union[float, np.ndarray]] = sdf_func
        self.custom_gradient_func: Optional[Callable[[np.ndarray], np.ndarray]] = gradient_func
        self.simplify_enabled: bool = simplify
        self.simplifier: Optional[MeshSimplifier] = simplifier
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        self._z_ground_offset: float = 0.0
        min_p = np.array(bounding_box[0], dtype=np.float32)
        max_p = np.array(bounding_box[1], dtype=np.float32)
        self._approx_bbox: Tuple[np.ndarray, np.ndarray, np.ndarray] = (min_p, max_p, max_p - min_p)
        super().__init__(name=name, color=color, mesh_resolution=resolution)
        self.construct_mesh(resolution=resolution, simplify=simplify, simplifier=simplifier)

    @property
    def origin_mode(self) -> OriginMode:
        return self._origin_mode

    @origin_mode.setter
    def origin_mode(self, val: Union[OriginMode, str]) -> None:
        mode = OriginMode.from_value(val)
        if mode != self._origin_mode:
            self._origin_mode = mode
            self.construct_mesh()

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """Local signed distance evaluation in object local space."""
        if self._origin_mode == OriginMode.GROUND and getattr(self, "_z_ground_offset", 0.0) != 0.0:
            p = np.asarray(point, dtype=np.float32)
            p_eval = p.copy()
            p_eval[..., 2] -= self._z_ground_offset
            return self.sdf_func(p_eval)
        return self.sdf_func(point)

    def signed_distance_gradient_local(self, point: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """Evaluate local gradient of procedural SDF."""
        if self.custom_gradient_func is not None:
            return self.custom_gradient_func(point)
        return self.compute_numerical_gradient_local(point, eps=eps)

    def construct_mesh(
        self,
        resolution: Optional[Union[int, Tuple[int, int, int]]] = None,
        simplify: Optional[bool] = None,
        simplifier: Optional[MeshSimplifier] = None,
    ) -> None:
        """
        Extract canonical procedural mesh for the SDFModel using its bounding box and SDFMesher,
        and simplify the mesh after meshing (merges small edges, sliver triangles, and flat surfaces).
        """
        res = resolution if resolution is not None else self.mesh_resolution
        do_simplify = simplify if simplify is not None else getattr(self, "simplify_enabled", True)
        active_simplifier = simplifier if simplifier is not None else getattr(self, "simplifier", None)

        mesher = SDFMesher(default_resolution=res)
        
        verts, faces, v_norms, f_norms = mesher.mesh(
            sdf_func=self.sdf_func,
            bounding_box=self._approx_bbox,
            resolution=res,
            gradient_func=self.custom_gradient_func
        )

        if do_simplify and MeshSimplifier is not None and len(verts) > 0 and len(faces) > 0:
            res_val = res if isinstance(res, int) else max(res)
            bbox_dim = float(np.max(self._approx_bbox[2]))
            voxel_size = bbox_dim / max(1, res_val - 1)
            s = active_simplifier if active_simplifier is not None else MeshSimplifier(
                min_edge_length=max(0.4, voxel_size * 0.75),
                min_triangle_area=max(0.01, 0.15 * (voxel_size ** 2)),
                coplanar_angle_deg=2.5,
                coplanar_dist_tol=max(0.05, voxel_size * 0.2),
            )
            verts, faces = s.simplify(
                verts,
                faces,
                min_edge_length=getattr(s, "min_edge_length", max(0.4, voxel_size * 0.75)),
                min_triangle_area=getattr(s, "min_triangle_area", max(0.01, 0.15 * (voxel_size ** 2))),
            )
            self._vertices = verts
            self._faces = faces
            self._mesh_cached = True
            self.recompute_normals()
        else:
            self._vertices = verts
            self._faces = faces
            self._vertex_normals = v_norms
            self._normals = f_norms
            self._mesh_cached = True

        if self._origin_mode == OriginMode.GROUND and len(self._vertices) > 0:
            min_z = float(np.min(self._vertices[:, 2]))
            self._vertices[:, 2] -= min_z
            self._z_ground_offset = -min_z
            self.recompute_normals()
        else:
            self._z_ground_offset = 0.0

        self.invalidate_transform_cache()

    def to_brep(
        self,
        sew: bool = True,
        tolerance: float = 1e-4,
        resolution: Optional[Union[int, Tuple[int, int, int]]] = None,
    ) -> Any:
        """
        Convert this SDFModel into a faceted BRepObject by meshing the SDF at the given
        (or current) resolution and wrapping the resulting watertight mesh as a B-rep.
        """
        if resolution is not None and resolution != self.mesh_resolution:
            self.construct_mesh(resolution=resolution)
        elif not self._mesh_cached or len(self._vertices) == 0:
            self.construct_mesh()
        return super().to_brep(sew=sew, tolerance=tolerance)


# Alias for naming preference
SDFObject = SDFModel


# ==============================================================================
# SDFGroup: High-Level SDF Combination & Meshing Container
# ==============================================================================

class SDFGroup(ObjectGroup):
    """
    Composite SDF Container that combines signed distance fields of multiple child objects
    using flexible combination functors (Union, Intersection, Difference, Smooth Union, Blend, etc.)
    and synthesizes a single, watertight, seamless polygonal mesh via SDFMesher.
    """

    def __init__(
        self,
        name: str = "SDFGroup",
        objects: Optional[List[MeshObject]] = None,
        op: Union[CSGOperation, str, Callable[[List[Union[float, np.ndarray]]], Union[float, np.ndarray]], SDFOperation] = CSGOperation.UNION,
        resolution: Union[int, Tuple[int, int, int]] = 32,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        simplify: bool = True,
        simplifier: Optional[MeshSimplifier] = None,
        origin_mode: Union[OriginMode, str] = OriginMode.CENTER,
        path: Union[EvaluationPath, str] = EvaluationPath.AUTO,
        **op_kwargs
    ):
        self._mesh_resolution: Union[int, Tuple[int, int, int]] = resolution
        self.simplify_enabled: bool = simplify
        self.simplifier: Optional[MeshSimplifier] = simplifier
        self._origin_mode: OriginMode = OriginMode.from_value(origin_mode)
        self._z_ground_offset: float = 0.0
        self._path: EvaluationPath = EvaluationPath.from_value(path)
        self._evaluated_path: Optional[EvaluationPath] = None
        self._init_done: bool = False
        super().__init__(name=name, objects=objects, color=color)
        self.set_operation(op, **op_kwargs)
        self._init_done = True

    # ---------------- Hierarchical Transformation Pipeline ----------------

    def get_child_transform(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute cumulative parent transform matrix to propagate down to child objects.
        If origin_mode is GROUND, accounts for vertical ground offset so children align with the mesh.
        """
        M = combine_transforms(parent_transform, self.transform_matrix)
        if self._origin_mode == OriginMode.GROUND and getattr(self, "_z_ground_offset", 0.0) != 0.0:
            T_ground = compose_transform_matrix(
                np.array([0.0, 0.0, self._z_ground_offset], dtype=np.float32),
                np.eye(3, dtype=np.float32),
                np.array([1.0, 1.0, 1.0], dtype=np.float32),
            )
            return combine_transforms(M, T_ground)
        return M

    # ---------------- Functor & Parameter Configuration ----------------

    @property
    def mesh_resolution(self) -> Union[int, Tuple[int, int, int]]:
        return self._mesh_resolution

    @mesh_resolution.setter
    def mesh_resolution(self, val: Union[int, Tuple[int, int, int]]) -> None:
        self._mesh_resolution = val
        if getattr(self, "_init_done", False):
            self.invalidate_cache()
            self.construct_mesh()

    @property
    def resolution(self) -> Union[int, Tuple[int, int, int]]:
        return self._mesh_resolution

    @resolution.setter
    def resolution(self, val: Union[int, Tuple[int, int, int]]) -> None:
        self.mesh_resolution = val

    @property
    def path(self) -> EvaluationPath:
        """The evaluation path configuration (AUTO, CSG, SDF)."""
        return self._path

    @path.setter
    def path(self, val: Union[EvaluationPath, str]) -> None:
        p = EvaluationPath.from_value(val)
        if p != self._path:
            self._path = p
            if getattr(self, "_init_done", False):
                self.invalidate_cache()
                self.construct_mesh()

    evaluation_path = path

    @property
    def is_sdf_object(self) -> bool:
        """
        Check if this SDFGroup evaluated as an SDF object.
        Note: an SDFGroup evaluated via CSG path is an exact manifold mesh, NOT an SDF object.
        """
        if self._evaluated_path is not None:
            return self._evaluated_path == EvaluationPath.SDF
        return resolve_evaluation_path(self._op, self.children, self._path) == EvaluationPath.SDF

    def get_result_type(self) -> str:
        """
        Quick inspection method returning the type of result object: 'csg', 'sdf', or 'brep'.
        """
        if self._evaluated_path is not None:
            return self._evaluated_path.value
        return resolve_evaluation_path(self._op, self.children, self._path).value

    def to_brep(self, sew: bool = True, tolerance: float = 1e-4) -> Any:
        """
        Convert this SDFGroup into a BRepObject.
        Returns the exact B-rep boolean result if evaluated via EvaluationPath.BREP (or if all
        children and the operation support B-rep), otherwise converts the evaluated mesh.
        """
        cached = getattr(self, "_brep_object", None)
        if cached is not None:
            from ..brep.brep_object import BRepObject
            res = BRepObject(
                cached.shape,
                name=self.name,
                color=self._color,
                mesh_resolution=self.mesh_resolution,
            )
            res._transform = self._transform.copy()
            return res

        if getattr(self._op, "supports_brep", False) and self.children and all(_is_brep_capable_child(c) for c in self.children):
            try:
                brep_obj = self._op.construct_brep(self, parent_transform=None)
                if brep_obj is not None:
                    brep_obj._transform = self._transform.copy()
                    return brep_obj
            except Exception:
                pass

        return super().to_brep(sew=sew, tolerance=tolerance)

    def update_parameters(self, **kwargs) -> None:
        """Update SDFGroup parameters and regenerate mesh."""
        modified = False
        if "path" in kwargs:
            self._path = EvaluationPath.from_value(kwargs["path"])
            modified = True
        if "evaluation_path" in kwargs:
            self._path = EvaluationPath.from_value(kwargs["evaluation_path"])
            modified = True
        if "resolution" in kwargs:
            self._mesh_resolution = kwargs["resolution"]
            modified = True
        if "mesh_resolution" in kwargs:
            self._mesh_resolution = kwargs["mesh_resolution"]
            modified = True
        if "simplify" in kwargs:
            self.simplify_enabled = bool(kwargs["simplify"])
            modified = True
        if "simplify_enabled" in kwargs:
            self.simplify_enabled = bool(kwargs["simplify_enabled"])
            modified = True
        if "origin_mode" in kwargs:
            self._origin_mode = OriginMode.from_value(kwargs["origin_mode"])
            modified = True
        if "op" in kwargs:
            self.set_operation(kwargs["op"])
            modified = True
        if modified:
            self.invalidate_cache()
            self.construct_mesh()

    @property
    def origin_mode(self) -> OriginMode:
        return self._origin_mode

    @origin_mode.setter
    def origin_mode(self, val: Union[OriginMode, str]) -> None:
        mode = OriginMode.from_value(val)
        if mode != self._origin_mode:
            self._origin_mode = mode
            self.invalidate_cache()
            self.construct_mesh()

    @property
    def operation(self) -> SDFOperation:
        return self._op

    def set_operation(
        self,
        op: Union[CSGOperation, str, Callable, SDFOperation],
        **kwargs
    ) -> SDFGroup:
        """Set the operation (e.g. UnionOp(), SolidifyOp(), PlugOp(), CSGOperation.UNION, 'difference', or callable)."""
        self._op = SDFOperation.from_op(op, **kwargs)
        self.invalidate_cache()
        return self

    # ---------------- Signed Distance Function (SDF) ----------------

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Evaluate the combined signed distance field in local coordinates.
        Delegates to operation.eval_sdf(self.children, pt).
        """
        if not self.children:
            p = np.asarray(point, dtype=np.float32)
            return float("inf") if p.ndim == 1 else np.full(len(p), float("inf"), dtype=np.float32)

        pt = point
        if self._origin_mode == OriginMode.GROUND and getattr(self, "_z_ground_offset", 0.0) != 0.0:
            if isinstance(pt, np.ndarray):
                pt = pt.copy()
                pt[..., 2] -= self._z_ground_offset

        if hasattr(self._op, "eval_sdf"):
            return self._op.eval_sdf(self.children, pt)
        child_dists = [child.signed_distance(pt) for child in self.children]
        return self._op(child_dists)

    def signed_distance(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Evaluate the combined signed distance field across all children using the active functor.
        Transforms query point from world to local space, delegates to children, applies functor,
        and scales by group's scale factor.
        """
        p_loc = self.world_to_local(point)
        dist = self.signed_distance_local(p_loc)
        min_scale = float(np.min(np.abs(self._transform.scale)))
        if isinstance(dist, np.ndarray):
            return dist * min_scale
        return float(dist) * min_scale

    def signed_distance_gradient_local(self, point: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """
        Evaluate gradient of combined SDFGroup in local space.
        """
        p = np.asarray(point, dtype=np.float32)
        is_single = (p.ndim == 1)
        pts = p.reshape(-1, 3)

        dx = np.array([eps, 0.0, 0.0], dtype=np.float32)
        dy = np.array([0.0, eps, 0.0], dtype=np.float32)
        dz = np.array([0.0, 0.0, eps], dtype=np.float32)

        def eval_local_op(pt):
            return self.signed_distance_local(pt)

        d_px = np.asarray(eval_local_op(pts + dx), dtype=np.float32)
        d_nx = np.asarray(eval_local_op(pts - dx), dtype=np.float32)
        d_py = np.asarray(eval_local_op(pts + dy), dtype=np.float32)
        d_ny = np.asarray(eval_local_op(pts - dy), dtype=np.float32)
        d_pz = np.asarray(eval_local_op(pts + dz), dtype=np.float32)
        d_nz = np.asarray(eval_local_op(pts - dz), dtype=np.float32)

        gx = (d_px - d_nx) / (2.0 * eps)
        gy = (d_py - d_ny) / (2.0 * eps)
        gz = (d_pz - d_nz) / (2.0 * eps)

        grad = np.stack([gx, gy, gz], axis=-1)
        norms = np.linalg.norm(grad, axis=-1, keepdims=True)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        normalized_grad = grad / safe_norms

        return normalized_grad[0] if is_single else normalized_grad

    def construct_mesh(
        self,
        resolution: Optional[Union[int, Tuple[int, int, int]]] = None,
        simplify: Optional[bool] = None,
        simplifier: Optional[MeshSimplifier] = None,
        chunk_size: Optional[Union[int, Tuple[int, int, int]]] = None,
        workers: Optional[int] = None,
        progress: Optional[ProgressManager] = None,
    ) -> None:
        """
        Extract canonical mesh in SDFGroup's local coordinate frame,
        and simplify the mesh after meshing (merges small edges, sliver triangles, and flat surfaces).
        Supports chunked domain decomposition via chunk_size to mesh high resolutions without OOM.
        """
        res = resolution if resolution is not None else self.mesh_resolution
        do_simplify = simplify if simplify is not None else getattr(self, "simplify_enabled", True)
        active_simplifier = simplifier if simplifier is not None else getattr(self, "simplifier", None)
        pm = progress or ProgressManager.get_current()

        mesher = SDFMesher(default_resolution=res, chunk_size=chunk_size, workers=workers)

        if not self.children:
            self._vertices = np.empty((0, 3), dtype=np.float32)
            self._faces = np.empty((0, 3), dtype=np.int32)
            self._vertex_normals = np.empty((0, 3), dtype=np.float32)
            self._normals = np.empty((0, 3), dtype=np.float32)
            self._mesh_cached = True
            self.invalidate_transform_cache()
            return


        # Determine execution path using universal resolver
        active_path = resolve_evaluation_path(self._op, self.children, self._path)
        self._evaluated_path = active_path
        self._brep_object = None

        if active_path == EvaluationPath.BREP and chunk_size is None:
            try:
                brep_obj = self._op.construct_brep(self, parent_transform=None)
                if brep_obj is not None:
                    self._brep_object = brep_obj
                    self._vertices = np.array(brep_obj._vertices, dtype=np.float32, copy=True)
                    self._faces = np.array(brep_obj._faces, dtype=np.int32, copy=True)
                    self._mesh_cached = True
                    if self._origin_mode == OriginMode.GROUND and len(self._vertices) > 0:
                        min_z = float(np.min(self._vertices[:, 2]))
                        self._vertices[:, 2] -= min_z
                        self._z_ground_offset = -min_z
                    else:
                        self._z_ground_offset = 0.0
                    self.recompute_normals()
                    self.invalidate_transform_cache()
                    return
            except Exception:
                # Fallback to CSG if B-rep boolean fails
                active_path = EvaluationPath.CSG if getattr(self._op, "supports_csg", False) else EvaluationPath.SDF
                self._evaluated_path = active_path

        if active_path == EvaluationPath.CSG and chunk_size is None:
            try:
                mesh_data = self._op.construct_mesh(
                    self,
                    resolution=res,
                    simplify=do_simplify,
                    simplifier=active_simplifier,
                    chunk_size=chunk_size,
                    workers=workers,
                    progress=pm,
                )
                if mesh_data is not None and len(mesh_data[0]) > 0 and len(mesh_data[1]) > 0:
                    self._vertices = np.array(mesh_data[0], dtype=np.float32, copy=True)
                    self._faces = np.array(mesh_data[1], dtype=np.int32, copy=True)
                    self._mesh_cached = True
                    if self._origin_mode == OriginMode.GROUND and len(self._vertices) > 0:
                        min_z = float(np.min(self._vertices[:, 2]))
                        self._vertices[:, 2] -= min_z
                        self._z_ground_offset = -min_z
                    else:
                        self._z_ground_offset = 0.0

                    self.recompute_normals()
                    self.invalidate_transform_cache()
                    return
                elif getattr(self._op, "supports_csg", False):
                    self._vertices = np.empty((0, 3), dtype=np.float32)
                    self._faces = np.empty((0, 3), dtype=np.int32)
                    self._mesh_cached = True
                    self.invalidate_transform_cache()
                    return
            except Exception:
                # If CSG boolean evaluation fails, fallback to SDF mesher
                self._evaluated_path = EvaluationPath.SDF

        # Local bounding box covering all children in SDFGroup's local frame
        child_verts = [child.get_vertices(None) for child in self.children if child.vertex_count > 0]
        if child_verts:
            all_v = np.vstack(child_verts)
            op_radius = float(max(getattr(self._op, "k", 0.0), getattr(self._op, "r", 0.0)))
            pad = max(2.0, op_radius * 0.6)
            min_loc = np.min(all_v, axis=0) - pad
            max_loc = np.max(all_v, axis=0) + pad
            local_bbox = (min_loc, max_loc, max_loc - min_loc)
        else:
            local_bbox = (np.array([-30.0, -30.0, -30.0], dtype=np.float32), np.array([30.0, 30.0, 30.0], dtype=np.float32), np.array([60.0, 60.0, 60.0], dtype=np.float32))

        child_bounds = []
        for c in self.children:
            v = c.get_vertices(None) if hasattr(c, "get_vertices") else None
            if v is not None and len(v) > 0:
                child_bounds.append((np.min(v, axis=0).astype(np.float32), np.max(v, axis=0).astype(np.float32)))
            else:
                try:
                    b_min, b_max, _ = c.bounding_box
                    child_bounds.append((np.asarray(b_min, dtype=np.float32), np.asarray(b_max, dtype=np.float32)))
                except Exception:
                    child_bounds.append((np.full(3, -1e5, dtype=np.float32), np.full(3, 1e5, dtype=np.float32)))

        child_mins = np.array([b[0] for b in child_bounds], dtype=np.float32)
        child_maxs = np.array([b[1] for b in child_bounds], dtype=np.float32)
        op_radius = float(max(getattr(self._op, "k", 0.0), getattr(self._op, "r", 0.0)))
        margin = max(2.0, op_radius * 1.5 + 2.0)
        children_list = list(self.children)

        class SDFGroupChunkEvaluator:
            """SDF evaluator with vectorized AABB broadphase child pruning per chunk."""
            supports_chunk_bbox = True

            def __init__(self, children, op, c_mins, c_maxs, marg):
                self.children = children
                self.op = op
                self.c_mins = c_mins
                self.c_maxs = c_maxs
                self.marg = marg

            def __call__(self, p, chunk_bbox=None):
                p_arr = np.asarray(p, dtype=np.float32)
                if not self.children:
                    return np.full(len(p_arr), float("inf"), dtype=np.float32)
                if chunk_bbox is not None and len(self.children) > 4:
                    c_min, c_max = chunk_bbox
                    delta = np.maximum(0.0, np.maximum(c_min - self.c_maxs, self.c_mins - c_max))
                    dists = np.linalg.norm(delta, axis=1)
                    active_mask = dists <= self.marg
                    active_children = [c for c, m in zip(self.children, active_mask) if m]
                    if not active_children:
                        return np.full(len(p_arr), 100.0, dtype=np.float32)
                    child_dists = [c.signed_distance(p_arr) for c in active_children]
                    return self.op(child_dists)
                else:
                    child_dists = [c.signed_distance(p_arr) for c in self.children]
                    return self.op(child_dists)

        local_sdf = SDFGroupChunkEvaluator(children_list, self._op, child_mins, child_maxs, margin)

        verts, faces, v_norms, f_norms = mesher.mesh(
            sdf_func=local_sdf,
            bounding_box=local_bbox,
            resolution=res,
            gradient_func=self.signed_distance_gradient_local,
            chunk_size=chunk_size,
            workers=workers,
            progress=pm,
        )

        if do_simplify and MeshSimplifier is not None and len(verts) > 0 and len(faces) > 0:
            if isinstance(res, (int, float)):
                res_val = int(res)
            elif isinstance(res, (tuple, list)) and len(res) > 0:
                res_val = max(res)
            else:
                res_val = 32
            bbox_dim = float(np.max(local_bbox[2]))
            voxel_size = bbox_dim / max(1, res_val - 1)
            s = active_simplifier if active_simplifier is not None else MeshSimplifier(
                min_edge_length=max(0.4, voxel_size * 0.75),
                min_triangle_area=max(0.01, 0.15 * (voxel_size ** 2)),
                coplanar_angle_deg=2.5,
                coplanar_dist_tol=max(0.05, voxel_size * 0.2),
            )
            verts, faces = s.simplify(
                verts,
                faces,
                min_edge_length=getattr(s, "min_edge_length", max(0.4, voxel_size * 0.75)),
                min_triangle_area=getattr(s, "min_triangle_area", max(0.01, 0.15 * (voxel_size ** 2))),
                progress=pm,
            )

            if verts is None:
                verts = np.empty((0, 3), dtype=np.float32)
            if faces is None:
                faces = np.empty((0, 3), dtype=np.int32)
            self._vertices = verts
            self._faces = faces
            self._mesh_cached = True
            self.recompute_normals()
        else:
            if verts is None:
                verts = np.empty((0, 3), dtype=np.float32)
            if faces is None:
                faces = np.empty((0, 3), dtype=np.int32)
            if v_norms is None:
                v_norms = np.empty((0, 3), dtype=np.float32)
            if f_norms is None:
                f_norms = np.empty((0, 3), dtype=np.float32)
            self._vertices = verts
            self._faces = faces
            self._vertex_normals = v_norms
            self._normals = f_norms
            self._mesh_cached = True

        if self._origin_mode == OriginMode.GROUND and self._vertices is not None and len(self._vertices) > 0:
            min_z = float(np.min(self._vertices[:, 2]))
            self._vertices[:, 2] -= min_z
            self._z_ground_offset = -min_z
            self.recompute_normals()
        else:
            self._z_ground_offset = 0.0

        self.invalidate_transform_cache()
        self._cached_bbox = None
        self._cached_world_verts = None
        self._cached_faces = None
        self._cached_normals = None
        self._cached_vertex_normals = None
        self._cached_face_colors = None
        self._cached_surface_area = None
        self._cached_volume = None
        self._cached_face_count = None
        self._cached_vertex_count = None

    def recompute_normals(self) -> None:
        """Calculate canonical unit face and vertex normal vectors on local SDF mesh."""
        MeshObject.recompute_normals(self)
        for child in self.children:
            if child is not None and hasattr(child, "recompute_normals"):
                child.recompute_normals()

    def get_vertices(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        if self._vertices is None or not self._mesh_cached:
            self.construct_mesh()
        return MeshObject.get_vertices(self, parent_transform)

    def get_normals(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        if self._normals is None or not self._mesh_cached:
            self.construct_mesh()
        return MeshObject.get_normals(self, parent_transform)

    def get_vertex_normals(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        if self._vertex_normals is None or not self._mesh_cached:
            self.construct_mesh()
        return MeshObject.get_vertex_normals(self, parent_transform)

    def get_faces(self, offset: int = 0) -> np.ndarray:
        if self._faces is None or not self._mesh_cached:
            self.construct_mesh()
        return MeshObject.get_faces(self, offset)

    @property
    def vertex_count(self) -> int:
        if not self._mesh_cached or self._vertices is None:
            self.construct_mesh()
        return len(self._vertices) if self._vertices is not None else 0

    @property
    def face_count(self) -> int:
        if not self._mesh_cached or self._faces is None:
            self.construct_mesh()
        return len(self._faces) if self._faces is not None else 0

    @property
    def bounding_box(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Bounding box of synthesized CSG mesh in world space: (min_xyz, max_xyz, size_xyz).
        """
        if self._cached_bbox is not None:
            return self._cached_bbox
        verts = self.get_vertices()
        if len(verts) == 0:
            zeros = np.zeros(3, dtype=np.float32)
            self._cached_bbox = (zeros, zeros, zeros)
            return self._cached_bbox
        min_xyz = np.min(verts, axis=0)
        max_xyz = np.max(verts, axis=0)
        size_xyz = max_xyz - min_xyz
        self._cached_bbox = (min_xyz, max_xyz, size_xyz)
        return self._cached_bbox

    @property
    def centroid(self) -> np.ndarray:
        """Centroid of synthesized CSG mesh bounding box in world space."""
        min_xyz, max_xyz, _ = self.bounding_box
        return (min_xyz + max_xyz) / 2.0

    @property
    def surface_area(self) -> float:
        """Total surface area of the synthesized CSG mesh."""
        return MeshObject.surface_area.fget(self)

    @property
    def volume(self) -> float:
        """Total enclosed volume of the synthesized CSG mesh."""
        return MeshObject.volume.fget(self)

    @property
    def face_colors(self) -> np.ndarray:
        """Array of (N_faces, 4) colors corresponding to synthesized CSG mesh faces."""
        if self._cached_face_colors is not None:
            return self._cached_face_colors.copy()
        faces = self.get_faces()
        if len(faces) == 0:
            res = np.empty((0, 4), dtype=np.uint8)
        else:
            res = np.tile(np.array(self.color, dtype=np.uint8), (len(faces), 1))
        self._cached_face_colors = res
        return res.copy()

    def to_mesh_object(self, name: Optional[str] = None) -> MeshObject:
        """Export the constructed merged SDF mesh as a standalone MeshObject."""
        if not self._mesh_cached or len(self._vertices) == 0:
            self.construct_mesh()
        obj_name = name or f"{self.name}_Mesh"
        mesh_obj = MeshObject(
            name=obj_name,
            vertices=self._vertices.copy(),
            faces=self._faces.copy(),
            color=self.color
        )
        if self._normals is not None and len(self._normals) > 0:
            mesh_obj._normals = self._normals.copy()
        if self._vertex_normals is not None and len(self._vertex_normals) > 0:
            mesh_obj._vertex_normals = self._vertex_normals.copy()
        mesh_obj.transform_matrix = self.transform_matrix.copy()
        return mesh_obj


# Alias for naming preference
SDFObjectsGroup = SDFGroup


# ==============================================================================
# Helper Functions: Extract Scene Objects & Merge to SDFGroup
# ==============================================================================

def extract_leaf_objects(
    root: Union[MeshObject, Sequence[MeshObject]],
    parent_transform: Optional[np.ndarray] = None
) -> List[MeshObject]:
    """
    Recursively extract all leaf MeshObjects with accumulated world transforms.
    Ensures that when leaf objects are gathered into a new SDFGroup, their positions,
    orientations, and scales exactly match their scene positions.
    """
    if isinstance(root, (list, tuple)):
        result = []
        for item in root:
            result.extend(extract_leaf_objects(item, parent_transform))
        return result

    current_transform = combine_transforms(parent_transform, root.transform_matrix)

    # If it's a leaf object (has no children or empty children)
    if not hasattr(root, "children") or not root.children:
        leaf_copy = copy.copy(root)
        leaf_copy.transform_matrix = current_transform
        return [leaf_copy]

    # If it's a group, recurse over children
    leaves = []
    for child in root.children:
        leaves.extend(extract_leaf_objects(child, current_transform))
    return leaves


def merge_to_sdf_group(
    model: Union[MeshObject, Sequence[MeshObject]],
    op: Union[CSGOperation, str, Callable] = CSGOperation.UNION,
    voxel_size: Optional[float] = 1.0,
    resolution: Optional[Union[int, Tuple[int, int, int]]] = None,
    k: float = 4.0,
    simplify: bool = True,
    simplifier: Optional[MeshSimplifier] = None,
    origin_mode: Optional[Union[OriginMode, str]] = None,
    name: str = "SDF_Merged_Group",
    color: Optional[Tuple[int, int, int, int]] = None,
    chunk_size: Optional[Union[int, Tuple[int, int, int]]] = None,
    workers: Optional[int] = None,
    verbose: bool = True,
    progress: Optional[ProgressManager] = None,
    **op_kwargs
) -> SDFGroup:
    """
    Extract all objects from a scene or hierarchy, combine them into an SDFGroup,
    and construct a single, watertight, seamless polygonal mesh using CSG SDF evaluation.

    Args:
        model: Scene model, ObjectGroup, SDFGroup, or sequence of MeshObjects.
        op: CSG operation (CSGOperation.UNION, CSGOperation.SMOOTH_UNION, DIFFERENCE, etc.). Default: UNION.
        voxel_size: Sampling grid step size in millimeters (e.g. 1.0, 0.5, 2.0 mm).
                    Automatically derives anisotropic (nx, ny, nz) grid resolution from bounding box.
        resolution: Optional explicit grid resolution override (e.g. 48 or (48, 48, 32)). Overrides voxel_size if set.
        k: Smooth blend radius or chamfer radius in mm (passed to smooth/chamfer operators). Default: 4.0 mm.
        simplify: Whether to decimate/clean the resulting mesh via MeshSimplifier. Default: True.
        simplifier: Optional custom MeshSimplifier instance.
        origin_mode: 'ground' (flush on Z=0) or 'center'. Inherits from active model if None.
        name: Name for the resulting SDFGroup.
        color: Optional RGBA color tuple. Inherits from model if None.
        chunk_size: Optional chunk block dimension (e.g. 64) for memory-bounded meshing.
        workers: Optional number of worker threads for parallel chunk meshing (default: CPU count up to 8).
        verbose: If True, prints diagnostic information.
        **op_kwargs: Additional parameters passed to the SDF functor.

    Returns:
        Constructed SDFGroup containing the single merged mesh.
    """
    # 1. Resolve operation
    csg_op = CSGOperation.from_value(op) if isinstance(op, (str, CSGOperation)) else op
    if isinstance(csg_op, CSGOperation):
        functor = SDFOps.from_name(csg_op, k=k, r=k, **op_kwargs)
    elif callable(csg_op):
        functor = csg_op
    else:
        functor = UnionOp()

    # 2. Extract objects with world transforms
    leaves = extract_leaf_objects(model)
    if not leaves:
        leaves = [model] if isinstance(model, MeshObject) else list(model)

    # 3. Resolve origin mode and color
    if origin_mode is not None:
        act_origin_mode = OriginMode.from_value(origin_mode)
    elif hasattr(model, "origin_mode"):
        act_origin_mode = OriginMode.from_value(getattr(model, "origin_mode"))
    elif len(leaves) > 0 and hasattr(leaves[0], "origin_mode"):
        act_origin_mode = OriginMode.from_value(getattr(leaves[0], "origin_mode"))
    else:
        act_origin_mode = OriginMode.GROUND

    act_color = color or (getattr(model, "color", (200, 200, 210, 255)) if isinstance(model, MeshObject) else (200, 200, 210, 255))

    # 4. Resolve grid resolution (from voxel_size in mm or explicit resolution)
    if resolution is not None:
        act_res = resolution
    elif voxel_size is not None and float(voxel_size) > 0:
        vs = float(voxel_size)
        child_verts = [leaf.get_vertices(None) for leaf in leaves if leaf.vertex_count > 0]
        if child_verts:
            all_v = np.vstack(child_verts)
            op_radius = float(max(k, getattr(functor, "k", 0.0), getattr(functor, "r", 0.0)))
            pad = max(2.0, op_radius * 0.6)
            min_loc = np.min(all_v, axis=0) - pad
            max_loc = np.max(all_v, axis=0) + pad
            bbox_size = max_loc - min_loc
        else:
            bbox_size = np.array([60.0, 60.0, 60.0], dtype=np.float32)

        nx = max(8, min(4096, int(round(float(bbox_size[0]) / vs)) + 1))
        ny = max(8, min(4096, int(round(float(bbox_size[1]) / vs)) + 1))
        nz = max(8, min(4096, int(round(float(bbox_size[2]) / vs)) + 1))
        act_res = (nx, ny, nz)
    else:
        act_res = 48

    if verbose:
        op_label = csg_op.value if isinstance(csg_op, CSGOperation) else getattr(functor, "__name__", "custom")
        print(f"[merge_to_sdf_group] Collected {len(leaves)} objects into SDFGroup.")
        print(f"                     CSG Op: {op_label}, Grid Res: {act_res}, Origin: {act_origin_mode.value}")

    # 5. Create SDFGroup and construct the single merged mesh via SDF meshing
    path = op_kwargs.pop("path", EvaluationPath.SDF)
    group = SDFGroup(
        name=name,
        objects=leaves,
        op=functor,
        resolution=act_res,
        color=act_color,
        simplify=simplify,
        simplifier=simplifier,
        origin_mode=act_origin_mode,
        path=path,
        **op_kwargs
    )
    group.construct_mesh(
        resolution=act_res,
        simplify=simplify,
        simplifier=simplifier,
        chunk_size=chunk_size,
        workers=workers,
        progress=progress,
    )

    if verbose:
        print(f"[merge_to_sdf_group] Successfully merged into single mesh: {group.face_count:,} faces, {group.vertex_count:,} verts.")

    return group


__all__ = [
    "SDFOperation",
    "OperationBase",
    "CallableOp",
    "UnionOp",
    "UnionOperation",
    "IntersectionOp",
    "IntersectionOperation",
    "DifferenceOp",
    "DifferenceOperation",
    "SolidifyOp",
    "SolidifyOperation",
    "CavitiesOp",
    "CavityOperation",
    "PlugOp",
    "PlugOperation",
    "SmoothUnionOp",
    "SmoothIntersectionOp",
    "SmoothDifferenceOp",
    "AddOp",
    "SubtractOp",
    "BlendOp",
    "XorOp",
    "ChamferUnionOp",
    "ChamferDifferenceOp",
    "ChamferIntersectionOp",
    "SDFOps",
    "SDFModel",
    "SDFObject",
    "SDFGroup",
    "SDFObjectsGroup",
    "OriginMode",
    "CSGOperation",
    "extract_leaf_objects",
    "merge_to_sdf_group",
]
