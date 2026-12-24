"""
SDF Evaluation Path & Scene Graph Helpers.
Provides inspection, evaluation path resolution, and group-merging utilities.
"""

from __future__ import annotations
import copy
from typing import Tuple, Optional, List, Union, Callable, Any, Sequence, TYPE_CHECKING
import numpy as np

from ..geometry.object import MeshObject
from ..geometry.enums import OriginMode, CSGOperation, EvaluationPath
from ..geometry.transform import combine_transforms
from ..modeling.remesh import MeshSimplifier
from ..common.progress import ProgressManager

if TYPE_CHECKING:
    from .sdf_group import SDFGroup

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
            from .sdf_model import SDFModel
            rt = obj.get_result_type()
            return isinstance(rt, type) and issubclass(rt, SDFModel)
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
            from ..brep.brep_object import BRepObject
            rt = obj.get_result_type()
            return isinstance(rt, type) and issubclass(rt, BRepObject)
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
    else:
        from .sdf_operations.base import SDFOperation
        from .sdf_operations.composite import CompositeOp
        if isinstance(op, CompositeOp):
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


def _is_valid_csg_child(c: Any) -> bool:
    if c is None:
        return False
    if getattr(c, "vertex_count", 0) > 0:
        return True
    if hasattr(c, "_op") or hasattr(c, "construct_manifold") or hasattr(c, "children"):
        return True
    return False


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
    **op_kwargs: Any,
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
        **op_kwargs (Any): Additional parameters passed to the SDF functor.

    Returns:
        Constructed SDFGroup containing the single merged mesh.
    """
    from .sdf_operations.registry import SDFOps
    from .sdf_operations.union import UnionOp
    from .sdf_group import SDFGroup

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
    "is_sdf_object",
    "_is_brep_object",
    "_is_brep_capable_child",
    "_is_valid_csg_child",
    "resolve_evaluation_path",
    "extract_leaf_objects",
    "merge_to_sdf_group",
]
