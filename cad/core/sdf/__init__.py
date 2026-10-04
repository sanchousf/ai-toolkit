"""
Core SDF Subpackage.
Provides Signed Distance Field models, CSG operators, smooth blending, and SDF mesher.
"""

from .sdf_mesher import SDFMesher
from .sdf import (
    SDFModel,
    SDFObject,
    SDFGroup,
    SDFObjectsGroup,
    SDFOperation,
    SDFOps,
    UnionOp,
    IntersectionOp,
    DifferenceOp,
    SmoothUnionOp,
    SmoothIntersectionOp,
    SmoothDifferenceOp,
    AddOp,
    SubtractOp,
    BlendOp,
    XorOp,
    ChamferUnionOp,
    ChamferDifferenceOp,
    ChamferIntersectionOp,
    merge_to_sdf_group,
    extract_leaf_objects,
)
from .mesh_sdf import TriangleMeshSDF, compute_mesh_sdf

__all__ = [
    "SDFMesher",
    "TriangleMeshSDF",
    "compute_mesh_sdf",
    "SDFModel",
    "SDFObject",
    "SDFGroup",
    "SDFObjectsGroup",
    "SDFOperation",
    "SDFOps",
    "UnionOp",
    "IntersectionOp",
    "DifferenceOp",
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
    "merge_to_sdf_group",
    "extract_leaf_objects",
]

