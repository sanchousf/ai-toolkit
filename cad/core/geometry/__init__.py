"""
Core Geometry Subpackage.
Provides 3D spatial entities, scene graph hierarchy, transforms, enums, and STL I/O.
"""

from .enums import OriginMode, CSGOperation, DecimateMethod, SimplifierBackend, CavityAlgorithm
from .transform import (
    quat_to_matrix,
    matrix_to_quat,
    euler_to_matrix,
    matrix_to_euler,
    axis_angle_to_matrix,
    compose_transform_matrix,
    combine_transforms,
    normalize_vector,
    local_to_world,
    world_to_local,
    transform_normals,
)
from .vector import Vector3, Axis
from .stl_helper import STLHelper
from .object import (
    MeshObject,
    ObjectGroup,
    ObjectsGroup,
    CADPart,
    CADAssembly,
)
from .file_model import (
    FileModel,
    MeshFileModel,
    SceneFileModel,
    FileGroupModel,
    FileObject,
    MeshFileObject,
    SceneModel,
    SceneObject,
    FileGroup,
)

__all__ = [
    "OriginMode",
    "CSGOperation",
    "CavityAlgorithm",
    "DecimateMethod",
    "SimplifierBackend",
    "quat_to_matrix",
    "matrix_to_quat",
    "euler_to_matrix",
    "matrix_to_euler",
    "axis_angle_to_matrix",
    "compose_transform_matrix",
    "combine_transforms",
    "normalize_vector",
    "local_to_world",
    "world_to_local",
    "transform_normals",
    "STLHelper",
    "MeshObject",
    "ObjectGroup",
    "ObjectsGroup",
    "CADPart",
    "CADAssembly",
    "FileModel",
    "MeshFileModel",
    "SceneFileModel",
    "FileGroupModel",
    "FileObject",
    "MeshFileObject",
    "SceneModel",
    "SceneObject",
    "FileGroup",
    "Vector3",
    "Axis",
]

