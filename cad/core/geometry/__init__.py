"""
Core Geometry Subpackage.
Provides 3D spatial entities, scene graph hierarchy, transforms, enums, and STL I/O.
"""

from .enums import (
    OriginMode,
    CSGOperation,
    DecimateMethod,
    SimplifierBackend,
    CavityAlgorithm,
    EulerOrder,
    DEFAULT_EULER_ORDER,
)
from .transform import (
    Transform,
    quat_to_matrix,
    matrix_to_quat,
    quat_multiply,
    quat_conjugate,
    quat_inverse,
    quat_slerp,
    quat_nlerp,
    quat_to_dual_quat,
    dual_quat_to_quat_and_trans,
    dual_quat_transform_point,
    quat_to_euler,
    euler_to_quat,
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
from .part import CADPart, CADAssembly
from .object import (
    MeshObject,
    ObjectGroup,
    ObjectsGroup,
)
from .bone import (
    Bone,
    DEFAULT_BONE_COLOR,
    DEFAULT_SELECTED_BONE_COLOR,
    DEFAULT_JOINT_COLOR,
)
from .skinning import (
    SkinBinding,
    SkinMethod,
    SkinnedMesh,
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
    "EulerOrder",
    "DEFAULT_EULER_ORDER",
    "Transform",
    "quat_to_matrix",
    "matrix_to_quat",
    "quat_multiply",
    "quat_conjugate",
    "quat_inverse",
    "quat_slerp",
    "quat_nlerp",
    "quat_to_dual_quat",
    "dual_quat_to_quat_and_trans",
    "dual_quat_transform_point",
    "SkinMethod",
    "quat_to_euler",
    "euler_to_quat",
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
    "Bone",
    "SkinBinding",
    "SkinMethod",
    "SkinnedMesh",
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

