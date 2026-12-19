"""
Core Primitives Subpackage.
Provides parametric 3D solids, polylines, and 3D text models.
"""

from .polyline import PolylineModel, PolylineObject
from .text import (
    TextModel,
    TextObject,
    get_available_fonts,
    resolve_font_path,
    get_system_fonts_map,
    get_system_font_directories,
)
from ..common.constants import MIN_DIMENSION, MIN_PRIMITIVE_DIMENSION
from .box import BoxModel
from .rounded_box import RoundedBoxModel
from .sphere import SphereModel
from .cylinder import CylinderModel
from .capsule import CapsuleModel
from .cone import ConeModel
from .torus import TorusModel
from .wedge import WedgeModel
from .regular_prism import RegularPrismModel
from .heightfield import (
    HeightfieldModel,
)
from ..geometry.file_model import (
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
    "BoxModel",
    "RoundedBoxModel",
    "SphereModel",
    "CylinderModel",
    "CapsuleModel",
    "ConeModel",
    "TorusModel",
    "WedgeModel",
    "RegularPrismModel",
    "HeightfieldModel",
    "MIN_DIMENSION",
    "MIN_PRIMITIVE_DIMENSION",
    "PolylineModel",
    "PolylineObject",
    "TextModel",
    "TextObject",
    "FileModel",
    "MeshFileModel",
    "SceneFileModel",
    "FileGroupModel",
    "FileObject",
    "MeshFileObject",
    "SceneModel",
    "SceneObject",
    "FileGroup",
    "get_available_fonts",
    "resolve_font_path",
    "get_system_fonts_map",
    "get_system_font_directories",
]

