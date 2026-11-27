"""
Core Common Utilities Subpackage.
Provides progress tracking and shared utilities.
"""

from .progress import ProgressManager, NullProgress, ProgressCallback
from .undo import UndoEntry, UndoManager
from .constants import (
    GEOMETRIC_TOLERANCE,
    MIN_FEATURE_SIZE,
    MIN_DIMENSION,
    MIN_PRIMITIVE_DIMENSION,
    BLEND_EPSILON,
    DEFAULT_GRADIENT_EPS,
    EPSILON,
    DEFAULT_BUILD_PLATE_SIZE,
    DEFAULT_GRID_STEP,
    DEFAULT_GRID_DIVISIONS,
    DEFAULT_AXES_LENGTH,
    ADAPTIVE_GRID_DISTANCE_THRESHOLD,
    ADAPTIVE_GRID_SCALE_FACTOR,
    ADAPTIVE_AXES_SCALE_FACTOR,
    MIN_ADAPTIVE_GRID_SIZE,
    MIN_ADAPTIVE_AXES_LENGTH,
    DEFAULT_CAD_COLOR,
    VIEWPORT_BG_COLOR,
    DEFAULT_CAMERA_FOV,
    DEFAULT_CAMERA_YAW_DEG,
    DEFAULT_CAMERA_PITCH_DEG,
    DEFAULT_CAMERA_NEAR_CLIP,
    DEFAULT_CAMERA_FAR_CLIP,
    DEFAULT_CAMERA_ZOOM_IN_FACTOR,
    DEFAULT_CAMERA_ZOOM_OUT_FACTOR,
)

from .errors import (
    CADDomainError,
    CADSceneError,
    CADGeometryError,
    CADUIError,
    CADAssemblyError,
    CADExportError,
    extract_location_from_exc,
)
from .color import normalize_color
from .capabilities import (
    is_blender_installed,
    get_blender_info,
    is_remesh_installed,
    get_remesh_info,
    get_installed_capabilities,
    get_all_capabilities,
    get_available_formats,
)

__all__ = [
    "normalize_color",
    "is_blender_installed",
    "get_blender_info",
    "is_remesh_installed",
    "get_remesh_info",
    "get_installed_capabilities",
    "get_all_capabilities",
    "get_available_formats",
    "ProgressManager",
    "NullProgress",
    "ProgressCallback",
    "UndoEntry",
    "UndoManager",
    "GEOMETRIC_TOLERANCE",
    "MIN_FEATURE_SIZE",
    "MIN_DIMENSION",
    "MIN_PRIMITIVE_DIMENSION",
    "BLEND_EPSILON",
    "DEFAULT_GRADIENT_EPS",
    "EPSILON",
    "DEFAULT_BUILD_PLATE_SIZE",
    "DEFAULT_GRID_STEP",
    "DEFAULT_GRID_DIVISIONS",
    "DEFAULT_AXES_LENGTH",
    "ADAPTIVE_GRID_DISTANCE_THRESHOLD",
    "ADAPTIVE_GRID_SCALE_FACTOR",
    "ADAPTIVE_AXES_SCALE_FACTOR",
    "MIN_ADAPTIVE_GRID_SIZE",
    "MIN_ADAPTIVE_AXES_LENGTH",
    "DEFAULT_CAD_COLOR",
    "VIEWPORT_BG_COLOR",
    "DEFAULT_CAMERA_FOV",
    "DEFAULT_CAMERA_YAW_DEG",
    "DEFAULT_CAMERA_PITCH_DEG",
    "DEFAULT_CAMERA_NEAR_CLIP",
    "DEFAULT_CAMERA_FAR_CLIP",
    "DEFAULT_CAMERA_ZOOM_IN_FACTOR",
    "DEFAULT_CAMERA_ZOOM_OUT_FACTOR",
    "CADDomainError",
    "CADSceneError",
    "CADGeometryError",
    "CADUIError",
    "CADAssemblyError",
    "CADExportError",
    "extract_location_from_exc",
]


