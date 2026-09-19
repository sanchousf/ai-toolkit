"""
Core Common Utilities Subpackage.
Provides progress tracking and shared utilities.
"""

from .progress import ProgressManager, NullProgress, ProgressCallback
from .constants import (
    GEOMETRIC_TOLERANCE,
    MIN_FEATURE_SIZE,
    BLEND_EPSILON,
    DEFAULT_GRADIENT_EPS,
    EPSILON,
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

__all__ = [
    "ProgressManager",
    "NullProgress",
    "ProgressCallback",
    "GEOMETRIC_TOLERANCE",
    "MIN_FEATURE_SIZE",
    "BLEND_EPSILON",
    "DEFAULT_GRADIENT_EPS",
    "EPSILON",
    "CADDomainError",
    "CADSceneError",
    "CADGeometryError",
    "CADUIError",
    "CADAssemblyError",
    "CADExportError",
    "extract_location_from_exc",
]


