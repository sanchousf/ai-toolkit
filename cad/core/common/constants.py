"""
CAD Core Numerical and Geometric Constants.

Provides centralized, semantic constants for tolerances, boundary clamping,
numerical gradient estimation, and CSG operation thresholds.
"""

from __future__ import annotations
from typing import Tuple

# Default tolerance for geometric comparisons, planar coincidences, and raycasting bounds (in mm)
GEOMETRIC_TOLERANCE: float = 1e-4

# Minimum allowable dimension, radius, or thickness to prevent degenerate geometry and division-by-zero (in mm)
MIN_FEATURE_SIZE: float = 1e-4

# Global minimum allowable primitive dimension, radius, or thickness
MIN_DIMENSION: float = MIN_FEATURE_SIZE
MIN_PRIMITIVE_DIMENSION: float = MIN_FEATURE_SIZE

# Threshold above which CSG boolean operations activate smooth SDF blending rather than sharp booleans
BLEND_EPSILON: float = 1e-4

# Default finite-difference step size for numerical SDF gradient and normal approximations
DEFAULT_GRADIENT_EPS: float = 1e-4

# Generic floating-point comparison epsilon
EPSILON: float = 1e-4

# Default 3D printer build plate dimensions and grid spacing (in mm)
DEFAULT_BUILD_PLATE_SIZE: float = 220.0
DEFAULT_GRID_STEP: float = 20.0
DEFAULT_GRID_DIVISIONS: int = 10

# Default coordinate axes display length (in mm)
DEFAULT_AXES_LENGTH: float = 35.0

# Viewport adaptive camera distance threshold and scale factors for small/meter-scale models
ADAPTIVE_GRID_DISTANCE_THRESHOLD: float = 15.0
ADAPTIVE_GRID_SCALE_FACTOR: float = 2.0
ADAPTIVE_AXES_SCALE_FACTOR: float = 0.3
MIN_ADAPTIVE_GRID_SIZE: float = 0.2
MIN_ADAPTIVE_AXES_LENGTH: float = 0.05

# Visual and color defaults
DEFAULT_CAD_COLOR: Tuple[int, int, int, int] = (180, 195, 215, 255)
VIEWPORT_BG_COLOR: Tuple[int, int, int, int] = (22, 25, 32, 255)

# Camera defaults and framing constants
DEFAULT_CAMERA_FOV: float = 45.0
DEFAULT_CAMERA_YAW_DEG: float = 35.0
DEFAULT_CAMERA_PITCH_DEG: float = 30.0
DEFAULT_CAMERA_NEAR_CLIP: float = 0.1
DEFAULT_CAMERA_FAR_CLIP: float = 3000.0
DEFAULT_CAMERA_ZOOM_IN_FACTOR: float = 0.88
DEFAULT_CAMERA_ZOOM_OUT_FACTOR: float = 1.14

__all__ = [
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
]

