"""
CAD Core Numerical and Geometric Constants.

Provides centralized, semantic constants for tolerances, boundary clamping,
numerical gradient estimation, and CSG operation thresholds.
"""

# Default tolerance for geometric comparisons, planar coincidences, and raycasting bounds (in mm)
GEOMETRIC_TOLERANCE: float = 1e-4

# Minimum allowable dimension, radius, or thickness to prevent degenerate geometry and division-by-zero
MIN_FEATURE_SIZE: float = 1e-4

# Threshold above which CSG boolean operations activate smooth SDF blending rather than sharp booleans
BLEND_EPSILON: float = 1e-4

# Default finite-difference step size for numerical SDF gradient and normal approximations
DEFAULT_GRADIENT_EPS: float = 1e-4

# Generic floating-point comparison epsilon
EPSILON: float = 1e-4

__all__ = [
    "GEOMETRIC_TOLERANCE",
    "MIN_FEATURE_SIZE",
    "BLEND_EPSILON",
    "DEFAULT_GRADIENT_EPS",
    "EPSILON",
]

