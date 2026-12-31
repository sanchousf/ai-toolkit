"""
3D Scalar-Field Differential Geometry & Optimization Math Library.

Organized into focused submodules:
- ``fields``   : ``ScalarField3D``, ``CallableScalarField``, ``GridScalarField`` (including ``from_occupancy_sdf``).
- ``calculus`` : ``gradient``, ``hessian``, ``laplacian``, ``directional_derivative``.
- ``eigen``    : ``eigen_symmetric_3x3``, ``ShapeType``, ``LocalShapeInfo``, ``classify_local_shape``, ``multiscale_hessian_shape``.
- ``optimize`` : ``gradient_descent``, ``gradient_ascent``, ``minimize_scipy``, ``descend_to_medial_ridge``.
"""

from __future__ import annotations

from .calculus import directional_derivative, gradient, hessian, laplacian
from .eigen import (
    EigenDecomposition3D,
    LocalShapeInfo,
    ShapeType,
    classify_local_shape,
    eigen_symmetric_3x3,
    multiscale_hessian_shape,
    orthonormal_basis_from_normal,
)
from .fields import (
    ArrayLike3,
    CallableScalarField,
    FieldLike,
    GridScalarField,
    ScalarField3D,
    ScalarFn,
    as_scalar_field,
    normalize_points_3d,
)
from .optimize import (
    ConstraintFn,
    OptimizationResult,
    ProjectorFn,
    descend_to_medial_ridge,
    gradient_ascent,
    gradient_descent,
    minimize_scipy,
)

__all__ = [
    "ArrayLike3",
    "CallableScalarField",
    "ConstraintFn",
    "EigenDecomposition3D",
    "FieldLike",
    "GridScalarField",
    "LocalShapeInfo",
    "OptimizationResult",
    "ProjectorFn",
    "ScalarField3D",
    "ScalarFn",
    "ShapeType",
    "as_scalar_field",
    "classify_local_shape",
    "descend_to_medial_ridge",
    "directional_derivative",
    "eigen_symmetric_3x3",
    "gradient",
    "gradient_ascent",
    "gradient_descent",
    "hessian",
    "laplacian",
    "minimize_scipy",
    "multiscale_hessian_shape",
    "normalize_points_3d",
    "orthonormal_basis_from_normal",
]
