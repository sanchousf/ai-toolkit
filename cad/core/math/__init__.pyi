from __future__ import annotations

from typing import Sequence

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

__all__: Sequence[str]
