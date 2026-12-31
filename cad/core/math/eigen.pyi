from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence, Tuple
import numpy as np

from .fields import ArrayLike3, GridScalarField

class ShapeType(str, Enum):
    SPHERE = "sphere"
    CYLINDER = "cylinder"
    PLANE = "plane"
    SADDLE = "saddle"
    FLAT = "flat"

@dataclass(frozen=True)
class EigenDecomposition3D:
    values: np.ndarray
    vectors: np.ndarray

@dataclass(frozen=True)
class LocalShapeInfo:
    shape_type: ShapeType
    curvature_sign: int
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    primary_axis: Optional[np.ndarray]
    plane_normal: Optional[np.ndarray]
    sphericity: float
    cylindricity: float
    planarity: float
    symmetry_ratio: float
    scale_sigma: float = ...

def eigen_symmetric_3x3(
    matrices: np.ndarray,
    *,
    descending: bool = ...,
) -> EigenDecomposition3D: ...

def classify_local_shape(
    hessian_3x3: np.ndarray,
    *,
    mode: str = ...,
    curvature_eps: float = ...,
    flat_ratio: float = ...,
    scale_sigma: float = ...,
) -> LocalShapeInfo: ...

def multiscale_hessian_shape(
    grid_field: GridScalarField,
    point: ArrayLike3,
    *,
    sigmas: Sequence[float] = ...,
    mode: str = ...,
    curvature_eps: float = ...,
    flat_ratio: float = ...,
) -> LocalShapeInfo: ...

def orthonormal_basis_from_normal(
    normal: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]: ...

__all__: Sequence[str]
