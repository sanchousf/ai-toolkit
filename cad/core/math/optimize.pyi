from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple
import numpy as np

from .fields import ArrayLike3, FieldLike

ProjectorFn = Callable[[np.ndarray, np.ndarray], np.ndarray]
ConstraintFn = Callable[[np.ndarray], np.ndarray]

@dataclass(frozen=True)
class OptimizationResult:
    point: np.ndarray
    value: float
    grad_norm: float
    iterations: int
    converged: bool

def gradient_descent(
    field: FieldLike,
    x0: ArrayLike3,
    *,
    step_size: float = ...,
    max_iters: int = ...,
    tol: float = ...,
    eps: float = ...,
    sigma: float = ...,
    max_step_norm: Optional[float] = ...,
    subspace_projector: Optional[ProjectorFn] = ...,
    constraint_fn: Optional[ConstraintFn] = ...,
    armijo_c: float = ...,
    backtrack_beta: float = ...,
    max_backtracks: int = ...,
    maximize: bool = ...,
) -> OptimizationResult: ...

def gradient_ascent(
    field: FieldLike,
    x0: ArrayLike3,
    *,
    step_size: float = ...,
    max_iters: int = ...,
    tol: float = ...,
    eps: float = ...,
    sigma: float = ...,
    max_step_norm: Optional[float] = ...,
    subspace_projector: Optional[ProjectorFn] = ...,
    constraint_fn: Optional[ConstraintFn] = ...,
) -> OptimizationResult: ...

def minimize_scipy(
    field: FieldLike,
    x0: ArrayLike3,
    *,
    bounds: Optional[Sequence[Tuple[Optional[float], Optional[float]]]] = ...,
    method: str = ...,
    eps: float = ...,
    sigma: float = ...,
    max_iters: int = ...,
    tol: float = ...,
) -> OptimizationResult: ...

def descend_to_medial_ridge(
    field: FieldLike,
    x0: ArrayLike3,
    *,
    tangent: Optional[ArrayLike3] = ...,
    sigma: float = ...,
    eps: float = ...,
    max_iters: int = ...,
    max_travel_mm: Optional[float] = ...,
    stay_inside: bool = ...,
) -> OptimizationResult: ...

__all__: Sequence[str]
