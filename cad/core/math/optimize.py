"""
Gradient Descent, Gradient Ascent, SciPy Minimization & Constrained Medial-Ridge Solvers.

Provides both general-purpose 3D optimizers (Armijo backtracking projected gradient
descent/ascent + ``scipy.optimize.minimize`` wrapper) and a specialized constrained
SDF ridge-centering solver ``descend_to_medial_ridge`` that moves a point to the exact
local medial center (minimum of SDF) without drifting along a limb axis or leaving the
interior volume.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple
import numpy as np

from .eigen import ShapeType, classify_local_shape
from .fields import ArrayLike3, FieldLike, GridScalarField, as_scalar_field

ProjectorFn = Callable[[np.ndarray, np.ndarray], np.ndarray]
ConstraintFn = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class OptimizationResult:
    """Result returned by 3D scalar-field optimizers."""

    point: np.ndarray
    value: float
    grad_norm: float
    iterations: int
    converged: bool


def gradient_descent(
    field: FieldLike,
    x0: ArrayLike3,
    *,
    step_size: float = 1.0,
    max_iters: int = 50,
    tol: float = 1e-4,
    eps: float = 1e-3,
    sigma: float = 0.0,
    max_step_norm: Optional[float] = None,
    subspace_projector: Optional[ProjectorFn] = None,
    constraint_fn: Optional[ConstraintFn] = None,
    armijo_c: float = 1e-4,
    backtrack_beta: float = 0.5,
    max_backtracks: int = 12,
    maximize: bool = False,
) -> OptimizationResult:
    """
    Projected gradient descent (or ascent when ``maximize=True``) with Armijo backtracking
    line search on any 3D ``ScalarField3D`` or callable.

    Args:
        field: ``ScalarField3D`` or callable ``f(pts) -> values``.
        x0: Starting 3D point.
        step_size: Initial step multiplier.
        max_iters: Maximum iterations.
        tol: Stop when projected gradient norm ``<= tol``.
        eps: Finite-difference step for callable fields.
        sigma: Voxel Gaussian smoothing sigma (for ``GridScalarField``).
        max_step_norm: Optional cap on single-iteration displacement norm (mm).
        subspace_projector: Optional ``(x, direction) -> projected_direction`` (e.g.
            projecting perpendicular to a limb tangent so pins don't slide along the bone).
        constraint_fn: Optional ``(x_new) -> x_feasible`` projection applied to candidates.
        maximize: If ``True``, performs gradient ascent instead of descent.
    """
    sf = as_scalar_field(field, default_eps=eps)
    sign = -1.0 if maximize else 1.0
    x = np.asarray(x0, dtype=np.float64).reshape(3).copy()
    if constraint_fn is not None:
        x = np.asarray(constraint_fn(x), dtype=np.float64).reshape(3)

    val = float(sf.sample(x, sigma=sigma))
    obj = sign * val
    grad_norm = float("inf")
    converged = False
    iters = 0

    for it in range(1, max(1, int(max_iters)) + 1):
        iters = it
        g = sign * sf.gradient(x, eps=eps, sigma=sigma)
        d = -g
        if subspace_projector is not None:
            d = np.asarray(subspace_projector(x, d), dtype=np.float64).reshape(3)
        grad_norm = float(np.linalg.norm(d))
        if grad_norm <= tol:
            converged = True
            break

        # Cap raw step direction if max_step_norm is requested
        step_dir = d
        if max_step_norm is not None and max_step_norm > 0.0:
            raw_len = step_size * grad_norm
            if raw_len > max_step_norm:
                step_dir = d * (max_step_norm / max(1e-12, raw_len))

        slope = float(np.dot(g, step_dir))
        if slope >= 0.0:
            # Projected direction is no longer a descent direction
            converged = True
            break

        alpha = float(step_size)
        accepted = False
        for _ in range(max(1, int(max_backtracks))):
            cand = x + alpha * step_dir
            if constraint_fn is not None:
                cand = np.asarray(constraint_fn(cand), dtype=np.float64).reshape(3)
            cand_val = float(sf.sample(cand, sigma=sigma))
            cand_obj = sign * cand_val
            if cand_obj <= obj + armijo_c * alpha * slope:
                x = cand
                val = cand_val
                obj = cand_obj
                accepted = True
                break
            alpha *= backtrack_beta

        if not accepted:
            break

    return OptimizationResult(
        point=x,
        value=val,
        grad_norm=grad_norm,
        iterations=iters,
        converged=converged,
    )


def gradient_ascent(
    field: FieldLike,
    x0: ArrayLike3,
    *,
    step_size: float = 1.0,
    max_iters: int = 50,
    tol: float = 1e-4,
    eps: float = 1e-3,
    sigma: float = 0.0,
    max_step_norm: Optional[float] = None,
    subspace_projector: Optional[ProjectorFn] = None,
    constraint_fn: Optional[ConstraintFn] = None,
) -> OptimizationResult:
    """Projected gradient ascent with Armijo backtracking line search."""
    return gradient_descent(
        field,
        x0,
        step_size=step_size,
        max_iters=max_iters,
        tol=tol,
        eps=eps,
        sigma=sigma,
        max_step_norm=max_step_norm,
        subspace_projector=subspace_projector,
        constraint_fn=constraint_fn,
        maximize=True,
    )


def minimize_scipy(
    field: FieldLike,
    x0: ArrayLike3,
    *,
    bounds: Optional[Sequence[Tuple[Optional[float], Optional[float]]]] = None,
    method: str = "L-BFGS-B",
    eps: float = 1e-3,
    sigma: float = 0.0,
    max_iters: int = 100,
    tol: float = 1e-5,
) -> OptimizationResult:
    """General-purpose 3D minimization wrapper over ``scipy.optimize.minimize``."""
    from scipy.optimize import minimize

    sf = as_scalar_field(field, default_eps=eps)
    x_init = np.asarray(x0, dtype=np.float64).reshape(3)

    def _fun(p: np.ndarray) -> float:
        return float(sf.sample(p, sigma=sigma))

    def _jac(p: np.ndarray) -> np.ndarray:
        return np.asarray(sf.gradient(p, eps=eps, sigma=sigma), dtype=np.float64)

    res = minimize(
        _fun,
        x_init,
        method=method,
        jac=_jac,
        bounds=bounds,
        tol=tol,
        options={"maxiter": int(max_iters)},
    )
    pt = np.asarray(res.x, dtype=np.float64).reshape(3)
    gnorm = float(np.linalg.norm(_jac(pt)))
    return OptimizationResult(
        point=pt,
        value=float(res.fun),
        grad_norm=gnorm,
        iterations=int(getattr(res, "nit", 0)),
        converged=bool(res.success),
    )


def descend_to_medial_ridge(
    field: FieldLike,
    x0: ArrayLike3,
    *,
    tangent: Optional[ArrayLike3] = None,
    sigma: float = 1.2,
    eps: float = 1e-3,
    max_iters: int = 25,
    max_travel_mm: Optional[float] = None,
    stay_inside: bool = True,
) -> OptimizationResult:
    """
    Move ``x0`` to the exact local medial center (minimum of an SDF where ``SDF < 0``
    inside) using constrained gradient descent.

    - If ``tangent`` is provided (e.g. local limb direction), motion is restricted strictly
      to the cross-sectional plane orthogonal to ``tangent`` so pins never slide along the limb.
    - If ``tangent`` is ``None``, the local Hessian at ``x0`` is inspected automatically:
      ``TUBE`` projects orthogonal to ``v3`` (tube axis), ``SHEET`` projects onto ``v1``
      (sheet normal), and ``BLOB`` descends freely in 3D.
    - When ``stay_inside=True`` and ``x0`` starts inside (``SDF < 0``), candidates are
      rejected/clamped so the point never exits the mesh or jumps across an air gap.
    """
    sf = as_scalar_field(field, default_eps=eps)
    x_start = np.asarray(x0, dtype=np.float64).reshape(3)
    eff_sigma = float(sigma) if isinstance(sf, GridScalarField) else 0.0

    # Determine subspace projector from explicit tangent or local Hessian
    projector: Optional[ProjectorFn] = None
    if tangent is not None:
        t_vec = np.asarray(tangent, dtype=np.float64).reshape(3)
        t_norm = float(np.linalg.norm(t_vec))
        if t_norm > 1e-12:
            t_unit = t_vec / t_norm

            def _proj_ortho_tangent(_x: np.ndarray, d: np.ndarray) -> np.ndarray:
                return d - float(np.dot(d, t_unit)) * t_unit

            projector = _proj_ortho_tangent
    else:
        H0 = sf.hessian(x_start, eps=eps, sigma=eff_sigma)
        shape = classify_local_shape(H0, mode="sdf_valley")
        if shape.shape_type == ShapeType.CYLINDER and shape.primary_axis is not None:
            axis_u = shape.primary_axis

            def _proj_cyl(_x: np.ndarray, d: np.ndarray) -> np.ndarray:
                return d - float(np.dot(d, axis_u)) * axis_u

            projector = _proj_cyl
        elif shape.shape_type == ShapeType.PLANE and shape.plane_normal is not None:
            norm_u = shape.plane_normal

            def _proj_plane(_x: np.ndarray, d: np.ndarray) -> np.ndarray:
                return float(np.dot(d, norm_u)) * norm_u

            projector = _proj_plane

    # Cap per-step and total travel so descent stays strictly within the local limb
    step_cap = float(sf.pitch_mm) if isinstance(sf, GridScalarField) else None
    start_val = float(sf.sample(x_start, sigma=0.0))

    def _constraint(cand: np.ndarray) -> np.ndarray:
        out = cand
        if max_travel_mm is not None and max_travel_mm > 0.0:
            delta = out - x_start
            dist = float(np.linalg.norm(delta))
            if dist > max_travel_mm:
                out = x_start + delta * (max_travel_mm / dist)
        if stay_inside and start_val < 0.0:
            # Never cross out of the interior volume into exterior air (SDF >= 0)
            if float(sf.sample(out, sigma=0.0)) >= 0.0:
                return x_start
        return out

    return gradient_descent(
        sf,
        x_start,
        step_size=1.0,
        max_iters=max_iters,
        tol=1e-3,
        eps=eps,
        sigma=eff_sigma,
        max_step_norm=step_cap,
        subspace_projector=projector,
        constraint_fn=_constraint,
        maximize=False,
    )


__all__ = [
    "ConstraintFn",
    "OptimizationResult",
    "ProjectorFn",
    "descend_to_medial_ridge",
    "gradient_ascent",
    "gradient_descent",
    "minimize_scipy",
]
