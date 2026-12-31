"""
3D Differential Calculus Operators (Gradient, Hessian, Laplacian, Directional Derivative).

Accepts any ``ScalarField3D`` (``GridScalarField`` or ``CallableScalarField``) or a raw
callable ``f(pts) -> values``.
"""

from __future__ import annotations

from typing import Union
import numpy as np

from .fields import ArrayLike3, FieldLike, as_scalar_field, normalize_points_3d


def gradient(
    field: FieldLike,
    points: ArrayLike3,
    *,
    eps: float = 1e-3,
    sigma: float = 0.0,
) -> np.ndarray:
    """Compute ``grad f(x)`` at a single 3D point ``(3,)`` or batch ``(N, 3)``."""
    sf = as_scalar_field(field, default_eps=eps)
    return sf.gradient(points, eps=eps, sigma=sigma)


def hessian(
    field: FieldLike,
    points: ArrayLike3,
    *,
    eps: float = 1e-3,
    sigma: float = 0.0,
) -> np.ndarray:
    """Compute symmetric 3x3 Hessian ``H_f(x)`` at ``(3,)`` -> ``(3, 3)`` or ``(N, 3)`` -> ``(N, 3, 3)``."""
    sf = as_scalar_field(field, default_eps=eps)
    return sf.hessian(points, eps=eps, sigma=sigma)


def laplacian(
    field: FieldLike,
    points: ArrayLike3,
    *,
    eps: float = 1e-3,
    sigma: float = 0.0,
) -> Union[float, np.ndarray]:
    """Compute scalar Laplacian ``tr(H_f(x)) = d^2f/dx^2 + d^2f/dy^2 + d^2f/dz^2``."""
    H = hessian(field, points, eps=eps, sigma=sigma)
    if H.ndim == 2:
        return float(np.trace(H))
    return np.asarray(np.trace(H, axis1=1, axis2=2), dtype=np.float64)


def directional_derivative(
    field: FieldLike,
    points: ArrayLike3,
    direction: ArrayLike3,
    *,
    eps: float = 1e-3,
    sigma: float = 0.0,
    normalize_direction: bool = True,
) -> Union[float, np.ndarray]:
    """Compute directional derivative ``grad f(x) . u`` along ``direction``."""
    d_arr, d_single = normalize_points_3d(direction)
    if normalize_direction:
        norms = np.linalg.norm(d_arr, axis=1, keepdims=True)
        d_arr = np.where(norms > 1e-12, d_arr / np.maximum(norms, 1e-12), 0.0)
    g = gradient(field, points, eps=eps, sigma=sigma)
    if g.ndim == 1:
        return float(np.dot(g, d_arr[0]))
    if d_single:
        return np.asarray(g @ d_arr[0], dtype=np.float64)
    return np.asarray(np.sum(g * d_arr, axis=1), dtype=np.float64)


__all__ = [
    "directional_derivative",
    "gradient",
    "hessian",
    "laplacian",
]
