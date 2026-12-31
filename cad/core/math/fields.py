"""
3D Scalar Field Abstractions (Analytic Callables & Regular Voxel Grids).

Provides a unified ``ScalarField3D`` interface for evaluating values, gradients, and
Hessians at arbitrary continuous 3D points — supporting both analytic/callable fields
(e.g. SDF functions) and regular 3D voxel grids (with Gaussian-smoothed derivatives
and continuous interpolation via ``scipy.ndimage``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Dict, Optional, Sequence, Tuple, Union
import numpy as np

ArrayLike3 = Union[np.ndarray, Sequence[float]]
ScalarFn = Callable[[np.ndarray], np.ndarray]


def normalize_points_3d(points: ArrayLike3) -> Tuple[np.ndarray, bool]:
    """Normalize a single 3D point ``(3,)`` or batch ``(N, 3)`` into ``(N, 3)`` float64."""
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != 3:
            raise ValueError(f"Expected 3D point of shape (3,), got {arr.shape}")
        return arr.reshape(1, 3), True
    if arr.ndim == 2 and arr.shape[1] == 3:
        return arr, False
    raise ValueError(f"Expected points of shape (3,) or (N, 3), got {arr.shape}")


class ScalarField3D(ABC):
    """Abstract base class for continuous 3D scalar fields ``f: R^3 -> R``."""

    @abstractmethod
    def sample(self, points: ArrayLike3, *, sigma: float = 0.0) -> Union[float, np.ndarray]:
        """Evaluate ``f(x)`` at a single point ``(3,)`` or batch ``(N, 3)``."""

    @abstractmethod
    def gradient(
        self,
        points: ArrayLike3,
        *,
        eps: float = 1e-3,
        sigma: float = 0.0,
    ) -> np.ndarray:
        """Evaluate ``grad f(x)`` -> ``(3,)`` for single point or ``(N, 3)`` for batch."""

    @abstractmethod
    def hessian(
        self,
        points: ArrayLike3,
        *,
        eps: float = 1e-3,
        sigma: float = 0.0,
    ) -> np.ndarray:
        """Evaluate symmetric 3x3 ``H_f(x)`` -> ``(3, 3)`` for single point or ``(N, 3, 3)`` for batch."""


class CallableScalarField(ScalarField3D):
    """
    Wraps a Python callable ``fn(pts) -> values`` as a ``ScalarField3D``.

    ``fn`` may accept ``(N, 3)`` arrays returning ``(N,)`` (preferred, vectorized) or
    a single ``(3,)`` vector returning a scalar.
    """

    def __init__(self, fn: ScalarFn, *, default_eps: float = 1e-3) -> None:
        self._fn = fn
        self.default_eps = float(max(1e-7, default_eps))

    def _eval_batch(self, pts: np.ndarray) -> np.ndarray:
        try:
            out = np.asarray(self._fn(pts), dtype=np.float64)
            if out.shape == (len(pts),):
                return out
            if out.ndim == 2 and out.shape == (len(pts), 1):
                return out[:, 0]
        except Exception:
            pass
        return np.array([float(self._fn(p)) for p in pts], dtype=np.float64)

    def sample(self, points: ArrayLike3, *, sigma: float = 0.0) -> Union[float, np.ndarray]:
        pts, single = normalize_points_3d(points)
        vals = self._eval_batch(pts)
        return float(vals[0]) if single else vals

    def gradient(
        self,
        points: ArrayLike3,
        *,
        eps: float = 1e-3,
        sigma: float = 0.0,
    ) -> np.ndarray:
        pts, single = normalize_points_3d(points)
        h = float(eps if eps > 0.0 else self.default_eps)
        n = len(pts)
        grad = np.zeros((n, 3), dtype=np.float64)
        for ax in range(3):
            step = np.zeros(3, dtype=np.float64)
            step[ax] = h
            fp = self._eval_batch(pts + step)
            fm = self._eval_batch(pts - step)
            grad[:, ax] = (fp - fm) / (2.0 * h)
        return grad[0] if single else grad

    def hessian(
        self,
        points: ArrayLike3,
        *,
        eps: float = 1e-3,
        sigma: float = 0.0,
    ) -> np.ndarray:
        pts, single = normalize_points_3d(points)
        h = float(eps if eps > 0.0 else self.default_eps)
        n = len(pts)
        f0 = self._eval_batch(pts)
        H = np.zeros((n, 3, 3), dtype=np.float64)

        eye = np.eye(3, dtype=np.float64) * h
        for i in range(3):
            fp = self._eval_batch(pts + eye[i])
            fm = self._eval_batch(pts - eye[i])
            H[:, i, i] = (fp - 2.0 * f0 + fm) / (h * h)

        denom_mixed = 4.0 * h * h
        for i in range(3):
            for j in range(i + 1, 3):
                fpp = self._eval_batch(pts + eye[i] + eye[j])
                fpm = self._eval_batch(pts + eye[i] - eye[j])
                fmp = self._eval_batch(pts - eye[i] + eye[j])
                fmm = self._eval_batch(pts - eye[i] - eye[j])
                hij = (fpp - fpm - fmp + fmm) / denom_mixed
                H[:, i, j] = hij
                H[:, j, i] = hij

        return H[0] if single else H


class GridScalarField(ScalarField3D):
    """
    Regular 3D voxel scalar field with smooth Gaussian-derivative caching and
    continuous interpolation at arbitrary world-space coordinates.

    Voxel ``(i, j, k)`` is centered at ``origin + (i, j, k) * spacing``.
    """

    def __init__(
        self,
        values: np.ndarray,
        origin: ArrayLike3,
        spacing: Union[float, ArrayLike3],
        *,
        interp_order: int = 1,
    ) -> None:
        grid = np.asarray(values, dtype=np.float64)
        if grid.ndim != 3:
            raise ValueError(f"GridScalarField requires a 3D array, got shape {grid.shape}")
        self.values: np.ndarray = grid
        self.origin: np.ndarray = np.asarray(origin, dtype=np.float64).reshape(3)
        if np.ndim(spacing) == 0:
            s_val = float(spacing)
            self.spacing: np.ndarray = np.array([s_val, s_val, s_val], dtype=np.float64)
        else:
            self.spacing = np.asarray(spacing, dtype=np.float64).reshape(3)
        if np.any(self.spacing <= 0.0):
            raise ValueError(f"Grid spacing must be positive, got {self.spacing}")
        self.interp_order: int = int(max(1, min(3, interp_order)))

        # Lazily cached smoothed grids keyed by rounded sigma (in voxel units)
        self._smooth_cache: Dict[float, np.ndarray] = {}
        self._grad_cache: Dict[float, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._hess_cache: Dict[float, Dict[Tuple[int, int], np.ndarray]] = {}

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (int(self.values.shape[0]), int(self.values.shape[1]), int(self.values.shape[2]))

    @property
    def pitch_mm(self) -> float:
        return float(np.mean(self.spacing))

    @classmethod
    def from_occupancy_sdf(
        cls,
        inside_mask: np.ndarray,
        origin: ArrayLike3,
        spacing: Union[float, ArrayLike3],
        *,
        interp_order: int = 1,
    ) -> "GridScalarField":
        """
        Build a standard Signed Distance Field (``SDF < 0`` inside, ``SDF > 0`` outside)
        from a boolean 3D occupancy grid using exact Euclidean Distance Transform.
        """
        from scipy.ndimage import distance_transform_edt

        mask = np.asarray(inside_mask, dtype=bool)
        if mask.ndim != 3:
            raise ValueError(f"inside_mask must be 3D, got shape {mask.shape}")
        if np.ndim(spacing) == 0:
            s_tuple: Tuple[float, float, float] = (float(spacing), float(spacing), float(spacing))
        else:
            s_arr = np.asarray(spacing, dtype=np.float64).reshape(3)
            s_tuple = (float(s_arr[0]), float(s_arr[1]), float(s_arr[2]))

        dist_in = np.asarray(distance_transform_edt(mask, sampling=s_tuple), dtype=np.float64)
        dist_out = np.asarray(distance_transform_edt(~mask, sampling=s_tuple), dtype=np.float64)
        # Shift by 0.5*pitch so the zero level-set lies halfway between inside and outside voxels
        half_p = 0.5 * float(np.mean(s_tuple))
        sdf = np.where(mask, -(dist_in - half_p), dist_out - half_p)
        return cls(sdf, origin=origin, spacing=s_tuple, interp_order=interp_order)

    def world_to_index(self, points: np.ndarray) -> np.ndarray:
        """Convert world-space ``(N, 3)`` points to continuous voxel coordinates ``(N, 3)``."""
        return (points - self.origin[None, :]) / self.spacing[None, :]

    def _sigma_key(self, sigma: float) -> float:
        return round(max(0.0, float(sigma)), 4)

    def smoothed_grid(self, sigma: float = 0.0) -> np.ndarray:
        """Return the 3D grid smoothed with isotropic voxel-space Gaussian ``sigma``."""
        key = self._sigma_key(sigma)
        if key <= 0.0:
            return self.values
        cached = self._smooth_cache.get(key)
        if cached is not None:
            return cached
        from scipy.ndimage import gaussian_filter

        sm = np.asarray(gaussian_filter(self.values, sigma=key, mode="nearest"), dtype=np.float64)
        self._smooth_cache[key] = sm
        return sm

    def _gradient_grids(self, sigma: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = self._sigma_key(sigma)
        cached = self._grad_cache.get(key)
        if cached is not None:
            return cached
        if key > 0.0:
            from scipy.ndimage import gaussian_filter

            gx = np.asarray(gaussian_filter(self.values, sigma=key, order=(1, 0, 0), mode="nearest"), dtype=np.float64) / self.spacing[0]
            gy = np.asarray(gaussian_filter(self.values, sigma=key, order=(0, 1, 0), mode="nearest"), dtype=np.float64) / self.spacing[1]
            gz = np.asarray(gaussian_filter(self.values, sigma=key, order=(0, 0, 1), mode="nearest"), dtype=np.float64) / self.spacing[2]
        else:
            gx, gy, gz = np.gradient(
                self.values,
                float(self.spacing[0]),
                float(self.spacing[1]),
                float(self.spacing[2]),
            )
            gx = np.asarray(gx, dtype=np.float64)
            gy = np.asarray(gy, dtype=np.float64)
            gz = np.asarray(gz, dtype=np.float64)
        res = (gx, gy, gz)
        self._grad_cache[key] = res
        return res

    def _hessian_grids(self, sigma: float = 0.0) -> Dict[Tuple[int, int], np.ndarray]:
        key = self._sigma_key(sigma)
        cached = self._hess_cache.get(key)
        if cached is not None:
            return cached
        h_grids: Dict[Tuple[int, int], np.ndarray] = {}
        if key > 0.0:
            from scipy.ndimage import gaussian_filter

            for i in range(3):
                for j in range(i, 3):
                    order = [0, 0, 0]
                    order[i] += 1
                    order[j] += 1
                    hij = np.asarray(
                        gaussian_filter(self.values, sigma=key, order=tuple(order), mode="nearest"),
                        dtype=np.float64,
                    ) / (self.spacing[i] * self.spacing[j])
                    h_grids[(i, j)] = hij
        else:
            g_grids = self._gradient_grids(0.0)
            for i in range(3):
                for j in range(i, 3):
                    hij = np.asarray(
                        np.gradient(g_grids[i], float(self.spacing[j]), axis=j),
                        dtype=np.float64,
                    )
                    h_grids[(i, j)] = hij
        self._hess_cache[key] = h_grids
        return h_grids

    def _interp_grid(self, grid: np.ndarray, pts: np.ndarray) -> np.ndarray:
        from scipy.ndimage import map_coordinates

        coords = self.world_to_index(pts).T  # shape (3, N)
        return np.asarray(
            map_coordinates(grid, coords, order=self.interp_order, mode="nearest"),
            dtype=np.float64,
        )

    def sample(self, points: ArrayLike3, *, sigma: float = 0.0) -> Union[float, np.ndarray]:
        pts, single = normalize_points_3d(points)
        vals = self._interp_grid(self.smoothed_grid(sigma), pts)
        return float(vals[0]) if single else vals

    def gradient(
        self,
        points: ArrayLike3,
        *,
        eps: float = 1e-3,
        sigma: float = 0.0,
    ) -> np.ndarray:
        pts, single = normalize_points_3d(points)
        gx, gy, gz = self._gradient_grids(sigma)
        grad = np.column_stack([
            self._interp_grid(gx, pts),
            self._interp_grid(gy, pts),
            self._interp_grid(gz, pts),
        ])
        return grad[0] if single else grad

    def hessian(
        self,
        points: ArrayLike3,
        *,
        eps: float = 1e-3,
        sigma: float = 0.0,
    ) -> np.ndarray:
        pts, single = normalize_points_3d(points)
        h_grids = self._hessian_grids(sigma)
        n = len(pts)
        H = np.zeros((n, 3, 3), dtype=np.float64)
        for i in range(3):
            for j in range(i, 3):
                vals = self._interp_grid(h_grids[(i, j)], pts)
                H[:, i, j] = vals
                if i != j:
                    H[:, j, i] = vals
        return H[0] if single else H


FieldLike = Union[ScalarField3D, ScalarFn]


def as_scalar_field(field: FieldLike, *, default_eps: float = 1e-3) -> ScalarField3D:
    """Coerce a ``ScalarField3D`` or raw Python callable into a ``ScalarField3D``."""
    if isinstance(field, ScalarField3D):
        return field
    if callable(field):
        return CallableScalarField(field, default_eps=default_eps)
    raise TypeError(f"Expected ScalarField3D or callable, got {type(field).__name__}")


__all__ = [
    "ArrayLike3",
    "CallableScalarField",
    "FieldLike",
    "GridScalarField",
    "ScalarField3D",
    "ScalarFn",
    "as_scalar_field",
    "normalize_points_3d",
]
