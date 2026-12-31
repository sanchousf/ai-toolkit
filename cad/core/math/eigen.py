"""
Symmetric 3x3 Eigen-Decomposition & Differential-Geometry Shape Classification.

Uses LAPACK-backed ``numpy.linalg.eigh`` for exact, batched symmetric eigen-decomposition
and classifies local 3D Hessian curvature into ``BLOB`` (0D point), ``TUBE`` (1D line),
``SHEET`` (2D plane), ``SADDLE``, or ``FLAT`` — returning principal axes, Frangi-style
structureness scores, and cross-sectional symmetry ratios.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence, Tuple
import numpy as np

from .fields import ArrayLike3, GridScalarField


class ShapeType(str, Enum):
    """Local differential-geometry classification of a 3D scalar field Hessian."""

    SPHERE = "sphere"      # Curved in all 3 axes (0D medial point / local extremum)
    CYLINDER = "cylinder"  # Curved in 2 axes, flat along 1 axis (1D medial line: limb, tail, neck)
    PLANE = "plane"        # Curved in 1 axis, flat along 2 axes (2D medial plane: wing, palm, fin)
    SADDLE = "saddle"      # Mixed positive & negative principal curvatures (hyperbolic)
    FLAT = "flat"          # Negligible curvature in all 3 axes (zero curvature)


@dataclass(frozen=True)
class EigenDecomposition3D:
    """Sorted eigenvalues and orthonormal eigenvector columns for symmetric 3x3 matrix(es)."""

    values: np.ndarray   # (3,) or (N, 3)
    vectors: np.ndarray  # (3, 3) or (N, 3, 3), column k is eigenvector for values[..., k]


@dataclass(frozen=True)
class LocalShapeInfo:
    """
    Differential-geometry classification of a 3D Hessian matrix.

    ``eigenvalues`` are ordered descending (``lam[0] >= lam[1] >= lam[2]``) in the
    target mode's sign convention. ``curvature_sign`` indicates polarity:
    ``+1`` for positive-definite/semidefinite (valley / minimum in SDF),
    ``-1`` for negative-definite/semidefinite (peak / maximum in SDF),
    ``0`` for ``SADDLE`` (mixed signs) or ``FLAT`` (zero curvature).
    """

    shape_type: ShapeType
    curvature_sign: int         # +1 (valley/min), -1 (peak/max), 0 (saddle/flat)
    eigenvalues: np.ndarray     # (3,) sorted descending: lam1 >= lam2 >= lam3
    eigenvectors: np.ndarray    # (3, 3) columns v1, v2, v3
    primary_axis: Optional[np.ndarray]  # Cylinder axis (flat axis) for CYLINDER, plane normal for PLANE
    plane_normal: Optional[np.ndarray]  # Dominant curvature axis for PLANE / narrowest cross-section axis for CYLINDER
    sphericity: float           # [0, 1] 3-axis curvature isotropy
    cylindricity: float         # [0, 1] 2-axis curvature (1D medial line) score
    planarity: float            # [0, 1] 1-axis curvature (2D medial plane) score
    symmetry_ratio: float       # [0, 1] cross-section circularity (lam2/lam1 for cylinders, lam3/lam1 for spheres)
    scale_sigma: float = 0.0    # Voxel smoothing sigma that produced this measurement


def eigen_symmetric_3x3(
    matrices: np.ndarray,
    *,
    descending: bool = True,
) -> EigenDecomposition3D:
    """
    Exact eigen-decomposition of one ``(3, 3)`` or a batch ``(N, 3, 3)`` of symmetric 3x3 matrices.

    Symmetrizes ``0.5 * (M + M^T)`` before calling ``numpy.linalg.eigh``.
    """
    arr = np.asarray(matrices, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape != (3, 3):
            raise ValueError(f"Expected (3, 3) matrix, got {arr.shape}")
        sym = 0.5 * (arr + arr.T)
        vals, vecs = np.linalg.eigh(sym)
        if descending:
            vals = vals[::-1].copy()
            vecs = vecs[:, ::-1].copy()
        return EigenDecomposition3D(values=vals, vectors=vecs)
    if arr.ndim == 3 and arr.shape[1:] == (3, 3):
        sym = 0.5 * (arr + np.swapaxes(arr, 1, 2))
        vals, vecs = np.linalg.eigh(sym)
        if descending:
            vals = vals[:, ::-1].copy()
            vecs = vecs[:, :, ::-1].copy()
        return EigenDecomposition3D(values=vals, vectors=vecs)
    raise ValueError(f"Expected shape (3, 3) or (N, 3, 3), got {arr.shape}")


def classify_local_shape(
    hessian_3x3: np.ndarray,
    *,
    mode: str = "sdf_valley",
    curvature_eps: float = 1e-4,
    flat_ratio: float = 0.25,
    scale_sigma: float = 0.0,
) -> LocalShapeInfo:
    """
    Classify local 3D shape from a symmetric 3x3 Hessian matrix.

    Args:
        hessian_3x3: ``(3, 3)`` Hessian matrix.
        mode:
            - ``"sdf_valley"`` (default): standard SDF (negative inside), where medial-axis
              valleys have **positive** eigenvalues (``curvature_sign == +1``) and peaks
              have **negative** eigenvalues (``curvature_sign == -1``).
            - ``"distance_ridge"``: positive interior distance field (``d = -SDF``), which
              negates the Hessian so medial-axis ridges report ``curvature_sign == +1``.
        curvature_eps: Minimum dominant curvature magnitude below which the point is ``FLAT``.
        flat_ratio: Relative threshold ``|lam_k| / |lam_dom|`` separating a curved axis from a flat axis.
        scale_sigma: Optional smoothing scale metadata attached to the returned ``LocalShapeInfo``.
    """
    H = np.asarray(hessian_3x3, dtype=np.float64)
    if H.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) Hessian, got {H.shape}")
    if mode == "distance_ridge":
        H_eff = -H
    elif mode == "sdf_valley":
        H_eff = H
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected 'sdf_valley' or 'distance_ridge'.")

    eig = eigen_symmetric_3x3(H_eff, descending=True)
    lam = eig.values  # lam[0] >= lam[1] >= lam[2]
    vecs = eig.vectors  # columns v1, v2, v3

    max_abs = float(np.max(np.abs(lam)))
    if max_abs < curvature_eps:
        return LocalShapeInfo(
            shape_type=ShapeType.FLAT,
            curvature_sign=0,
            eigenvalues=lam,
            eigenvectors=vecs,
            primary_axis=None,
            plane_normal=None,
            sphericity=0.0,
            cylindricity=0.0,
            planarity=0.0,
            symmetry_ratio=1.0,
            scale_sigma=scale_sigma,
        )

    l1, l2, l3 = float(lam[0]), float(lam[1]), float(lam[2])

    # Determine curvature polarity: positive-semidefinite (+1), negative-semidefinite (-1), or mixed SADDLE (0)
    pos_dom = l1 > curvature_eps and l3 >= -flat_ratio * l1
    neg_dom = l3 < -curvature_eps and l1 <= -flat_ratio * l3
    if not pos_dom and not neg_dom:
        return LocalShapeInfo(
            shape_type=ShapeType.SADDLE,
            curvature_sign=0,
            eigenvalues=lam,
            eigenvectors=vecs,
            primary_axis=None,
            plane_normal=None,
            sphericity=0.0,
            cylindricity=0.0,
            planarity=0.0,
            symmetry_ratio=0.0,
            scale_sigma=scale_sigma,
        )

    if pos_dom:
        curv_sign = 1
        m1, m2, m3 = l1, max(0.0, l2), max(0.0, l3)
        dom_vec = vecs[:, 0].copy()
        flat_vec = vecs[:, 2].copy()
    else:
        curv_sign = -1
        m1, m2, m3 = -l3, max(0.0, -l2), max(0.0, -l1)
        dom_vec = vecs[:, 2].copy()
        flat_vec = vecs[:, 0].copy()

    r2 = m2 / m1
    r3 = m3 / m1

    # Smooth normalized structureness scores in [0, 1]
    sphericity = float(np.clip(r3, 0.0, 1.0))
    cylindricity = float(np.clip(r2 * (1.0 - r3), 0.0, 1.0))
    planarity = float(np.clip(1.0 - r2, 0.0, 1.0))

    if r3 >= flat_ratio:
        shape_type = ShapeType.SPHERE
        primary_axis: Optional[np.ndarray] = None
        plane_normal: Optional[np.ndarray] = None
        sym_ratio = float(np.clip(r3, 0.0, 1.0))
    elif r2 >= flat_ratio:
        shape_type = ShapeType.CYLINDER
        primary_axis = flat_vec
        plane_normal = dom_vec
        sym_ratio = float(np.clip(r2, 0.0, 1.0))
    else:
        shape_type = ShapeType.PLANE
        primary_axis = dom_vec
        plane_normal = dom_vec
        sym_ratio = float(np.clip(1.0 - abs(m2 - m3) / max(m1, 1e-9), 0.0, 1.0))

    return LocalShapeInfo(
        shape_type=shape_type,
        curvature_sign=curv_sign,
        eigenvalues=lam,
        eigenvectors=vecs,
        primary_axis=primary_axis,
        plane_normal=plane_normal,
        sphericity=sphericity,
        cylindricity=cylindricity,
        planarity=planarity,
        symmetry_ratio=sym_ratio,
        scale_sigma=scale_sigma,
    )


def multiscale_hessian_shape(
    grid_field: GridScalarField,
    point: ArrayLike3,
    *,
    sigmas: Sequence[float] = (1.0, 2.0, 3.5),
    mode: str = "sdf_valley",
    curvature_eps: float = 1e-4,
    flat_ratio: float = 0.25,
) -> LocalShapeInfo:
    """
    Evaluate scale-normalized Hessians ``(sigma * pitch)^2 * H(sigma)`` across multiple
    Gaussian smoothing scales and return the ``LocalShapeInfo`` at the scale with the
    strongest curvature response (handles both thin fingers and wide torsos).
    """
    pt = np.asarray(point, dtype=np.float64).reshape(3)
    best_info: Optional[LocalShapeInfo] = None
    best_strength = -1.0
    pitch = grid_field.pitch_mm

    for s in sigmas:
        s_val = float(max(0.0, s))
        H = grid_field.hessian(pt, sigma=s_val)
        scale_w = (max(0.5, s_val) * pitch) ** 2
        info = classify_local_shape(
            H * scale_w,
            mode=mode,
            curvature_eps=curvature_eps,
            flat_ratio=flat_ratio,
            scale_sigma=s_val,
        )
        # Prefer the scale with the strongest positive-valley curvature response
        dom_curv = float(max(0.0, info.eigenvalues[0])) if info.curvature_sign >= 0 else 0.0
        strength = dom_curv * max(info.sphericity, info.cylindricity, info.planarity, 0.1)
        if strength > best_strength:
            best_strength = strength
            best_info = info

    if best_info is None:
        return classify_local_shape(np.zeros((3, 3), dtype=np.float64), mode=mode)
    return best_info


def orthonormal_basis_from_normal(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a right-handed orthonormal frame ``(n, u, v)`` from a non-zero 3D vector ``normal``."""
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(n))
    if norm < 1e-12:
        return (
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
        )
    n = n / norm
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = np.cross(n, ref)
    u = u / max(1e-12, float(np.linalg.norm(u)))
    v = np.cross(n, u)
    return n, u, v


__all__ = [
    "EigenDecomposition3D",
    "LocalShapeInfo",
    "ShapeType",
    "classify_local_shape",
    "eigen_symmetric_3x3",
    "multiscale_hessian_shape",
    "orthonormal_basis_from_normal",
]
