"""Unit tests for the modular ``cad.core.math`` 3D scalar-field & differential-geometry library."""

from __future__ import annotations

import numpy as np
import pytest

from cad.core.math import (
    CallableScalarField,
    GridScalarField,
    ShapeType,
    classify_local_shape,
    descend_to_medial_ridge,
    directional_derivative,
    eigen_symmetric_3x3,
    gradient,
    gradient_ascent,
    gradient_descent,
    hessian,
    laplacian,
    minimize_scipy,
    multiscale_hessian_shape,
    orthonormal_basis_from_normal,
)


# ---------------------------------------------------------------------------
# 1. Calculus (gradient, hessian, laplacian, directional_derivative)
# ---------------------------------------------------------------------------


def test_callable_field_gradient_hessian_laplacian_quadratic():
    """Exact verification on f(x, y, z) = 2x^2 + 3y^2 + 5z^2 + 4xy - 2xz."""

    def quad(pts: np.ndarray) -> np.ndarray:
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        return 2.0 * x * x + 3.0 * y * y + 5.0 * z * z + 4.0 * x * y - 2.0 * x * z

    pt = np.array([1.5, -2.0, 0.75], dtype=np.float64)
    g = gradient(quad, pt)
    expected_g = np.array([
        4.0 * pt[0] + 4.0 * pt[1] - 2.0 * pt[2],
        6.0 * pt[1] + 4.0 * pt[0],
        10.0 * pt[2] - 2.0 * pt[0],
    ])
    np.testing.assert_allclose(g, expected_g, atol=1e-5)

    H = hessian(quad, pt)
    expected_H = np.array([
        [4.0, 4.0, -2.0],
        [4.0, 6.0, 0.0],
        [-2.0, 0.0, 10.0],
    ])
    np.testing.assert_allclose(H, expected_H, atol=1e-4)

    lap = laplacian(quad, pt)
    assert abs(float(lap) - 20.0) < 1e-4

    dd = directional_derivative(quad, pt, np.array([1.0, 2.0, -1.0]))
    u = np.array([1.0, 2.0, -1.0]) / np.sqrt(6.0)
    assert abs(float(dd) - float(np.dot(expected_g, u))) < 1e-5

    # Batched evaluation
    pts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    g_batch = gradient(quad, pts)
    H_batch = hessian(quad, pts)
    lap_batch = laplacian(quad, pts)
    assert g_batch.shape == (3, 3)
    assert H_batch.shape == (3, 3, 3)
    assert isinstance(lap_batch, np.ndarray) and lap_batch.shape == (3,)
    np.testing.assert_allclose(lap_batch, [20.0, 20.0, 20.0], atol=1e-4)


def test_grid_scalar_field_from_occupancy_sdf_sphere():
    """GridScalarField.from_occupancy_sdf builds negative-inside SDF with outward gradient."""
    pitch = 1.0
    coords = np.arange(-16.0, 17.0, pitch)
    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
    center = np.array([0.0, 0.0, 0.0])
    radius = 10.0
    mask = (gx * gx + gy * gy + gz * gz) <= radius * radius

    sdf = GridScalarField.from_occupancy_sdf(mask, origin=(-16.0, -16.0, -16.0), spacing=pitch)
    # Center should be ~ -radius, outside should be positive
    val_center = float(sdf.sample(center))
    val_out = float(sdf.sample(np.array([14.0, 0.0, 0.0])))
    assert abs(val_center - (-radius + 0.5)) < 1.0
    assert val_out > 2.5

    # Gradient at (5, 0, 0) points outward along +X with unit norm
    g = sdf.gradient(np.array([5.0, 0.0, 0.0]), sigma=1.2)
    g_unit = g / np.linalg.norm(g)
    np.testing.assert_allclose(g_unit, [1.0, 0.0, 0.0], atol=0.08)


# ---------------------------------------------------------------------------
# 2. Eigen-decomposition & Local Shape Classification (BLOB / TUBE / SHEET)
# ---------------------------------------------------------------------------


def test_eigen_symmetric_3x3_single_and_batched():
    """eigen_symmetric_3x3 returns descending eigenvalues and orthonormal eigenvectors."""
    R_axis = np.array([1.0, 2.0, 3.0])
    n, u, v = orthonormal_basis_from_normal(R_axis)
    Q = np.column_stack([n, u, v])
    D = np.diag([9.0, 4.0, 1.0])
    M = Q @ D @ Q.T

    eig = eigen_symmetric_3x3(M, descending=True)
    np.testing.assert_allclose(eig.values, [9.0, 4.0, 1.0], atol=1e-10)
    np.testing.assert_allclose(eig.vectors.T @ eig.vectors, np.eye(3), atol=1e-10)
    # Reconstruct M = V diag(lam) V^T
    np.testing.assert_allclose(eig.vectors @ np.diag(eig.values) @ eig.vectors.T, M, atol=1e-10)

    # Batched
    batch = np.stack([M, 2.0 * M], axis=0)
    eig_b = eigen_symmetric_3x3(batch, descending=True)
    assert eig_b.values.shape == (2, 3)
    assert eig_b.vectors.shape == (2, 3, 3)
    np.testing.assert_allclose(eig_b.values[1], [18.0, 8.0, 2.0], atol=1e-10)


def test_classify_local_shape_sphere_cylinder_plane_saddle_flat():
    """Hessian eigenvalues cleanly distinguish SPHERE, CYLINDER, PLANE, SADDLE, FLAT and negative polarity."""
    # Positive Sphere (3 curved axes, valley/minimum)
    sph = classify_local_shape(np.diag([2.0, 2.0, 2.0]))
    assert sph.shape_type == ShapeType.SPHERE
    assert sph.curvature_sign == 1
    assert sph.sphericity > 0.95
    assert sph.symmetry_ratio > 0.95

    # Negative Sphere (all-negative peak/maximum -> SPHERE with curvature_sign == -1, not SADDLE)
    neg_sph = classify_local_shape(np.diag([-2.0, -2.0, -2.0]))
    assert neg_sph.shape_type == ShapeType.SPHERE
    assert neg_sph.curvature_sign == -1

    # Circular cylinder along tilted axis (2 curved axes, 1 flat axis)
    axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    ax_u, e1, e2 = orthonormal_basis_from_normal(axis)
    H_cyl = 3.0 * np.outer(e1, e1) + 3.0 * np.outer(e2, e2)
    cyl = classify_local_shape(H_cyl)
    assert cyl.shape_type == ShapeType.CYLINDER
    assert cyl.curvature_sign == 1
    assert cyl.cylindricity > 0.95
    assert cyl.symmetry_ratio > 0.95
    assert cyl.primary_axis is not None
    assert abs(float(np.dot(cyl.primary_axis, ax_u))) > 0.999

    # Elliptical cylinder (2:1 cross-section) -> symmetry_ratio ~ 0.5
    H_ell = 4.0 * np.outer(e1, e1) + 2.0 * np.outer(e2, e2)
    ell = classify_local_shape(H_ell)
    assert ell.shape_type == ShapeType.CYLINDER
    assert abs(ell.symmetry_ratio - 0.5) < 1e-6
    assert ell.plane_normal is not None
    assert abs(float(np.dot(ell.plane_normal, e1))) > 0.999

    # Flat slab with normal along (0, 1, 0) (1 curved axis, 2 flat axes)
    H_slab = np.diag([0.0, 5.0, 0.0])
    plane = classify_local_shape(H_slab)
    assert plane.shape_type == ShapeType.PLANE
    assert plane.curvature_sign == 1
    assert plane.planarity > 0.95
    assert plane.plane_normal is not None
    assert abs(float(np.dot(plane.plane_normal, [0.0, 1.0, 0.0]))) > 0.999

    # Negative plane (peak ridge sheet) -> PLANE with curvature_sign == -1
    neg_plane = classify_local_shape(-H_slab, mode="sdf_valley")
    assert neg_plane.shape_type == ShapeType.PLANE
    assert neg_plane.curvature_sign == -1
    assert neg_plane.plane_normal is not None
    assert abs(float(np.dot(neg_plane.plane_normal, [0.0, 1.0, 0.0]))) > 0.999

    # Distance-ridge mode flips sign so negative Hessian reports curvature_sign == +1
    plane_ridge = classify_local_shape(-H_slab, mode="distance_ridge")
    assert plane_ridge.shape_type == ShapeType.PLANE
    assert plane_ridge.curvature_sign == 1

    # Saddle & Flat
    sad = classify_local_shape(np.diag([2.0, 0.0, -2.0]))
    assert sad.shape_type == ShapeType.SADDLE and sad.curvature_sign == 0
    flt = classify_local_shape(np.zeros((3, 3)))
    assert flt.shape_type == ShapeType.FLAT and flt.curvature_sign == 0


def test_multiscale_hessian_shape_on_voxel_cylinder_and_slab():
    """Multiscale Hessian classifies voxelized cylinder as CYLINDER (with axis) and slab as PLANE (with normal)."""
    pitch = 1.0
    coords = np.arange(-16.0, 17.0, pitch)
    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")

    # Cylinder along Z with radius 6
    cyl_mask = (gx * gx + gy * gy) <= 6.0 * 6.0
    cyl_sdf = GridScalarField.from_occupancy_sdf(cyl_mask, origin=(-16.0, -16.0, -16.0), spacing=pitch)
    cyl_info = multiscale_hessian_shape(cyl_sdf, np.array([0.0, 0.0, 0.0]), sigmas=(1.5, 2.5))
    assert cyl_info.shape_type == ShapeType.CYLINDER
    assert cyl_info.curvature_sign == 1
    assert cyl_info.primary_axis is not None
    assert abs(float(np.dot(cyl_info.primary_axis, [0.0, 0.0, 1.0]))) > 0.98

    # Flat slab perpendicular to Y (thickness 8 along Y)
    slab_mask = np.abs(gy) <= 4.0
    slab_sdf = GridScalarField.from_occupancy_sdf(slab_mask, origin=(-16.0, -16.0, -16.0), spacing=pitch)
    slab_info = multiscale_hessian_shape(slab_sdf, np.array([0.0, 0.0, 0.0]), sigmas=(1.5, 2.5))
    assert slab_info.shape_type == ShapeType.PLANE
    assert slab_info.curvature_sign == 1
    assert slab_info.plane_normal is not None
    assert abs(float(np.dot(slab_info.plane_normal, [0.0, 1.0, 0.0]))) > 0.98


# ---------------------------------------------------------------------------
# 3. Optimizers (gradient_descent, gradient_ascent, minimize_scipy, ridge)
# ---------------------------------------------------------------------------


def test_gradient_descent_ascent_and_scipy_minimize():
    """gradient_descent, gradient_ascent, and minimize_scipy converge to exact extrema."""
    target = np.array([3.0, -2.0, 5.0], dtype=np.float64)
    bowl = CallableScalarField(lambda pts: np.sum((pts - target[None, :]) ** 2, axis=1))

    res_gd = gradient_descent(bowl, np.array([-4.0, 6.0, -3.0]), step_size=0.4, max_iters=60, tol=1e-5)
    assert res_gd.converged
    np.testing.assert_allclose(res_gd.point, target, atol=1e-3)

    res_sp = minimize_scipy(bowl, np.array([-4.0, 6.0, -3.0]))
    assert res_sp.converged
    np.testing.assert_allclose(res_sp.point, target, atol=1e-4)

    # Ascent on negative bowl
    hill = CallableScalarField(lambda pts: -np.sum((pts - target[None, :]) ** 2, axis=1))
    res_ga = gradient_ascent(hill, np.array([0.0, 0.0, 0.0]), step_size=0.4, max_iters=60, tol=1e-5)
    assert res_ga.converged
    np.testing.assert_allclose(res_ga.point, target, atol=1e-3)


def test_descend_to_medial_ridge_centers_off_axis_cylinder_and_stays_inside():
    """descend_to_medial_ridge snaps an off-center point inside a tilted cylinder straight to its centerline."""
    pitch = 1.0
    coords = np.arange(-16.0, 17.0, pitch)
    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")

    # Cylinder centered along X = 2, Y = -1, extending along Z, radius 6
    cx, cy = 2.0, -1.0
    mask = ((gx - cx) ** 2 + (gy - cy) ** 2) <= 6.0 * 6.0
    sdf = GridScalarField.from_occupancy_sdf(mask, origin=(-16.0, -16.0, -16.0), spacing=pitch)

    # Start near the edge of the cylinder at z = 4.0
    x0 = np.array([cx + 4.0, cy - 2.5, 4.0], dtype=np.float64)
    res = descend_to_medial_ridge(sdf, x0, tangent=np.array([0.0, 0.0, 1.0]), sigma=1.5, max_iters=30)

    # Should converge tightly to (cx, cy, 4.0) without sliding along Z!
    assert abs(float(res.point[0]) - cx) < 0.75
    assert abs(float(res.point[1]) - cy) < 0.75
    assert abs(float(res.point[2]) - 4.0) < 1e-6
    assert float(sdf.sample(res.point, sigma=0.0)) < 0.0


def test_descend_to_medial_ridge_auto_detects_sheet_normal_on_slab():
    """Without an explicit tangent, descend_to_medial_ridge classifies a slab as SHEET and centers along its normal."""
    pitch = 1.0
    coords = np.arange(-14.0, 15.0, pitch)
    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
    mask = np.abs(gy - 1.0) <= 5.0
    sdf = GridScalarField.from_occupancy_sdf(mask, origin=(-14.0, -14.0, -14.0), spacing=pitch)

    x0 = np.array([3.5, 4.2, -2.0], dtype=np.float64)
    res = descend_to_medial_ridge(sdf, x0, tangent=None, sigma=1.5, max_iters=30)
    # Centered on y = 1.0 mid-plane, with minimal drift in X/Z
    assert abs(float(res.point[1]) - 1.0) < 0.75
    assert abs(float(res.point[0]) - 3.5) < 0.5
    assert abs(float(res.point[2]) - (-2.0)) < 0.5


@pytest.mark.parametrize("bad_shape", [(2,), (4,), (2, 2)])
def test_normalize_points_validation(bad_shape):
    with pytest.raises(ValueError):
        gradient(lambda p: np.zeros(len(p)), np.zeros(bad_shape))


def test_math_calculus_directional_derivative_and_field_validation():
    from cad.core.math import CallableScalarField, GridScalarField, directional_derivative

    f = CallableScalarField(lambda pts: pts[:, 0] ** 2 + 2.0 * pts[:, 1])
    pts = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    dd_single = directional_derivative(f, pts, [1.0, 0.0, 0.0])
    assert np.allclose(dd_single, [2.0, 4.0], atol=1e-3)
    dirs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    dd_multi = directional_derivative(f, pts, dirs)
    assert np.allclose(dd_multi, [2.0, 2.0], atol=1e-3)

    with pytest.raises(ValueError):
        GridScalarField(np.zeros((4, 4)), origin=(0, 0, 0), spacing=1.0)
    with pytest.raises(ValueError):
        GridScalarField(np.zeros((4, 4, 4)), origin=(0, 0, 0), spacing=-1.0)
    cf = CallableScalarField(lambda p: np.linalg.norm(p, axis=-1))
    assert isinstance(cf.sample([3.0, 4.0, 0.0]), float)
