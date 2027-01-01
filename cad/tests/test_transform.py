"""
Unit and integration tests for Transform class, quaternion operations, and MeshObject transform delegation.
"""

from __future__ import annotations
import math
import sys
from pathlib import Path
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cad.core.geometry.transform import (
    Transform,
    EulerOrder,
    DEFAULT_EULER_ORDER,
    quat_multiply,
    quat_conjugate,
    quat_inverse,
    quat_slerp,
    quat_nlerp,
    quat_to_dual_quat,
    dual_quat_to_quat_and_trans,
    dual_quat_transform_point,
    quat_to_euler,
    euler_to_quat,
    quat_to_matrix,
    matrix_to_quat,
    euler_to_matrix,
    matrix_to_euler,
    axis_angle_to_matrix,
    compose_transform_matrix,
    combine_transforms,
    local_to_world,
    world_to_local,
    transform_normals,
)
from cad.core.geometry.vector import Vector3, Axis
from cad.core.primitives import BoxModel
from cad.core.geometry.object_group import ObjectGroup


class TestQuaternionHelpers:
    def test_quat_multiply_identity(self):
        q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        q = np.array([0.70710678, 0.70710678, 0.0, 0.0], dtype=np.float32)
        res1 = quat_multiply(q_id, q)
        res2 = quat_multiply(q, q_id)
        np.testing.assert_allclose(res1, q, atol=1e-6)
        np.testing.assert_allclose(res2, q, atol=1e-6)

    def test_quat_multiply_matches_matrix_multiplication(self):
        # 90 deg around X, then 90 deg around Y
        q_x = np.array([math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0])
        q_y = np.array([math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0])
        q_combined = quat_multiply(q_y, q_x)

        mat_x = quat_to_matrix(q_x)
        mat_y = quat_to_matrix(q_y)
        mat_combined = quat_to_matrix(q_combined)

        np.testing.assert_allclose(mat_combined, mat_y @ mat_x, atol=1e-6)

    def test_quat_conjugate_and_inverse(self):
        q = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
        q_conj = quat_conjugate(q)
        np.testing.assert_allclose(q_conj, [0.5, -0.5, -0.5, -0.5], atol=1e-6)

        q_inv = quat_inverse(q)
        res = quat_multiply(q, q_inv)
        np.testing.assert_allclose(res, [1.0, 0.0, 0.0, 0.0], atol=1e-6)

    def test_quat_to_euler_and_euler_to_quat(self):
        # Roundtrip across various angles including gimbal lock
        test_angles = [
            (0.0, 0.0, 0.0),
            (15.0, 30.0, 45.0),
            (-45.0, 60.0, -120.0),
            (90.0, 0.0, 0.0),
            (0.0, 90.0, 0.0),   # Gimbal lock +90
            (0.0, -90.0, 0.0),  # Gimbal lock -90
            (180.0, 0.0, 0.0),
        ]
        for rx, ry, rz in test_angles:
            q = euler_to_quat(rx, ry, rz, degrees=True)
            # Check against matrix_to_quat
            R = euler_to_matrix(rx, ry, rz, degrees=True)
            q_mat = matrix_to_quat(R)
            # Signs can be flipped (+q == -q)
            diff = min(np.max(np.abs(q - q_mat)), np.max(np.abs(q + q_mat)))
            assert diff < 1e-4

            # Check quat_to_euler matches matrix_to_euler
            e_mat = matrix_to_euler(R, degrees=True)
            e_direct = quat_to_euler(q, degrees=True)
            np.testing.assert_allclose(e_direct, e_mat, atol=1e-4)



    def test_quat_slerp(self):
        q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        q_z90 = np.array([math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)], dtype=np.float32)

        # Bounds: t=0 and t=1
        np.testing.assert_allclose(quat_slerp(q_id, q_z90, 0.0), q_id, atol=1e-6)
        np.testing.assert_allclose(quat_slerp(q_id, q_z90, 1.0), q_z90, atol=1e-6)

        # Midpoint: 45 deg around Z
        q_mid = quat_slerp(q_id, q_z90, 0.5)
        expected_mid = np.array([math.cos(math.pi / 8), 0.0, 0.0, math.sin(math.pi / 8)], dtype=np.float32)
        np.testing.assert_allclose(q_mid, expected_mid, atol=1e-5)
        assert np.isclose(np.linalg.norm(q_mid), 1.0)

        # Antipodal check: -q represents the same physical rotation
        q_z90_neg = -q_z90
        q_mid_neg = quat_slerp(q_id, q_z90_neg, 0.5)
        np.testing.assert_allclose(q_mid_neg, expected_mid, atol=1e-5)

    def test_quat_nlerp(self):
        q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        q_z90 = np.array([math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)], dtype=np.float32)

        # 2-quaternion blend matches slerp closely for small angles
        n_mid = quat_nlerp([q_id, q_z90], [0.5, 0.5])
        s_mid = quat_slerp(q_id, q_z90, 0.5)
        np.testing.assert_allclose(n_mid, s_mid, atol=1e-3)
        assert np.isclose(np.linalg.norm(n_mid), 1.0)

        # Antipodal handling
        n_neg = quat_nlerp([q_id, -q_z90], [0.5, 0.5])
        np.testing.assert_allclose(n_neg, n_mid, atol=1e-5)

        # Multi-quaternion blend
        q_x90 = np.array([math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0], dtype=np.float32)
        q_multi = quat_nlerp([q_id, q_z90, q_x90], [0.5, 0.25, 0.25])
        assert np.isclose(np.linalg.norm(q_multi), 1.0)


    def test_dual_quaternion_conversions_and_transform_point(self):
        tf = Transform(position=[10.0, 20.0, 30.0], rotation=[30.0, 45.0, 60.0])
        qr, qd = tf.to_dual_quaternion()

        # Check round-trip back to Transform
        tf_recovered = Transform.from_dual_quaternion(qr, qd)
        np.testing.assert_allclose(tf_recovered.position, tf.position, atol=1e-5)
        diff = min(
            np.max(np.abs(tf_recovered.quaternion - tf.quaternion)),
            np.max(np.abs(tf_recovered.quaternion + tf.quaternion))
        )
        assert diff < 1e-5

        # Check point transformation
        pts = np.array([
            [1.0, 2.0, 3.0],
            [-5.0, 0.0, 10.0],
            [0.0, 0.0, 0.0]
        ], dtype=np.float32)

        pts_tf = tf.transform_point(pts)
        pts_dq = dual_quat_transform_point(qr, qd, pts)
        np.testing.assert_allclose(pts_dq, pts_tf, atol=1e-5)

class TestTransformClass:
    def test_default_initialization(self):
        t = Transform()
        np.testing.assert_allclose(t.position, [0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(t.quaternion, [1.0, 0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(t.scale, [1.0, 1.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(t.matrix, np.eye(4), atol=1e-6)

    def test_property_getters_and_setters(self):
        t = Transform()
        t.x = 10.0
        t.y = 20.0
        t.z = 30.0
        assert t.x == 10.0
        assert t.y == 20.0
        assert t.z == 30.0
        np.testing.assert_allclose(t.position, [10.0, 20.0, 30.0])

        t.scale = 2.5
        np.testing.assert_allclose(t.scale, [2.5, 2.5, 2.5])
        t.scale = [1.0, 2.0, 3.0]
        np.testing.assert_allclose(t.scale, [1.0, 2.0, 3.0])

        # Euler angles setter in degrees
        t.euler_angles = [90.0, 0.0, 0.0]
        np.testing.assert_allclose(t.euler_angles, [90.0, 0.0, 0.0], atol=1e-4)

        # 3x3 rotation matrix setter
        r_mat = axis_angle_to_matrix([0, 1, 0], 45.0)
        t.rotation = r_mat
        np.testing.assert_allclose(t.rotation_matrix, r_mat, atol=1e-4)

    def test_factories(self):
        t_id = Transform.identity()
        assert t_id == Transform()

        t_pos = Transform.from_position(5.0, -2.0, 8.0)
        np.testing.assert_allclose(t_pos.position, [5.0, -2.0, 8.0])

        t_euler = Transform.from_euler(0.0, 90.0, 0.0)
        np.testing.assert_allclose(t_euler.euler_angles, [0.0, 90.0, 0.0], atol=1e-4)

        t_axis = Transform.from_axis_angle([0, 0, 1], 180.0)
        np.testing.assert_allclose(t_axis.transform_point([1, 0, 0]), [-1, 0, 0], atol=1e-5)

        t_scale = Transform.from_scale(2.0, 3.0, 4.0)
        np.testing.assert_allclose(t_scale.scale, [2.0, 3.0, 4.0])

        # From 4x4 matrix
        mat = compose_transform_matrix([1, 2, 3], [0, 90, 0], [2, 2, 2])
        t_from_mat = Transform.from_matrix(mat)
        np.testing.assert_allclose(t_from_mat.matrix, mat, atol=1e-5)

    def test_mutators_and_chaining(self):
        t = (
            Transform()
            .translate(10, 0, 0)
            .rotate_z(90)
            .scale_by(2.0)
        )
        np.testing.assert_allclose(t.position, [10, 0, 0])
        np.testing.assert_allclose(t.scale, [2, 2, 2])
        np.testing.assert_allclose(t.euler_angles[2], 90.0, atol=1e-4)

        t.reset()
        assert t == Transform.identity()

    def test_point_and_vector_transforms(self):
        t = Transform.from_position(10, 0, 0).rotate_z(90).scale_by(2.0)
        # Point [1, 0, 0]: scaled by 2 -> [2, 0, 0], rotated 90 deg around Z -> [0, 2, 0], translated -> [10, 2, 0]
        pt = np.array([1.0, 0.0, 0.0])
        res = t.transform_point(pt)
        np.testing.assert_allclose(res, [10.0, 2.0, 0.0], atol=1e-5)

        # Batch points
        pts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        res_batch = t.transform_point(pts)
        np.testing.assert_allclose(res_batch[0], [10.0, 2.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(res_batch[1], [-2.0 + 10.0, 0.0, 0.0], atol=1e-5)

        # Vector (ignores translation): scaled and rotated
        vec = t.transform_vector(pt)
        np.testing.assert_allclose(vec, [0.0, 2.0, 0.0], atol=1e-5)

        # Direction (ignores translation and scale, unit length)
        d = t.transform_direction([10.0, 0.0, 0.0])
        np.testing.assert_allclose(d, [0.0, 1.0, 0.0], atol=1e-5)

        # Normal
        n = t.transform_normal([1.0, 0.0, 0.0])
        np.testing.assert_allclose(n, [0.0, 1.0, 0.0], atol=1e-5)

    def test_vector3_interoperability(self):
        t = Transform.from_position(5, 5, 5)
        v = Vector3(1, 2, 3)
        res_v = t.transform_point(v)
        assert isinstance(res_v, Vector3)
        np.testing.assert_allclose(res_v.to_numpy(), [6, 7, 8], atol=1e-5)

        res_matmul = t @ v
        assert isinstance(res_matmul, Vector3)
        np.testing.assert_allclose(res_matmul.to_numpy(), [6, 7, 8], atol=1e-5)

    def test_inverse_and_invert_operator(self):
        # Uniform scale + rotation + translation invert is exact
        t = Transform.from_position(10, -5, 20).rotate_y(45).scale_by(2.0)
        t_inv = ~t
        t_comp = t @ t_inv
        np.testing.assert_allclose(t_comp.matrix, np.eye(4), atol=1e-5)

        # Non-uniform scale + rotation point inversion works exactly via inverse_transform_point
        t_nu = Transform.from_position(10, -5, 20).rotate_y(45).scale_by(2.0, 3.0, 4.0)
        pt = np.array([3.0, 7.0, -11.0])
        transformed = t_nu.transform_point(pt)
        recovered = t_nu.inverse_transform_point(transformed)
        np.testing.assert_allclose(recovered, pt, atol=1e-5)

    def test_operators(self):
        t1 = Transform.from_position(10, 0, 0)
        t2 = Transform.from_position(0, 5, 0)
        t_combined = t1 @ t2
        np.testing.assert_allclose(t_combined.position, [10, 5, 0])

        # Scalar multiplication scales transform
        t_scaled = t1 * 2.0
        np.testing.assert_allclose(t_scaled.scale, [2.0, 2.0, 2.0])

        t_rscaled = 3.0 * t1
        np.testing.assert_allclose(t_rscaled.scale, [3.0, 3.0, 3.0])

        # Copy and clone
        t_copy = t1.copy()
        assert t_copy == t1
        t_copy.x = 999.0
        assert t1.x == 10.0

    def test_polymorphic_combine_transforms_and_local_to_world(self):
        t_parent = Transform.from_position(10, 0, 0)
        t_child = Transform.from_position(0, 5, 0)
        mat = combine_transforms(t_parent, t_child)
        np.testing.assert_allclose(mat[:3, 3], [10, 5, 0])

        pt = np.array([1.0, 2.0, 3.0])
        w = local_to_world(pt, t_parent)
        np.testing.assert_allclose(w, [11.0, 2.0, 3.0])
        loc = world_to_local(w, t_parent)
        np.testing.assert_allclose(loc, pt)


    def test_transform_slerp_and_nlerp(self):
        t1 = Transform(position=[0.0, 0.0, 0.0], rotation=[0.0, 0.0, 0.0], scale=[1.0, 1.0, 1.0])
        t2 = Transform(position=[10.0, 20.0, 30.0], rotation=[0.0, 0.0, 90.0], scale=[2.0, 2.0, 2.0])

        # SLERP
        t_slerp = t1.slerp(t2, 0.5)
        np.testing.assert_allclose(t_slerp.position, [5.0, 10.0, 15.0], atol=1e-5)
        np.testing.assert_allclose(t_slerp.scale, [1.5, 1.5, 1.5], atol=1e-5)
        np.testing.assert_allclose(t_slerp.euler_angles, [0.0, 0.0, 45.0], atol=1e-4)

        # NLERP
        t_nlerp = t1.nlerp(t2, 0.5)
        np.testing.assert_allclose(t_nlerp.position, [5.0, 10.0, 15.0], atol=1e-5)
        np.testing.assert_allclose(t_nlerp.scale, [1.5, 1.5, 1.5], atol=1e-5)
        np.testing.assert_allclose(t_nlerp.euler_angles, [0.0, 0.0, 45.0], atol=1e-3)

    def test_transform_blend_multi(self):
        t1 = Transform(position=[0.0, 0.0, 0.0], rotation=[0.0, 0.0, 0.0])
        t2 = Transform(position=[10.0, 0.0, 0.0], rotation=[90.0, 0.0, 0.0])
        t3 = Transform(position=[0.0, 10.0, 0.0], rotation=[0.0, 90.0, 0.0])

        t_blend = Transform.blend([t1, t2, t3], [0.5, 0.25, 0.25])
        np.testing.assert_allclose(t_blend.position, [2.5, 2.5, 0.0], atol=1e-5)
        assert np.isclose(np.linalg.norm(t_blend.quaternion), 1.0)


class TestMeshObjectTransformIntegration:
    def test_mesh_object_transform_property(self):
        box = BoxModel(2.0, 2.0, 2.0)
        assert isinstance(box.transform, Transform)
        assert isinstance(box.get_transform(), Transform)

        # Mutate through transform setter
        new_tf = Transform.from_position(10, 20, 30).rotate_z(45).scale_by(2.0)
        box.transform = new_tf
        np.testing.assert_allclose(box.position, [10, 20, 30])
        np.testing.assert_allclose(box.scale, [2.0, 2.0, 2.0])
        np.testing.assert_allclose(box.euler_angles[2], 45.0, atol=1e-4)

    def test_mesh_object_set_and_apply_transform(self):
        box = BoxModel(1.0, 1.0, 1.0)
        box.set_transform(Transform.from_position(5, 0, 0))
        np.testing.assert_allclose(box.position, [5, 0, 0])

        # apply_transform post-multiplies
        box.apply_transform(Transform.from_position(0, 5, 0))
        np.testing.assert_allclose(box.position, [5, 5, 0])

    def test_mesh_object_backward_compatibility_properties(self):
        box = BoxModel(2.0, 2.0, 2.0)
        box.position = [1.0, 2.0, 3.0]
        np.testing.assert_allclose(box._position, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(box.transform.position, [1.0, 2.0, 3.0])

        box.scale = 3.0
        np.testing.assert_allclose(box._scale, [3.0, 3.0, 3.0])
        np.testing.assert_allclose(box.transform.scale, [3.0, 3.0, 3.0])

        box.rotation = axis_angle_to_matrix([0, 0, 1], 90.0)
        np.testing.assert_allclose(box.rotation_euler[2], 90.0, atol=1e-4)

    def test_hierarchical_world_transform(self):
        group = ObjectGroup(name="Parent")
        group.translate(10, 0, 0)

        child = BoxModel(2.0, 2.0, 2.0, name="Child")
        child.translate(0, 5, 0)
        group.add(child)

        world_tf = child.world_transform
        assert isinstance(world_tf, Transform)
        np.testing.assert_allclose(child.world_position, [10, 5, 0])
        np.testing.assert_allclose(world_tf.position, [10, 5, 0])


class TestEulerOrder:
    def test_all_twelve_orders_exist(self):
        expected_orders = [
            "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX",
            "XYX", "XZX", "YXY", "YZY", "ZXZ", "ZYZ"
        ]
        assert len(EulerOrder) == 12
        for name in expected_orders:
            assert EulerOrder(name).value == name
        assert DEFAULT_EULER_ORDER == EulerOrder.XYZ

    def test_euler_order_from_value_coercion(self):
        assert EulerOrder.from_value("xyz") == EulerOrder.XYZ
        assert EulerOrder.from_value("ZYX") == EulerOrder.ZYX
        assert EulerOrder.from_value("zxz") == EulerOrder.ZXZ
        assert EulerOrder.from_value("invalid", default=EulerOrder.YXZ) == EulerOrder.YXZ
        assert EulerOrder.from_value("unknown") == EulerOrder.XYZ

    @pytest.mark.parametrize("order", list(EulerOrder))
    def test_euler_to_matrix_and_matrix_to_euler_roundtrip(self, order):
        angles = np.array([25.0, -35.0, 45.0], dtype=np.float32)
        R = euler_to_matrix(angles, order=order, degrees=True)
        assert R.shape == (3, 3)
        recovered = matrix_to_euler(R, order=order, degrees=True)
        R_rec = euler_to_matrix(recovered, order=order, degrees=True)
        np.testing.assert_allclose(R_rec, R, atol=1e-4)

    @pytest.mark.parametrize("order", list(EulerOrder))
    def test_euler_to_quat_and_quat_to_euler_roundtrip(self, order):
        angles = np.array([20.0, 30.0, -40.0], dtype=np.float32)
        q = euler_to_quat(angles, order=order, degrees=True)
        assert len(q) == 4
        assert np.isclose(np.linalg.norm(q), 1.0, atol=1e-5)
        recovered = quat_to_euler(q, order=order, degrees=True)
        q_rec = euler_to_quat(recovered, order=order, degrees=True)
        diff = min(np.max(np.abs(q - q_rec)), np.max(np.abs(q + q_rec)))
        assert diff < 1e-4

    def test_transform_custom_euler_order(self):
        t = Transform.from_euler([15, 30, 45], order=EulerOrder.ZYX)
        assert t.euler_order == EulerOrder.ZYX
        zyx_angles = t.get_euler_angles(order=EulerOrder.ZYX)
        np.testing.assert_allclose(zyx_angles, [15, 30, 45], atol=1e-4)

        xyz_angles = t.get_euler_angles(order=EulerOrder.XYZ)
        assert not np.allclose(xyz_angles, [15, 30, 45])

        t.set_euler([10, 20, 30], order=EulerOrder.YXZ)
        assert t.euler_order == EulerOrder.YXZ
        np.testing.assert_allclose(t.get_euler_angles(), [10, 20, 30], atol=1e-4)

    def test_mesh_object_euler_order(self):
        box = BoxModel(2.0, 2.0, 2.0)
        assert box.euler_order == EulerOrder.XYZ
        box.set_euler([30, 45, 60], order=EulerOrder.ZXY)
        assert box.euler_order == EulerOrder.ZXY
        np.testing.assert_allclose(box.get_euler_angles(), [30, 45, 60], atol=1e-4)


def test_homogeneous_vec_helpers_and_debug_assertions():
    from cad.core.geometry.vector import (
        DEBUG_MATH,
        _pos4_normalize_fast,
        _pos4_to_vec3_fast,
        _vec4_to_vec3_fast,
        pos4_normalize,
        pos4_to_vec3,
        vec3_to_pos4,
        vec3_to_vec4,
        vec4_to_vec3,
    )

    assert DEBUG_MATH is True  # automatically enabled under pytest

    p4 = vec3_to_pos4([1.0, 2.0, 3.0])
    assert p4.dtype == np.float64
    np.testing.assert_allclose(p4, [1.0, 2.0, 3.0, 1.0])

    v4 = vec3_to_vec4([1.0, 2.0, 3.0])
    assert v4.dtype == np.float64
    np.testing.assert_allclose(v4, [1.0, 2.0, 3.0, 0.0])

    p3 = pos4_to_vec3(p4)
    assert p3.dtype == np.float32
    np.testing.assert_allclose(p3, [1.0, 2.0, 3.0])

    v3 = vec4_to_vec3(v4)
    assert v3.dtype == np.float32
    np.testing.assert_allclose(v3, [1.0, 2.0, 3.0])

    # Perspective divide / normalize w -> 1.0
    proj = np.array([2.0, 4.0, 6.0, 2.0], dtype=np.float64)
    normed = pos4_normalize(proj)
    assert normed.dtype == np.float64
    np.testing.assert_allclose(normed, [1.0, 2.0, 3.0, 1.0])
    np.testing.assert_allclose(pos4_to_vec3(normed), [1.0, 2.0, 3.0])

    # Debug assertions catch mismatched w
    with pytest.raises(AssertionError, match="w≈1.0"):
        pos4_to_vec3(v4)
    with pytest.raises(AssertionError, match="w≈1.0"):
        pos4_to_vec3(proj)
    with pytest.raises(AssertionError, match="w≈0.0"):
        vec4_to_vec3(p4)
    with pytest.raises(AssertionError, match="non-zero w"):
        pos4_normalize([1.0, 2.0, 3.0, 0.0])

    # Unchecked fast paths work without assertion overhead
    np.testing.assert_allclose(_pos4_to_vec3_fast(p4), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(_vec4_to_vec3_fast(v4), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(_pos4_normalize_fast(proj), [1.0, 2.0, 3.0, 1.0])


def test_transform_vec3_euler_orders_shepperd_and_singular_inverse():
    from cad.core.geometry.transform import (
        EulerOrder,
        Transform,
        axis_angle_to_matrix,
        combine_transforms,
        compose_transform_matrix,
        euler_to_matrix,
        euler_to_quat,
        local_to_world,
        matrix_to_euler,
        matrix_to_quat,
        normalize_vector,
        quat_conjugate,
        quat_inverse,
        quat_multiply,
        quat_to_euler,
        quat_to_matrix,
        transform_normals,
        world_to_local,
    )
    from cad.core.geometry.vector import Vector3

    tf = Transform(position=[10.0, 20.0, 30.0], scale=[2.0, 3.0, 4.0])
    v = Vector3(1.0, 0.0, 0.0)
    assert isinstance(tf.transform_position(v), Vector3)
    assert isinstance(tf.transform_vector(v), Vector3)
    assert isinstance(tf.transform_direction(v), Vector3)
    assert isinstance(tf.transform_normal(v), Vector3)
    assert isinstance(tf.inverse_transform_point(v), Vector3)
    assert len(tf.transform_vector(np.empty((0, 3), dtype=np.float32))) == 0
    assert len(tf.transform_direction(np.empty((0, 3), dtype=np.float32))) == 0
    assert tf.inverse() is not None
    assert Transform(scale=[0.0, 0.0, 0.0]).inverse() is not None
    assert tf.copy() == tf
    assert repr(tf)
    assert (tf == "not_a_transform") is False

    for order in (EulerOrder.XYZ, EulerOrder.ZYX, EulerOrder.YXZ, EulerOrder.ZXY, EulerOrder.XZY, EulerOrder.YZX):
        e = np.array([15.0, -25.0, 40.0], dtype=np.float32)
        q = euler_to_quat(e, order=order)
        R = euler_to_matrix(e, order=order)
        np.testing.assert_allclose(quat_to_matrix(q), R, atol=1e-4)
        assert len(matrix_to_euler(R, order=order)) == 3
        assert len(quat_to_euler(q, order=order)) == 3
        q_id = quat_multiply(q, quat_inverse(q))
        assert abs(q_id[0]) == pytest.approx(1.0, abs=1e-4)
        assert len(quat_conjugate(q)) == 4
        assert len(matrix_to_quat(R)) == 4

    assert axis_angle_to_matrix([0.0, 0.0, 1.0], 90.0).shape == (3, 3)
    np.testing.assert_allclose(axis_angle_to_matrix([0.0, 0.0, 0.0], 0.0), np.eye(3), atol=1e-5)
    tf2 = Transform(position=[5.0, 0.0, 0.0])
    wp = local_to_world(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), tf2.to_matrix())
    lp = world_to_local(wp, tf2.to_matrix())
    np.testing.assert_allclose(lp, [[1.0, 0.0, 0.0]], atol=1e-4)

    assert np.allclose(normalize_vector([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0])
    M1 = compose_transform_matrix([1, 2, 3], euler_to_matrix([0, 90, 0]), [2, 2, 2])
    assert combine_transforms(M1, np.eye(4, dtype=np.float32)).shape == (4, 4)
    assert transform_normals(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), M1).shape == (1, 3)

    for ang_e in ([180.0, 0.0, 0.0], [0.0, 180.0, 0.0], [0.0, 0.0, 180.0], [90.0, 90.0, 0.0], [0.0, -90.0, 45.0]):
        R_180 = euler_to_matrix(ang_e)
        assert np.linalg.norm(matrix_to_quat(R_180)) == pytest.approx(1.0, abs=1e-4)
        assert len(matrix_to_euler(R_180)) == 3

    tf_m = Transform.from_matrix(M1)
    assert tf_m.to_matrix().shape == (4, 4)
    tf_m.position = [1.0, 2.0, 3.0]
    tf_m.rotation_euler = [10.0, 20.0, 30.0]
    tf_m.scale = [1.5, 1.5, 1.5]
    assert tf_m.rotation_matrix.shape == (3, 3)
    assert Transform.identity().position.tolist() == [0.0, 0.0, 0.0]

    for q_test in (
        np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
    ):
        R_q = quat_to_matrix(q_test)
        assert matrix_to_quat(R_q).shape == (4,)
        for ord_e in (EulerOrder.XYZ, EulerOrder.ZYX, EulerOrder.YXZ, EulerOrder.ZXY, EulerOrder.XZY, EulerOrder.YZX):
            assert len(matrix_to_euler(R_q, order=ord_e)) == 3
