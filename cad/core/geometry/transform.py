"""
3D Geometric Transformation Utilities.
Provides robust Quaternion, 3x3 Rotation Matrix, 4x4 Homogeneous Transform,
Euler Angles, and Axis-Angle conversion routines for 3D CAD modeling and rendering.
"""

from __future__ import annotations
import math
from typing import Tuple, Sequence, Union, Optional, Any
import numpy as np

from .enums import EulerOrder, DEFAULT_EULER_ORDER
from scipy.spatial.transform import Rotation


def normalize_vector(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize vector to unit length."""
    arr = np.asarray(v, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norm = np.where(norm < eps, 1.0, norm)
    return arr / safe_norm


def quat_to_matrix(q: Sequence[float]) -> np.ndarray:
    """
    Convert a unit quaternion (w, x, y, z) to a 3x3 rotation matrix.
    
    Args:
        q: Quaternion as (w, x, y, z) or [w, x, y, z].
        
    Returns:
        3x3 numpy float32 rotation matrix.
    """
    q_arr = np.asarray(q, dtype=np.float32)
    norm = np.linalg.norm(q_arr)
    if norm < 1e-8:
        return np.eye(3, dtype=np.float32)
    q_arr = q_arr / norm
    w, x, y, z = q_arr[0], q_arr[1], q_arr[2], q_arr[3]

    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)]
    ], dtype=np.float32)


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """
    Convert a 3x3 rotation matrix to a unit quaternion (w, x, y, z).
    Uses Shepperd's algorithm for numerical stability.
    
    Args:
        R: 3x3 rotation matrix.
        
    Returns:
        Quaternion numpy float32 array [w, x, y, z].
    """
    r = np.asarray(R, dtype=np.float32)
    t = float(np.trace(r))

    if t > 0.0:
        s = 0.5 / math.sqrt(t + 1.0)
        w = 0.25 / s
        x = (r[2, 1] - r[1, 2]) * s
        y = (r[0, 2] - r[2, 0]) * s
        z = (r[1, 0] - r[0, 1]) * s
    elif (r[0, 0] > r[1, 1]) and (r[0, 0] > r[2, 2]):
        s = 2.0 * math.sqrt(max(1e-8, 1.0 + r[0, 0] - r[1, 1] - r[2, 2]))
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(max(1e-8, 1.0 + r[1, 1] - r[0, 0] - r[2, 2]))
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-8, 1.0 + r[2, 2] - r[0, 0] - r[1, 1]))
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float32)
    norm = np.linalg.norm(q)
    return q / norm if norm > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def quat_multiply(q1: Sequence[float], q2: Sequence[float]) -> np.ndarray:
    """
    Multiply two quaternions: q = q1 * q2, representing rotation q2 followed by q1.
    Quaternions format: [w, x, y, z].
    """
    q1_arr = np.asarray(q1, dtype=np.float32).flatten()
    q2_arr = np.asarray(q2, dtype=np.float32).flatten()
    w1, x1, y1, z1 = q1_arr[0], q1_arr[1], q1_arr[2], q1_arr[3]
    w2, x2, y2, z2 = q2_arr[0], q2_arr[1], q2_arr[2], q2_arr[3]
    res = np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float32)
    norm = float(np.linalg.norm(res))
    return res / norm if norm > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def quat_conjugate(q: Sequence[float]) -> np.ndarray:
    """Return conjugate of quaternion [w, -x, -y, -z]."""
    arr = np.asarray(q, dtype=np.float32).flatten()
    return np.array([arr[0], -arr[1], -arr[2], -arr[3]], dtype=np.float32)


def quat_inverse(q: Sequence[float]) -> np.ndarray:
    """Return inverse of quaternion."""
    arr = np.asarray(q, dtype=np.float32).flatten()
    norm_sq = float(np.sum(arr * arr))
    if norm_sq < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return np.array([arr[0], -arr[1], -arr[2], -arr[3]], dtype=np.float32) / norm_sq


def quat_slerp(
    q1: Sequence[float],
    q2: Sequence[float],
    t: float,
) -> np.ndarray:
    """
    Spherical Linear Interpolation (SLERP) between two unit quaternions [w, x, y, z].
    Traverses the shortest great-circle arc on the unit 3-sphere with constant angular velocity.

    Args:
        q1: Initial unit quaternion [w, x, y, z].
        q2: Target unit quaternion [w, x, y, z].
        t: Interpolation parameter in [0.0, 1.0].

    Returns:
        Interpolated unit quaternion [w, x, y, z].
    """
    q1_arr = np.asarray(q1, dtype=np.float32).flatten()
    q2_arr = np.asarray(q2, dtype=np.float32).flatten()

    norm1 = float(np.linalg.norm(q1_arr))
    norm2 = float(np.linalg.norm(q2_arr))
    if norm1 > 1e-8:
        q1_arr = q1_arr / norm1
    if norm2 > 1e-8:
        q2_arr = q2_arr / norm2

    dot = float(np.dot(q1_arr, q2_arr))
    if dot < 0.0:
        q2_arr = -q2_arr
        dot = -dot

    if dot > 0.9995:
        res = (1.0 - t) * q1_arr + t * q2_arr
        norm = float(np.linalg.norm(res))
        return (res / norm).astype(np.float32) if norm > 1e-8 else q1_arr.copy()

    theta = math.acos(max(-1.0, min(1.0, dot)))
    sin_theta = math.sin(theta)
    w1 = math.sin((1.0 - t) * theta) / sin_theta
    w2 = math.sin(t * theta) / sin_theta

    res = w1 * q1_arr + w2 * q2_arr
    norm = float(np.linalg.norm(res))
    return (res / norm).astype(np.float32) if norm > 1e-8 else q1_arr.copy()


def quat_nlerp(
    quaternions: Sequence[Sequence[float]],
    weights: Sequence[float],
) -> np.ndarray:
    """
    Normalized Linear Interpolation (NLERP) for multi-quaternion blending with antipodal alignment.
    Industry standard for multi-bone rotational blending (commutativity, pure rotation, zero shear/scale warping).

    Args:
        quaternions: Sequence of N unit quaternions [w, x, y, z].
        weights: Sequence of N scalar weights (e.g. summing to 1.0).

    Returns:
        Blended unit quaternion [w, x, y, z].
    """
    quats = [np.asarray(q, dtype=np.float32).flatten() for q in quaternions]
    w_arr = np.asarray(weights, dtype=np.float32).flatten()

    if len(quats) == 0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    if len(quats) == 1:
        norm = float(np.linalg.norm(quats[0]))
        return (quats[0] / norm).astype(np.float32) if norm > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    normed_quats = []
    for q in quats:
        n = float(np.linalg.norm(q))
        normed_quats.append(q / n if n > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

    ref_idx = int(np.argmax(np.abs(w_arr)))
    q_ref = normed_quats[ref_idx]

    blended = np.zeros(4, dtype=np.float32)
    for q, w in zip(normed_quats, w_arr):
        if abs(w) < 1e-8:
            continue
        sign = 1.0 if float(np.dot(q, q_ref)) >= 0.0 else -1.0
        blended += (w * sign) * q

    norm_b = float(np.linalg.norm(blended))
    if norm_b > 1e-8:
        return (blended / norm_b).astype(np.float32)
    return q_ref.copy()



def quat_to_dual_quat(
    q_rot: Sequence[float],
    trans: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct a unit dual quaternion (qr, qd) representing rigid 3D rotation and translation.
    
    Args:
        q_rot: Unit rotation quaternion [w, x, y, z].
        trans: Translation vector [x, y, z].
        
    Returns:
        Tuple of (qr, qd), where each is a float32 NumPy array of shape (4,):
            - qr: Real unit quaternion [w_r, x_r, y_r, z_r] (rotation).
            - qd: Dual quaternion [w_d, x_d, y_d, z_d] = 0.5 * (trans_quat * qr).
    """
    qr = np.asarray(q_rot, dtype=np.float32).flatten()
    norm = float(np.linalg.norm(qr))
    if norm > 1e-8:
        qr = qr / norm
    else:
        qr = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    t = np.asarray(trans, dtype=np.float32).flatten()
    tx = float(t[0]) if len(t) > 0 else 0.0
    ty = float(t[1]) if len(t) > 1 else 0.0
    tz = float(t[2]) if len(t) > 2 else 0.0

    wr, xr, yr, zr = qr[0], qr[1], qr[2], qr[3]
    qd = 0.5 * np.array([
        - tx * xr - ty * yr - tz * zr,
          tx * wr + ty * zr - tz * yr,
        - tx * zr + ty * wr + tz * xr,
          tx * yr - ty * xr + tz * wr,
    ], dtype=np.float32)

    return qr, qd


def dual_quat_to_quat_and_trans(
    qr: Sequence[float],
    qd: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract unit rotation quaternion [w, x, y, z] and translation vector [x, y, z] from a dual quaternion.
    """
    qr_arr = np.asarray(qr, dtype=np.float32).flatten()
    qd_arr = np.asarray(qd, dtype=np.float32).flatten()

    norm = float(np.linalg.norm(qr_arr))
    if norm > 1e-8:
        qr_arr = qr_arr / norm
        qd_arr = qd_arr / norm

    wr, xr, yr, zr = qr_arr[0], qr_arr[1], qr_arr[2], qr_arr[3]
    wd, xd, yd, zd = qd_arr[0], qd_arr[1], qd_arr[2], qd_arr[3]

    vr = np.array([xr, yr, zr], dtype=np.float32)
    vd = np.array([xd, yd, zd], dtype=np.float32)
    trans = 2.0 * (wr * vd - wd * vr + np.cross(vr, vd))

    return qr_arr, trans.astype(np.float32)


def dual_quat_transform_point(
    qr: Sequence[float],
    qd: Sequence[float],
    point: Union[Sequence[float], np.ndarray],
) -> np.ndarray:
    """
    Transform 3D point(s) using a unit dual quaternion (qr, qd).
    Uses the optimized Kavan closed-form point transformation (zero matrix allocations).
    Supports single point (3,) or batch of points (N, 3).
    """
    p = np.asarray(point, dtype=np.float32)
    is_single = (p.ndim == 1)
    pts = p.reshape(-1, 3)

    qr_arr, trans = dual_quat_to_quat_and_trans(qr, qd)
    wr = qr_arr[0]
    vr = qr_arr[1:4]

    temp = np.cross(vr, pts) + wr * pts
    res = pts + 2.0 * np.cross(vr, temp) + trans

    return res[0] if is_single else res

def euler_to_matrix(
    rx: Union[float, Sequence[float]],
    ry: Optional[float] = None,
    rz: Optional[float] = None,
    order: Union[str, EulerOrder] = EulerOrder.XYZ,
    degrees: bool = True,
) -> np.ndarray:
    """
    Convert Euler angles to a 3x3 rotation matrix using the specified rotation order.
    Supports all 12 Tait-Bryan and Proper Euler sequences via EulerOrder enum.
    Default order is EulerOrder.XYZ (intrinsic R = Rz * Ry * Rx).
    """
    if isinstance(rx, (list, tuple, np.ndarray)):
        arr = np.asarray(rx, dtype=np.float32).flatten()
        rx, ry, rz = float(arr[0]), float(arr[1]), float(arr[2])
    else:
        ry = 0.0 if ry is None else float(ry)
        rz = 0.0 if rz is None else float(rz)

    seq = EulerOrder.from_value(order).value.lower()
    return Rotation.from_euler(seq, [rx, ry, rz], degrees=degrees).as_matrix().astype(np.float32)


def matrix_to_euler(
    R: np.ndarray,
    order: Union[str, EulerOrder] = EulerOrder.XYZ,
    degrees: bool = True,
) -> np.ndarray:
    """
    Extract Euler angles in the specified rotation order from a 3x3 rotation matrix.
    Supports all 12 Tait-Bryan and Proper Euler sequences via EulerOrder enum.
    Default order is EulerOrder.XYZ (intrinsic R = Rz * Ry * Rx).
    """
    seq = EulerOrder.from_value(order).value.lower()
    res = Rotation.from_matrix(R).as_euler(seq, degrees=degrees)
    return np.asarray(res, dtype=np.float32)


def quat_to_euler(
    q: Sequence[float],
    order: Union[str, EulerOrder] = EulerOrder.XYZ,
    degrees: bool = True,
) -> np.ndarray:
    """
    Directly convert unit quaternion [w, x, y, z] to Euler angles in the specified rotation order.
    Supports all 12 Tait-Bryan and Proper Euler sequences via EulerOrder enum.
    Default order is EulerOrder.XYZ.
    """
    q_arr = np.asarray(q, dtype=np.float32).flatten()
    norm = float(np.linalg.norm(q_arr))
    if norm < 1e-8:
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)
    w, x, y, z = q_arr / norm

    # scipy expects [x, y, z, w]
    rot = Rotation.from_quat([x, y, z, w])
    seq = EulerOrder.from_value(order).value.lower()
    res = rot.as_euler(seq, degrees=degrees)
    return np.asarray(res, dtype=np.float32)


def euler_to_quat(
    rx: Union[float, Sequence[float]],
    ry: Optional[float] = None,
    rz: Optional[float] = None,
    order: Union[str, EulerOrder] = EulerOrder.XYZ,
    degrees: bool = True,
) -> np.ndarray:
    """
    Directly convert Euler angles to a unit quaternion [w, x, y, z] in the specified rotation order.
    Supports all 12 Tait-Bryan and Proper Euler sequences via EulerOrder enum.
    Default order is EulerOrder.XYZ.
    """
    if isinstance(rx, (list, tuple, np.ndarray)):
        arr = np.asarray(rx, dtype=np.float32).flatten()
        rx, ry, rz = float(arr[0]), float(arr[1]), float(arr[2])
    else:
        ry = 0.0 if ry is None else float(ry)
        rz = 0.0 if rz is None else float(rz)

    seq = EulerOrder.from_value(order).value.lower()
    rot = Rotation.from_euler(seq, [rx, ry, rz], degrees=degrees)
    qx, qy, qz, qw = rot.as_quat()
    return np.array([qw, qx, qy, qz], dtype=np.float32)


def axis_angle_to_matrix(axis: Sequence[float], angle_degrees: float) -> np.ndarray:
    """
    Convert an arbitrary rotation axis and angle into a 3x3 rotation matrix (Rodrigues' formula).
    """
    ax = np.asarray(axis, dtype=np.float32)
    norm = np.linalg.norm(ax)
    angle_rad = math.radians(angle_degrees)

    if norm < 1e-8 or abs(angle_rad) < 1e-8:
        return np.eye(3, dtype=np.float32)

    x, y, z = ax / norm
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    c1 = 1.0 - c

    return np.array([
        [c + x * x * c1,     x * y * c1 - z * s, x * z * c1 + y * s],
        [y * x * c1 + z * s, c + y * y * c1,     y * z * c1 - x * s],
        [z * x * c1 - y * s, z * y * c1 + x * s, c + z * z * c1]
    ], dtype=np.float32)


def compose_transform_matrix(
    position: Union[Sequence[float], Any] = (0.0, 0.0, 0.0),
    rotation: Optional[Union[Sequence[float], np.ndarray]] = None,
    scale: Union[float, Sequence[float]] = 1.0,
    *,
    euler_order: Union[str, EulerOrder] = EulerOrder.XYZ,
) -> np.ndarray:
    """
    Create a 4x4 affine transformation matrix: M = T * R * S.
    """
    if hasattr(position, "to_matrix"):
        return position.to_matrix()

    pos = np.asarray(position, dtype=np.float32).reshape(3)
    
    if rotation is None:
        R = np.eye(3, dtype=np.float32)
    else:
        r_arr = np.asarray(rotation, dtype=np.float32)
        if r_arr.shape == (3, 3):
            R = r_arr
        elif r_arr.size == 4:
            R = quat_to_matrix(r_arr)
        elif r_arr.size == 3:
            R = euler_to_matrix(r_arr, order=euler_order, degrees=True)
        else:
            R = np.eye(3, dtype=np.float32)

    if isinstance(scale, (int, float, np.number)):
        s = np.array([scale, scale, scale], dtype=np.float32)
    else:
        s = np.asarray(scale, dtype=np.float32).reshape(3)

    M = np.eye(4, dtype=np.float32)
    M[:3, :3] = R * s[np.newaxis, :]
    M[:3, 3] = pos
    return M


def combine_transforms(
    parent_transform: Optional[Union[np.ndarray, Any]],
    local_transform: Union[np.ndarray, Any]
) -> np.ndarray:
    """
    Combine parent and local 4x4 transformation matrices.
    If parent_transform is None or identity, returns local_transform.
    """
    p_mat = parent_transform.to_matrix() if hasattr(parent_transform, "to_matrix") else parent_transform
    l_mat = local_transform.to_matrix() if hasattr(local_transform, "to_matrix") else local_transform
    if p_mat is None or np.allclose(p_mat, np.eye(4)):
        return l_mat
    return (p_mat @ l_mat).astype(np.float32)


def local_to_world(
    points: Union[Sequence[float], np.ndarray, Any],
    transform_matrix: Union[np.ndarray, Any]
) -> np.ndarray:
    """
    Transform 3D point(s) from local coordinate space to world coordinate space.
    
    Args:
        points: Array of shape (N, 3) or (3,).
        transform_matrix: 4x4 affine transformation matrix or Transform.
        
    Returns:
        Transformed 3D point(s) with matching shape.
    """
    mat = transform_matrix.to_matrix() if hasattr(transform_matrix, "to_matrix") else transform_matrix
    p = np.asarray(points, dtype=np.float32)
    if len(p) == 0:
        return np.empty((0, 3), dtype=np.float32)
    if np.allclose(mat, np.eye(4)):
        return p.copy()
    
    is_single = (p.ndim == 1)
    pts = p.reshape(-1, 3)
    
    # Linear + Translation
    res = pts @ mat[:3, :3].T + mat[:3, 3]
    return res[0] if is_single else res


def world_to_local(
    points: Union[Sequence[float], np.ndarray, Any],
    transform_matrix: Union[np.ndarray, Any]
) -> np.ndarray:
    """
    Transform 3D point(s) from world coordinate space to local coordinate space (inverse transform).
    
    Args:
        points: Array of shape (N, 3) or (3,).
        transform_matrix: 4x4 affine transformation matrix or Transform.
        
    Returns:
        Local 3D point(s) with matching shape.
    """
    mat = transform_matrix.to_matrix() if hasattr(transform_matrix, "to_matrix") else transform_matrix
    p = np.asarray(points, dtype=np.float32)
    if len(p) == 0:
        return np.empty((0, 3), dtype=np.float32)
    if np.allclose(mat, np.eye(4)):
        return p.copy()
    
    is_single = (p.ndim == 1)
    pts = p.reshape(-1, 3)

    try:
        M_inv = np.linalg.inv(mat)
    except np.linalg.LinAlgError:
        M_inv = np.eye(4, dtype=np.float32)

    res = (pts @ M_inv[:3, :3].T + M_inv[:3, 3]).astype(np.float32)
    return res[0] if is_single else res


def transform_normals(
    normals: Union[Sequence[float], np.ndarray, Any],
    transform_matrix: Union[np.ndarray, Any]
) -> np.ndarray:
    """
    Transform 3D normal vector(s) using the inverse-transpose of the linear submatrix.
    
    Args:
        normals: Array of shape (N, 3) or (3,).
        transform_matrix: 4x4 affine transformation matrix or Transform.
        
    Returns:
        Normalized transformed normal vectors.
    """
    mat = transform_matrix.to_matrix() if hasattr(transform_matrix, "to_matrix") else transform_matrix
    n = np.asarray(normals, dtype=np.float32)
    if len(n) == 0:
        return np.empty((0, 3), dtype=np.float32)
    if np.allclose(mat, np.eye(4)):
        return n.copy()

    is_single = (n.ndim == 1)
    norms_arr = n.reshape(-1, 3)

    lin = mat[:3, :3]
    try:
        lin_inv_t = np.linalg.inv(lin).T
    except np.linalg.LinAlgError:
        lin_inv_t = lin

    transformed = norms_arr @ lin_inv_t.T
    lengths = np.linalg.norm(transformed, axis=-1, keepdims=True)
    safe_lengths = np.where(lengths == 0.0, 1.0, lengths)
    unit_normals = (transformed / safe_lengths).astype(np.float32)
    return unit_normals[0] if is_single else unit_normals


class Transform:
    """
    Affine 3D spatial transformation entity.
    Encapsulates translation (position), rotation (stored as unit quaternion [w, x, y, z]),
    and 3D scale factors.
    
    Supports intuitive algebra operators:
      - Multiplication / Composition: `T1 @ T2` or `T1 * T2`
      - Point transformation: `T @ point` or `T.transform_point(point)`
      - Vector transformation: `T.transform_vector(vector)`
      - Direction transformation: `T.transform_direction(dir)`
      - Normal transformation: `T.transform_normal(normal)`
      - Inversion: `~T` or `T.inverse()`
    """

    def __init__(
        self,
        position: Optional[Union[Sequence[float], np.ndarray]] = None,
        rotation: Optional[Union[Sequence[float], np.ndarray]] = None,
        scale: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        *,
        quaternion: Optional[Union[Sequence[float], np.ndarray]] = None,
        euler_order: Union[str, EulerOrder] = EulerOrder.XYZ,
    ) -> None:
        self._euler_order: EulerOrder = EulerOrder.from_value(euler_order)

        # Position [x, y, z]
        if position is None:
            self._position: np.ndarray = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        elif isinstance(position, (int, float, np.number)):
            self._position = np.array([position, position, position], dtype=np.float32)
        else:
            arr = np.asarray(position, dtype=np.float32).flatten()
            self._position = arr[:3].copy() if len(arr) >= 3 else np.pad(arr, (0, 3 - len(arr)))

        # Rotation quaternion [w, x, y, z]
        rot_input = quaternion if quaternion is not None else rotation
        if rot_input is None:
            self._quaternion: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        else:
            arr = np.asarray(rot_input, dtype=np.float32)
            if arr.shape == (3, 3):
                self._quaternion = matrix_to_quat(arr)
            elif arr.size == 4:
                q = arr.flatten()
                norm = float(np.linalg.norm(q))
                self._quaternion = (q / norm).astype(np.float32) if norm > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif arr.size >= 3:
                flat = arr.flatten()
                self._quaternion = euler_to_quat(flat, order=self._euler_order, degrees=True)
            else:
                self._quaternion = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        # Scale [sx, sy, sz]
        if scale is None:
            self._scale: np.ndarray = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        elif isinstance(scale, (int, float, np.number)):
            self._scale = np.array([scale, scale, scale], dtype=np.float32)
        else:
            arr = np.asarray(scale, dtype=np.float32).flatten()
            self._scale = arr[:3].copy() if len(arr) >= 3 else np.pad(arr, (0, 3 - len(arr)))

    # ---------------- Properties ----------------

    @property
    def position(self) -> np.ndarray:
        """3D Position vector [X, Y, Z] in millimeters."""
        return self._position

    @position.setter
    def position(self, val: Union[float, Sequence[float], np.ndarray]) -> None:
        if isinstance(val, (int, float, np.number)):
            self._position = np.array([val, val, val], dtype=np.float32)
        else:
            arr = np.asarray(val, dtype=np.float32).flatten()
            self._position = arr[:3].copy() if len(arr) >= 3 else np.pad(arr, (0, 3 - len(arr)))

    @property
    def x(self) -> float:
        return float(self._position[0])

    @x.setter
    def x(self, val: float) -> None:
        self._position[0] = float(val)

    @property
    def y(self) -> float:
        return float(self._position[1])

    @y.setter
    def y(self, val: float) -> None:
        self._position[1] = float(val)

    @property
    def z(self) -> float:
        return float(self._position[2])

    @z.setter
    def z(self, val: float) -> None:
        self._position[2] = float(val)

    @property
    def quaternion(self) -> np.ndarray:
        """Rotation as unit quaternion [w, x, y, z]."""
        return self._quaternion

    @quaternion.setter
    def quaternion(self, val: Sequence[float]) -> None:
        arr = np.asarray(val, dtype=np.float32).flatten()
        norm = float(np.linalg.norm(arr))
        self._quaternion = (arr / norm).astype(np.float32) if norm > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    @property
    def rotation_quaternion(self) -> np.ndarray:
        """Alias for quaternion."""
        return self._quaternion

    @rotation_quaternion.setter
    def rotation_quaternion(self, val: Sequence[float]) -> None:
        self.quaternion = val

    @property
    def rotation(self) -> np.ndarray:
        """Rotation stored as quaternion [w, x, y, z]."""
        return self._quaternion

    @rotation.setter
    def rotation(self, val: Union[Sequence[float], np.ndarray]) -> None:
        arr = np.asarray(val, dtype=np.float32)
        if arr.shape == (3, 3):
            self._quaternion = matrix_to_quat(arr)
        elif arr.size == 4:
            q = arr.flatten()
            norm = float(np.linalg.norm(q))
            self._quaternion = (q / norm).astype(np.float32) if norm > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        elif arr.size >= 3:
            flat = arr.flatten()
            self._quaternion = euler_to_quat(flat, order=self._euler_order, degrees=True)
        else:
            raise ValueError(f"Invalid rotation input of shape {arr.shape}.")

    @property
    def rotation_matrix(self) -> np.ndarray:
        """3x3 Rotation matrix corresponding to current quaternion."""
        return quat_to_matrix(self._quaternion)

    @rotation_matrix.setter
    def rotation_matrix(self, val: np.ndarray) -> None:
        self.rotation = val

    @property
    def euler_order(self) -> EulerOrder:
        """Active Euler angle rotation order for this transform (default: EulerOrder.XYZ)."""
        return self._euler_order

    @euler_order.setter
    def euler_order(self, val: Union[str, EulerOrder]) -> None:
        self._euler_order = EulerOrder.from_value(val)

    def get_euler_angles(self, order: Optional[Union[str, EulerOrder]] = None, degrees: bool = True) -> np.ndarray:
        """
        Get Euler angles in specified or active rotation order.

        Args:
            order: EulerOrder enum or string name (e.g. EulerOrder.XYZ, 'ZYX', etc.).
                   If None, uses self.euler_order.
            degrees: Whether angles are in degrees (default True) or radians.
        """
        ord_val = self._euler_order if order is None else EulerOrder.from_value(order)
        return quat_to_euler(self._quaternion, order=ord_val, degrees=degrees)

    @property
    def euler_angles(self) -> np.ndarray:
        """Rotation as Euler angles [Roll X, Pitch Y, Yaw Z] in degrees using active euler_order."""
        return self.get_euler_angles(order=self._euler_order, degrees=True)

    @euler_angles.setter
    def euler_angles(self, val: Sequence[float]) -> None:
        self._quaternion = euler_to_quat(val, order=self._euler_order, degrees=True)

    @property
    def rotation_euler(self) -> np.ndarray:
        """Alias for euler_angles."""
        return self.euler_angles

    @rotation_euler.setter
    def rotation_euler(self, val: Sequence[float]) -> None:
        self.euler_angles = val

    @property
    def scale(self) -> np.ndarray:
        """3D Scale vector [Scale X, Scale Y, Scale Z]."""
        return self._scale

    @scale.setter
    def scale(self, val: Union[float, Sequence[float], np.ndarray]) -> None:
        if isinstance(val, (int, float, np.number)):
            self._scale = np.array([val, val, val], dtype=np.float32)
        else:
            arr = np.asarray(val, dtype=np.float32).flatten()
            self._scale = arr[:3].copy() if len(arr) >= 3 else np.pad(arr, (0, 3 - len(arr)))

    @property
    def is_identity(self) -> bool:
        """Return True if this transform has zero translation, identity rotation, and unit scale."""
        p = self._position
        s = self._scale
        q = self._quaternion
        return (
            abs(float(p[0])) < 1e-6
            and abs(float(p[1])) < 1e-6
            and abs(float(p[2])) < 1e-6
            and abs(float(s[0]) - 1.0) < 1e-6
            and abs(float(s[1]) - 1.0) < 1e-6
            and abs(float(s[2]) - 1.0) < 1e-6
            and abs(abs(float(q[0])) - 1.0) < 1e-6
            and abs(float(q[1])) < 1e-6
            and abs(float(q[2])) < 1e-6
            and abs(float(q[3])) < 1e-6
        )

    @property
    def matrix(self) -> np.ndarray:
        """4x4 Homogeneous transformation matrix."""
        return self.to_matrix()

    def to_matrix(self) -> np.ndarray:
        """Generate 4x4 affine transformation matrix: M = T * R * S."""
        return compose_transform_matrix(self._position, self._quaternion, self._scale)

    # ---------------- Factory Constructors ----------------

    @classmethod
    def identity(cls) -> Transform:
        """Create identity transform."""
        return cls()

    @classmethod
    def from_matrix(cls, mat: np.ndarray) -> Transform:
        """Decompose a 4x4 transformation matrix into position, quaternion, and scale."""
        M = np.asarray(mat, dtype=np.float32)
        if M.shape != (4, 4):
            raise ValueError(f"Expected (4, 4) transformation matrix, got {M.shape}")
        pos = M[:3, 3].copy()
        R_scaled = M[:3, :3]
        sx = float(np.linalg.norm(R_scaled[:, 0]))
        sy = float(np.linalg.norm(R_scaled[:, 1]))
        sz = float(np.linalg.norm(R_scaled[:, 2]))
        scale = np.array([sx, sy, sz], dtype=np.float32)
        safe_s = np.where(scale < 1e-8, 1.0, scale)
        R = R_scaled / safe_s[np.newaxis, :]
        det = float(np.linalg.det(R))
        if det < 0.0:
            R = -R
            scale = -scale
        quat = matrix_to_quat(R)
        return cls(position=pos, rotation=quat, scale=scale)

    @classmethod
    def from_position(cls, x: float, y: float = 0.0, z: float = 0.0) -> Transform:
        """Create translation-only transform."""
        if isinstance(x, (list, tuple, np.ndarray)):
            pos = x
        else:
            pos = (x, y, z)
        return cls(position=pos)

    @classmethod
    def from_rotation(cls, rotation: Union[Sequence[float], np.ndarray]) -> Transform:
        """Create rotation-only transform."""
        return cls(rotation=rotation)

    @classmethod
    def from_quaternion(cls, w: float, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Transform:
        """Create rotation-only transform from quaternion."""
        if isinstance(w, (list, tuple, np.ndarray)):
            q = w
        else:
            q = (w, x, y, z)
        return cls(quaternion=q)

    @classmethod
    def from_euler(
        cls,
        rx: Union[float, Sequence[float]],
        ry: Optional[float] = None,
        rz: Optional[float] = None,
        order: Union[str, EulerOrder] = EulerOrder.XYZ,
        degrees: bool = True,
    ) -> Transform:
        """
        Create rotation-only transform directly from Euler angles and order.

        Args:
            rx: Angle 1 or sequence of 3 angles [a, b, c].
            ry: Angle 2 (if rx is float).
            rz: Angle 3 (if rx is float).
            order: EulerOrder enum or string name (e.g. EulerOrder.XYZ, 'ZYX', 'YXZ').
            degrees: True if angles are in degrees, False if radians.
        """
        order_enum = EulerOrder.from_value(order)
        q = euler_to_quat(rx, ry, rz, order=order_enum, degrees=degrees)
        return cls(quaternion=q, euler_order=order_enum)

    @classmethod
    def from_axis_angle(cls, axis: Sequence[float], angle_degrees: float) -> Transform:
        """Create rotation-only transform from axis-angle."""
        R = axis_angle_to_matrix(axis, angle_degrees)
        return cls(rotation=R)

    @classmethod
    def from_scale(cls, sx: float, sy: Optional[float] = None, sz: Optional[float] = None) -> Transform:
        """Create scale-only transform."""
        if isinstance(sx, (list, tuple, np.ndarray)):
            s = sx
        elif sy is None and sz is None:
            s = (sx, sx, sx)
        else:
            s = (sx, sy if sy is not None else sx, sz if sz is not None else sx)
        return cls(scale=s)

    # ---------------- Mutation Methods ----------------

    def translate(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, **kwargs: Any) -> Transform:
        """Translate by (dx, dy, dz), vector, or x, y, z keyword arguments."""
        if "x" in kwargs:
            dx = kwargs["x"]
        if "y" in kwargs:
            dy = kwargs["y"]
        if "z" in kwargs:
            dz = kwargs["z"]
        if isinstance(dx, (list, tuple, np.ndarray)):
            d_pos = np.asarray(dx, dtype=np.float32).flatten()[:3]
        else:
            d_pos = np.array([dx, dy, dz], dtype=np.float32)
        self._position = self._position + d_pos
        return self

    def set_position(self, x: float, y: float = 0.0, z: float = 0.0) -> Transform:
        """Set absolute position [X, Y, Z]."""
        if isinstance(x, (list, tuple, np.ndarray)):
            self.position = x
        else:
            self.position = (x, y, z)
        return self

    def rotate_x(self, angle_degrees: float) -> Transform:
        """Rotate around X axis by angle in degrees."""
        rad = math.radians(angle_degrees) * 0.5
        q_rot = np.array([math.cos(rad), math.sin(rad), 0.0, 0.0], dtype=np.float32)
        self._quaternion = quat_multiply(q_rot, self._quaternion)
        return self

    def rotate_y(self, angle_degrees: float) -> Transform:
        """Rotate around Y axis by angle in degrees."""
        rad = math.radians(angle_degrees) * 0.5
        q_rot = np.array([math.cos(rad), 0.0, math.sin(rad), 0.0], dtype=np.float32)
        self._quaternion = quat_multiply(q_rot, self._quaternion)
        return self

    def rotate_z(self, angle_degrees: float) -> Transform:
        """Rotate around Z axis by angle in degrees."""
        rad = math.radians(angle_degrees) * 0.5
        q_rot = np.array([math.cos(rad), 0.0, 0.0, math.sin(rad)], dtype=np.float32)
        self._quaternion = quat_multiply(q_rot, self._quaternion)
        return self

    def rotate_axis_angle(self, axis: Sequence[float], angle_degrees: float) -> Transform:
        """Rotate around arbitrary 3D axis vector by angle in degrees."""
        ax = np.asarray(axis, dtype=np.float32)
        norm = float(np.linalg.norm(ax))
        if norm < 1e-8 or abs(angle_degrees) < 1e-8:
            return self
        ax = ax / norm
        rad = math.radians(angle_degrees) * 0.5
        s = math.sin(rad)
        q_rot = np.array([math.cos(rad), ax[0] * s, ax[1] * s, ax[2] * s], dtype=np.float32)
        self._quaternion = quat_multiply(q_rot, self._quaternion)
        return self

    def rotate_quaternion(self, w: float, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Transform:
        """Rotate by quaternion (w, x, y, z) or sequence [w, x, y, z]."""
        if isinstance(w, (list, tuple, np.ndarray)):
            q = np.asarray(w, dtype=np.float32).flatten()
        else:
            q = np.array([w, x, y, z], dtype=np.float32)
        norm = float(np.linalg.norm(q))
        if norm > 1e-8:
            q = q / norm
        else:
            q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self._quaternion = quat_multiply(q, self._quaternion)
        return self

    def set_rotation(self, rotation: Union[Sequence[float], np.ndarray]) -> Transform:
        """Set rotation using matrix, quaternion, or Euler angles."""
        self.rotation = rotation
        return self

    def set_quaternion(self, w: float, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Transform:
        """Set absolute rotation as quaternion (w, x, y, z)."""
        if isinstance(w, (list, tuple, np.ndarray)):
            self.quaternion = w
        else:
            self.quaternion = (w, x, y, z)
        return self

    def set_euler(
        self,
        rx: Union[float, Sequence[float]],
        ry: Optional[float] = None,
        rz: Optional[float] = None,
        order: Optional[Union[str, EulerOrder]] = None,
        degrees: bool = True,
    ) -> Transform:
        """
        Set absolute rotation from Euler angles and optional order directly into quaternion.

        Args:
            rx: Angle 1 or sequence of 3 angles [a, b, c].
            ry: Angle 2 (if rx is float).
            rz: Angle 3 (if rx is float).
            order: Optional new EulerOrder to configure and apply.
            degrees: True if degrees, False if radians.
        """
        if order is not None:
            self._euler_order = EulerOrder.from_value(order)
        self._quaternion = euler_to_quat(rx, ry, rz, order=self._euler_order, degrees=degrees)
        return self

    def scale_by(self, sx: float, sy: Optional[float] = None, sz: Optional[float] = None) -> Transform:
        """Multiply scale factors."""
        if isinstance(sx, (list, tuple, np.ndarray)):
            s = np.asarray(sx, dtype=np.float32).flatten()[:3]
        elif sy is None and sz is None:
            s = np.array([sx, sx, sx], dtype=np.float32)
        else:
            s = np.array([sx, sy if sy is not None else 1.0, sz if sz is not None else 1.0], dtype=np.float32)
        self._scale = self._scale * s
        return self

    def set_scale(self, sx: float, sy: Optional[float] = None, sz: Optional[float] = None) -> Transform:
        """Set absolute scale vector [Scale X, Scale Y, Scale Z]."""
        if isinstance(sx, (list, tuple, np.ndarray)):
            self.scale = sx
        elif sy is None and sz is None:
            self.scale = (sx, sx, sx)
        else:
            self.scale = (sx, sy if sy is not None else sx, sz if sz is not None else sx)
        return self

    def reset(self) -> Transform:
        """Reset translation to [0,0,0], rotation to identity, and scale to [1,1,1]."""
        self._position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self._quaternion = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self._scale = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        return self

    # ---------------- Point, Vector, Normal Transformations ----------------

    def transform_point(self, point: Union[Sequence[float], np.ndarray, Any]) -> Any:
        """
        Transform 3D point(s) from local coordinate space to transformed coordinate space.
        Applies Scale, Rotation, and Translation: p' = R * (scale * p) + position.
        """
        if hasattr(point, "x") and hasattr(point, "y") and hasattr(point, "z") and not isinstance(point, np.ndarray):
            pts = np.array([point.x, point.y, point.z], dtype=np.float32)
            res = local_to_world(pts, self.to_matrix())
            return type(point)(res[0], res[1], res[2])
        return local_to_world(point, self.to_matrix())

    def transform_position(self, point: Union[Sequence[float], np.ndarray, Any]) -> Any:
        """Alias for transform_point."""
        return self.transform_point(point)

    def transform_vector(self, vector: Union[Sequence[float], np.ndarray, Any]) -> Any:
        """
        Transform 3D direction vector(s) ignoring translation: v' = R * (scale * v).
        """
        if hasattr(vector, "x") and hasattr(vector, "y") and hasattr(vector, "z") and not isinstance(vector, np.ndarray):
            v_arr = np.array([vector.x, vector.y, vector.z], dtype=np.float32)
            res = self.transform_vector(v_arr)
            return type(vector)(res[0], res[1], res[2])
        v = np.asarray(vector, dtype=np.float32)
        if len(v) == 0:
            return np.empty((0, 3), dtype=np.float32)
        is_single = (v.ndim == 1)
        arr = v.reshape(-1, 3)
        R = self.rotation_matrix
        scaled = arr * self._scale[np.newaxis, :]
        res = (scaled @ R.T).astype(np.float32)
        return res[0] if is_single else res

    def transform_direction(self, direction: Union[Sequence[float], np.ndarray, Any]) -> Any:
        """
        Transform 3D unit direction vector(s) applying rotation only (ignoring scale and translation).
        """
        if hasattr(direction, "x") and hasattr(direction, "y") and hasattr(direction, "z") and not isinstance(direction, np.ndarray):
            d_arr = np.array([direction.x, direction.y, direction.z], dtype=np.float32)
            res = self.transform_direction(d_arr)
            return type(direction)(res[0], res[1], res[2])
        d = np.asarray(direction, dtype=np.float32)
        if len(d) == 0:
            return np.empty((0, 3), dtype=np.float32)
        is_single = (d.ndim == 1)
        arr = d.reshape(-1, 3)
        R = self.rotation_matrix
        res = (arr @ R.T).astype(np.float32)
        norms = np.linalg.norm(res, axis=-1, keepdims=True)
        safe_norms = np.where(norms < 1e-8, 1.0, norms)
        res = res / safe_norms
        return res[0] if is_single else res

    def transform_normal(self, normal: Union[Sequence[float], np.ndarray, Any]) -> Any:
        """
        Transform 3D surface normal vector(s) using the inverse-transpose of the linear matrix.
        """
        if hasattr(normal, "x") and hasattr(normal, "y") and hasattr(normal, "z") and not isinstance(normal, np.ndarray):
            n_arr = np.array([normal.x, normal.y, normal.z], dtype=np.float32)
            res = self.transform_normal(n_arr)
            return type(normal)(res[0], res[1], res[2])
        return transform_normals(normal, self.to_matrix())

    def inverse_transform_point(self, point: Union[Sequence[float], np.ndarray, Any]) -> Any:
        """
        Transform 3D point(s) from transformed coordinate space back to local space (inverse transform).
        """
        if hasattr(point, "x") and hasattr(point, "y") and hasattr(point, "z") and not isinstance(point, np.ndarray):
            p_arr = np.array([point.x, point.y, point.z], dtype=np.float32)
            res = world_to_local(p_arr, self.to_matrix())
            return type(point)(res[0], res[1], res[2])
        return world_to_local(point, self.to_matrix())

    def inverse(self) -> Transform:
        """Return the inverse Transform. Uses fast, exact quaternion-conjugate inversion for rigid transforms."""
        if np.allclose(self._scale, 1.0, atol=1e-5):
            q_inv = quat_conjugate(self._quaternion)
            R_inv = quat_to_matrix(q_inv)
            p_inv = - (R_inv @ self._position)
            return Transform(position=p_inv, quaternion=q_inv, scale=self._scale.copy(), euler_order=self._euler_order)

        M = self.to_matrix()
        try:
            M_inv = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            M_inv = np.eye(4, dtype=np.float32)
        return Transform.from_matrix(M_inv)


    def to_dual_quaternion(self) -> Tuple[np.ndarray, np.ndarray]:
        """Convert this Transform's rotation and translation to a unit dual quaternion (qr, qd)."""
        return quat_to_dual_quat(self._quaternion, self._position)

    @property
    def dual_quaternion(self) -> Tuple[np.ndarray, np.ndarray]:
        """Alias for to_dual_quaternion()."""
        return self.to_dual_quaternion()

    @classmethod
    def from_dual_quaternion(
        cls,
        qr: Sequence[float],
        qd: Sequence[float],
        scale: Optional[Union[float, Sequence[float]]] = None,
    ) -> Transform:
        """Create a Transform from a unit dual quaternion (qr, qd)."""
        quat, trans = dual_quat_to_quat_and_trans(qr, qd)
        return cls(position=trans, quaternion=quat, scale=scale)

    def delta_to(self, target: "Transform") -> "Transform":
        """
        Compute relative delta Transform to reach target from self:
        delta = target @ ~self, such that delta @ self == target.
        """
        return target @ self.inverse()

    @property
    def shape(self) -> Tuple[int, int]:
        """Matrix dimension compatibility property (4, 4)."""
        return (4, 4)

    def __array__(self, dtype=None) -> np.ndarray:
        """NumPy array protocol support: allows Transform to be passed directly to np.asarray(), np.allclose, etc."""
        mat = self.to_matrix()
        return mat.astype(dtype) if dtype is not None else mat

    def __getitem__(self, item: Any) -> Any:
        """Matrix indexing support: allows accessing rows, cols, or slices like tf[:3, 3] or tf[row, col]."""
        return self.to_matrix()[item]

    # ---------------- Operators ----------------

    def __matmul__(self, other: Any) -> Any:
        """
        Transform composition or point/vector transformation:
          - `T1 @ T2`: Compose two transforms (T1 applied after T2).
          - `T @ M`: Compose Transform with 4x4 matrix.
          - `T @ point`: Transform 3D point or Vector3.
        """
        if isinstance(other, Transform):
            return Transform.from_matrix(self.to_matrix() @ other.to_matrix())
        if hasattr(other, "x") and hasattr(other, "y") and hasattr(other, "z") and not isinstance(other, np.ndarray):
            return self.transform_point(other)
        if isinstance(other, np.ndarray) and other.shape == (4, 4):
            return Transform.from_matrix(self.to_matrix() @ other)
        if isinstance(other, (np.ndarray, list, tuple)):
            return self.transform_point(other)
        return NotImplemented

    def __rmatmul__(self, other: Any) -> Any:
        """Right matrix multiplication support: M_4x4 @ T."""
        if isinstance(other, Transform):
            return Transform.from_matrix(other.to_matrix() @ self.to_matrix())
        if isinstance(other, np.ndarray) and other.shape == (4, 4):
            return Transform.from_matrix(other @ self.to_matrix())
        return NotImplemented

    def __mul__(self, other: Any) -> Any:
        """
        Multiplication operator:
          - `T1 * T2`: Compose two transforms.
          - `T * scalar`: Scale translation and scale.
          - `T * point`: Transform point.
        """
        if isinstance(other, Transform):
            return self @ other
        if isinstance(other, (int, float, np.number)):
            return Transform(
                position=self._position * float(other),
                rotation=self._quaternion.copy(),
                scale=self._scale * float(other),
            )
        if hasattr(other, "x") and hasattr(other, "y") and hasattr(other, "z") and not isinstance(other, np.ndarray):
            return self.transform_point(other)
        if isinstance(other, (np.ndarray, list, tuple)):
            return self.transform_point(other)
        return NotImplemented

    def __rmul__(self, other: Any) -> Any:
        if isinstance(other, (int, float, np.number)):
            return self * other
        return NotImplemented

    def __invert__(self) -> Transform:
        """`~T`: Invert transform."""
        return self.inverse()

    def slerp(self, other: "Transform", t: float) -> "Transform":
        """
        Spherical linear interpolation between this transform and another transform.
        Translation and scale are linearly interpolated (LERP); rotation is interpolated along the shortest spherical arc (SLERP).
        """
        t_val = float(t)
        new_pos = (1.0 - t_val) * self._position + t_val * other._position
        new_scale = (1.0 - t_val) * self._scale + t_val * other._scale
        new_quat = quat_slerp(self._quaternion, other._quaternion, t_val)
        return Transform(position=new_pos, quaternion=new_quat, scale=new_scale, euler_order=self._euler_order)

    def nlerp(self, other: "Transform", t: float) -> "Transform":
        """
        Normalized linear interpolation between this transform and another transform.
        Translation and scale are linearly interpolated (LERP); rotation is interpolated via NLERP with antipodal alignment.
        """
        t_val = float(t)
        new_pos = (1.0 - t_val) * self._position + t_val * other._position
        new_scale = (1.0 - t_val) * self._scale + t_val * other._scale
        new_quat = quat_nlerp([self._quaternion, other._quaternion], [1.0 - t_val, t_val])
        return Transform(position=new_pos, quaternion=new_quat, scale=new_scale, euler_order=self._euler_order)

    @classmethod
    def blend(
        cls,
        transforms: Sequence["Transform"],
        weights: Sequence[float],
        method: str = "nlerp",
    ) -> "Transform":
        """
        Blend multiple Transforms using weighted LERP for position/scale and NLERP/SLERP for rotation.
        
        Args:
            transforms: Sequence of Transform instances.
            weights: Blending weights for each transform (summing to 1.0).
            method: Rotation interpolation method ('nlerp' or 'slerp'). Defaults to 'nlerp'.
        """
        if len(transforms) == 0:
            return cls()
        if len(transforms) == 1:
            return transforms[0].copy()

        w_arr = np.asarray(weights, dtype=np.float32)
        total_w = float(np.sum(w_arr))
        norm_w = w_arr / total_w if total_w > 1e-8 else np.ones(len(transforms), dtype=np.float32) / len(transforms)

        blended_pos = np.zeros(3, dtype=np.float32)
        blended_scale = np.zeros(3, dtype=np.float32)
        quats = []

        for tf, w in zip(transforms, norm_w):
            blended_pos += w * tf.position
            blended_scale += w * tf.scale
            quats.append(tf.quaternion)

        if method == "slerp" and len(transforms) == 2:
            t = float(norm_w[1])
            blended_quat = quat_slerp(quats[0], quats[1], t)
        else:
            blended_quat = quat_nlerp(quats, norm_w)

        return cls(position=blended_pos, quaternion=blended_quat, scale=blended_scale)

    def __eq__(self, other: Any) -> bool:
        """Fast component-wise equality check (position, scale, and antipodal quaternion rotation)."""
        if not isinstance(other, Transform):
            return False
        if not np.allclose(self._position, other._position, atol=1e-5):
            return False
        if not np.allclose(self._scale, other._scale, atol=1e-5):
            return False
        dot = abs(float(np.dot(self._quaternion, other._quaternion)))
        return dot >= (1.0 - 1e-4)

    def copy(self) -> Transform:
        """Return deep independent copy of this Transform."""
        return Transform(
            position=self._position.copy(),
            rotation=self._quaternion.copy(),
            scale=self._scale.copy(),
            euler_order=self._euler_order,
        )

    def clone(self) -> Transform:
        """Alias for copy()."""
        return self.copy()

    def __copy__(self) -> Transform:
        return self.copy()

    def __deepcopy__(self, memo: Any) -> Transform:
        return self.copy()

    def __repr__(self) -> str:
        pos = np.round(self._position, 4).tolist()
        euler = np.round(self.euler_angles, 4).tolist()
        scl = np.round(self._scale, 4).tolist()
        return f"Transform(position={pos}, euler_deg={euler}, order={self._euler_order.value}, scale={scl})"


__all__ = [
    "Transform",
    "EulerOrder",
    "DEFAULT_EULER_ORDER",
    "quat_to_matrix",
    "matrix_to_quat",
    "quat_multiply",
    "quat_conjugate",
    "quat_inverse",
    "quat_slerp",
    "quat_nlerp",
    "euler_to_matrix",
    "matrix_to_euler",
    "quat_to_euler",
    "euler_to_quat",
    "axis_angle_to_matrix",
    "compose_transform_matrix",
    "combine_transforms",
    "local_to_world",
    "world_to_local",
    "transform_normals",
    "normalize_vector",
    "quat_to_dual_quat",
    "dual_quat_to_quat_and_trans",
    "dual_quat_transform_point",
]


