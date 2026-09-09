"""
3D Geometric Transformation Utilities.
Provides robust Quaternion, 3x3 Rotation Matrix, 4x4 Homogeneous Transform,
Euler Angles, and Axis-Angle conversion routines for 3D CAD modeling and rendering.
"""

from __future__ import annotations
import math
from typing import Tuple, Sequence, Union, Optional
import numpy as np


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


def euler_to_matrix(rx: float, ry: float, rz: float, degrees: bool = True) -> np.ndarray:
    """
    Convert Euler angles (Roll X, Pitch Y, Yaw Z) to a 3x3 rotation matrix: R = Rz * Ry * Rx.
    
    Args:
        rx, ry, rz: Rotation angles around X, Y, Z axes.
        degrees: If True, angles are in degrees; otherwise radians.
    """
    if degrees:
        rx, ry, rz = math.radians(rx), math.radians(ry), math.radians(rz)

    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    return (Rz @ Ry @ Rx).astype(np.float32)


def matrix_to_euler(R: np.ndarray, degrees: bool = True) -> np.ndarray:
    """
    Extract Euler angles (Roll X, Pitch Y, Yaw Z) in R = Rz * Ry * Rx order from 3x3 rotation matrix.
    """
    r = np.asarray(R, dtype=np.float32)
    
    # sy = -r[2, 0]
    sy = math.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
    singular = sy < 1e-6

    if not singular:
        x = math.atan2(r[2, 1], r[2, 2])
        y = math.atan2(-r[2, 0], sy)
        z = math.atan2(r[1, 0], r[0, 0])
    else:
        x = math.atan2(-r[1, 2], r[1, 1])
        y = math.atan2(-r[2, 0], sy)
        z = 0.0

    res = np.array([x, y, z], dtype=np.float32)
    return np.degrees(res) if degrees else res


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
    position: Sequence[float] = (0.0, 0.0, 0.0),
    rotation: Optional[Union[Sequence[float], np.ndarray]] = None,
    scale: Union[float, Sequence[float]] = 1.0
) -> np.ndarray:
    """
    Create a 4x4 affine transformation matrix: M = T * R * S.
    """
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
            R = euler_to_matrix(r_arr[0], r_arr[1], r_arr[2], degrees=True)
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
    parent_transform: Optional[np.ndarray],
    local_transform: np.ndarray
) -> np.ndarray:
    """
    Combine parent and local 4x4 transformation matrices.
    If parent_transform is None or identity, returns local_transform.
    """
    if parent_transform is None or np.allclose(parent_transform, np.eye(4)):
        return local_transform
    return (parent_transform @ local_transform).astype(np.float32)


def local_to_world(
    points: Union[Sequence[float], np.ndarray],
    transform_matrix: np.ndarray
) -> np.ndarray:
    """
    Transform 3D point(s) from local coordinate space to world coordinate space.
    
    Args:
        points: Array of shape (N, 3) or (3,).
        transform_matrix: 4x4 affine transformation matrix.
        
    Returns:
        Transformed 3D point(s) with matching shape.
    """
    p = np.asarray(points, dtype=np.float32)
    if len(p) == 0:
        return np.empty((0, 3), dtype=np.float32)
    if np.allclose(transform_matrix, np.eye(4)):
        return p.copy()
    
    is_single = (p.ndim == 1)
    pts = p.reshape(-1, 3)
    
    # Linear + Translation
    res = pts @ transform_matrix[:3, :3].T + transform_matrix[:3, 3]
    return res[0] if is_single else res


def world_to_local(
    points: Union[Sequence[float], np.ndarray],
    transform_matrix: np.ndarray
) -> np.ndarray:
    """
    Transform 3D point(s) from world coordinate space to local coordinate space (inverse transform).
    
    Args:
        points: Array of shape (N, 3) or (3,).
        transform_matrix: 4x4 affine transformation matrix.
        
    Returns:
        Local 3D point(s) with matching shape.
    """
    p = np.asarray(points, dtype=np.float32)
    if len(p) == 0:
        return np.empty((0, 3), dtype=np.float32)
    if np.allclose(transform_matrix, np.eye(4)):
        return p.copy()
    
    is_single = (p.ndim == 1)
    pts = p.reshape(-1, 3)

    try:
        M_inv = np.linalg.inv(transform_matrix)
    except np.linalg.LinAlgError:
        M_inv = np.eye(4, dtype=np.float32)

    homo = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float32)])
    res = (homo @ M_inv.T)[:, :3].astype(np.float32)
    return res[0] if is_single else res


def transform_normals(
    normals: Union[Sequence[float], np.ndarray],
    transform_matrix: np.ndarray
) -> np.ndarray:
    """
    Transform 3D normal vector(s) using the inverse-transpose of the linear submatrix.
    
    Args:
        normals: Array of shape (N, 3) or (3,).
        transform_matrix: 4x4 affine transformation matrix.
        
    Returns:
        Normalized transformed normal vectors.
    """
    n = np.asarray(normals, dtype=np.float32)
    if len(n) == 0:
        return np.empty((0, 3), dtype=np.float32)
    if np.allclose(transform_matrix, np.eye(4)):
        return n.copy()

    is_single = (n.ndim == 1)
    norms_arr = n.reshape(-1, 3)

    lin = transform_matrix[:3, :3]
    try:
        lin_inv_t = np.linalg.inv(lin).T
    except np.linalg.LinAlgError:
        lin_inv_t = lin

    transformed = norms_arr @ lin_inv_t.T
    lengths = np.linalg.norm(transformed, axis=-1, keepdims=True)
    safe_lengths = np.where(lengths == 0.0, 1.0, lengths)
    unit_normals = (transformed / safe_lengths).astype(np.float32)
    return unit_normals[0] if is_single else unit_normals


__all__ = [
    "quat_to_matrix",
    "matrix_to_quat",
    "euler_to_matrix",
    "matrix_to_euler",
    "axis_angle_to_matrix",
    "compose_transform_matrix",
    "combine_transforms",
    "local_to_world",
    "world_to_local",
    "transform_normals",
    "normalize_vector",
]

