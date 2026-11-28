"""
Lightweight Cross-Platform Inverse Kinematics (IK) Solvers.

Provides:
- ``solve_two_bone_ik``: Exact analytical closed-form 2-bone IK (for arms & legs) with pole-vector control.
- ``solve_fabrik_ik``: Forward And Backward Reaching Inverse Kinematics for arbitrary N-bone chains.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence
import numpy as np

from ..geometry.bone import Bone
from ..geometry.transform import Transform


def _rotation_between_vectors(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Return 3x3 shortest-arc rotation matrix mapping unit vector ``u`` onto unit vector ``v``."""
    u = u / max(1e-12, float(np.linalg.norm(u)))
    v = v / max(1e-12, float(np.linalg.norm(v)))
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 0.999999:
        return np.eye(3, dtype=np.float64)
    if dot < -0.999999:
        ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(u, ref)
        axis /= max(1e-12, float(np.linalg.norm(axis)))
        # 180 deg rotation: R = 2 a a^T - I
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    axis = np.cross(u, v)
    s = float(np.linalg.norm(axis))
    axis = axis / max(1e-12, s)
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - dot) * (K @ K)


def _aim_bone_world_tail(bone: Bone, desired_tail: np.ndarray) -> None:
    """Rotate ``bone`` in place around its world head so its +Z shaft points toward ``desired_tail``."""
    head = np.asarray(bone.world_head, dtype=np.float64)
    R_curr = np.asarray(bone.world_rotation_matrix, dtype=np.float64)
    z_curr = R_curr[:, 2]
    vec = np.asarray(desired_tail, dtype=np.float64) - head
    v_norm = float(np.linalg.norm(vec))
    if v_norm < 1e-8:
        return
    R_delta = _rotation_between_vectors(z_curr, vec / v_norm)
    R_new = R_delta @ R_curr

    T_world = np.eye(4, dtype=np.float64)
    T_world[:3, :3] = R_new
    T_world[:3, 3] = head

    parent = getattr(bone, "_parent", None)
    if parent is not None and hasattr(parent, "world_transform_matrix"):
        parent_M = np.asarray(parent.world_transform_matrix, dtype=np.float64)
        try:
            T_local = np.linalg.inv(parent_M) @ T_world
        except np.linalg.LinAlgError:
            T_local = T_world
    else:
        T_local = T_world

    bone.transform = Transform(
        position=T_local[:3, 3].astype(np.float32),
        rotation=T_local[:3, :3].astype(np.float32),
        scale=bone.scale.copy(),
    )


def solve_two_bone_ik(
    upper_bone: Bone,
    lower_bone: Bone,
    target_pos: Sequence[float],
    *,
    pole_vector: Optional[Sequence[float]] = None,
) -> float:
    """
    Exact closed-form analytical 2-bone Inverse Kinematics (for arms & legs).

    Rotates ``upper_bone`` and ``lower_bone`` so ``lower_bone.world_tail`` reaches
    ``target_pos`` (clamped to full reach if beyond ``L1 + L2``), bending cleanly in
    the plane defined by ``pole_vector`` (or the current elbow/knee bend plane if omitted).

    Returns the remaining distance error in mm between ``lower_bone.world_tail`` and ``target_pos``.
    """
    A = np.asarray(upper_bone.world_head, dtype=np.float64)
    B = np.asarray(lower_bone.world_head, dtype=np.float64)
    C = np.asarray(lower_bone.world_tail, dtype=np.float64)
    T = np.asarray(target_pos, dtype=np.float64).reshape(3)

    L1 = max(1e-4, float(np.linalg.norm(B - A)))
    L2 = max(1e-4, float(np.linalg.norm(C - B)))

    at = T - A
    dist = float(np.linalg.norm(at))
    if dist < 1e-6:
        return float(np.linalg.norm(C - T))

    d_clamped = float(np.clip(dist, abs(L1 - L2) + 1e-4, L1 + L2 - 1e-4))
    dir_at = at / dist

    # Determine bend plane normal / pole direction perpendicular to dir_at
    if pole_vector is not None:
        pole_dir = np.asarray(pole_vector, dtype=np.float64).reshape(3)
    else:
        # Infer pole from current elbow/knee offset from line A->C, or local -Y of upper_bone
        ac = C - A
        ac_norm = float(np.linalg.norm(ac))
        if ac_norm > 1e-6:
            proj = A + float(np.dot(B - A, ac / ac_norm)) * (ac / ac_norm)
            pole_dir = B - proj
        else:
            pole_dir = np.zeros(3, dtype=np.float64)
        if float(np.linalg.norm(pole_dir)) < 1e-4:
            pole_dir = -np.asarray(upper_bone.world_rotation_matrix[:, 1], dtype=np.float64)

    pole_perp = pole_dir - float(np.dot(pole_dir, dir_at)) * dir_at
    p_norm = float(np.linalg.norm(pole_perp))
    if p_norm < 1e-6:
        ref = np.array([0.0, 1.0, 0.0]) if abs(dir_at[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        pole_perp = np.cross(dir_at, ref)
        p_norm = float(np.linalg.norm(pole_perp))
    pole_perp = pole_perp / max(1e-12, p_norm)

    # Law of cosines for angle at shoulder/hip A
    cos_a = float(np.clip((L1 * L1 + d_clamped * d_clamped - L2 * L2) / (2.0 * L1 * d_clamped), -1.0, 1.0))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    B_new = A + L1 * (cos_a * dir_at + sin_a * pole_perp)
    C_new = A + d_clamped * dir_at

    _aim_bone_world_tail(upper_bone, B_new)
    _aim_bone_world_tail(lower_bone, C_new)

    return float(np.linalg.norm(np.asarray(lower_bone.world_tail, dtype=np.float64) - T))


def solve_fabrik_ik(
    chain_bones: Sequence[Bone],
    target_pos: Sequence[float],
    *,
    max_iters: int = 12,
    tol_mm: float = 0.2,
) -> float:
    """
    FABRIK (Forward And Backward Reaching Inverse Kinematics) for an ordered serial bone chain.

    Moves the end-effector (``chain_bones[-1].world_tail``) toward ``target_pos`` while keeping
    ``chain_bones[0].world_head`` anchored and preserving all segment lengths.
    Returns the final end-effector distance error in mm.
    """
    chain: List[Bone] = [b for b in chain_bones if isinstance(b, Bone)]
    if not chain:
        return 0.0
    T = np.asarray(target_pos, dtype=np.float64).reshape(3)
    if len(chain) == 1:
        _aim_bone_world_tail(chain[0], T)
        return float(np.linalg.norm(np.asarray(chain[0].world_tail, dtype=np.float64) - T))

    # Extract joint positions P[0..n] and segment lengths L[0..n-1]
    pts = [np.asarray(b.world_head, dtype=np.float64) for b in chain]
    pts.append(np.asarray(chain[-1].world_tail, dtype=np.float64))
    lengths = [max(1e-4, float(np.linalg.norm(pts[i + 1] - pts[i]))) for i in range(len(chain))]
    root = pts[0].copy()
    total_len = sum(lengths)

    if float(np.linalg.norm(T - root)) >= total_len - 1e-4:
        # Target unreachable: stretch straight toward target
        d = T - root
        d /= max(1e-12, float(np.linalg.norm(d)))
        for i in range(len(chain)):
            pts[i + 1] = pts[i] + d * lengths[i]
    else:
        for _ in range(max(1, int(max_iters))):
            if float(np.linalg.norm(pts[-1] - T)) <= float(tol_mm):
                break
            # Forward pass: tip -> root
            pts[-1] = T.copy()
            for i in range(len(chain) - 1, -1, -1):
                v = pts[i] - pts[i + 1]
                nv = float(np.linalg.norm(v))
                pts[i] = pts[i + 1] + (v / max(1e-12, nv)) * lengths[i]
            # Backward pass: root -> tip
            pts[0] = root.copy()
            for i in range(len(chain)):
                v = pts[i + 1] - pts[i]
                nv = float(np.linalg.norm(v))
                pts[i + 1] = pts[i] + (v / max(1e-12, nv)) * lengths[i]

    # Apply solved joint positions top-down via bone rotations
    for i, b in enumerate(chain):
        _aim_bone_world_tail(b, pts[i + 1])

    return float(np.linalg.norm(np.asarray(chain[-1].world_tail, dtype=np.float64) - T))


__all__ = ["solve_two_bone_ik", "solve_fabrik_ik"]
