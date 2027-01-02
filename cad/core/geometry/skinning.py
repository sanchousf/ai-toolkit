"""
Skinning & Linear Blend Skinning (LBS) Module for 3D CAD & Rigging.
Provides SkinBinding for rigging and skinning any MeshObject to skeletal hierarchies.
Supports:
1. Per-vertex skinning using custom lambdas or weight matrices.
2. Per-object transform skinning using custom lambdas or weight vectors.
3. Automatic distance-based and linear-axis skinning weights.
4. Scientific heatmaps and multi-bone blend weight visualization.
"""

from __future__ import annotations
from enum import Enum
import inspect
import math
from typing import Optional, List, Tuple, Union, Sequence, Dict, Any, Callable
import numpy as np

from .object import MeshObject, DEFAULT_CAD_COLOR
from .bone import Bone
from .vector import vec3_to_pos4, pos4_to_vec3
from .transform import (
    Transform,
    combine_transforms,
    local_to_world,
    matrix_to_quat,
    quat_multiply,
    quat_nlerp,
    quat_slerp,
    quat_to_matrix,
    world_to_local,
)


# Distinct vibrant color palette for multi-bone weight visualization
DEFAULT_BONE_PALETTE: List[Tuple[int, int, int]] = [
    (230, 50, 50),    # Bone 0: Vibrant Red
    (50, 200, 50),    # Bone 1: Bright Green
    (40, 120, 240),   # Bone 2: Royal Blue
    (240, 160, 20),   # Bone 3: Amber / Orange
    (180, 50, 220),   # Bone 4: Magenta / Purple
    (30, 210, 210),   # Bone 5: Cyan
    (230, 230, 40),   # Bone 6: Yellow
    (220, 100, 140),  # Bone 7: Rose
]


def _matrix_to_dual_quat_fast(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a 4x4 rigid transform matrix directly to a unit dual quaternion (qr, qd) without scipy."""
    r00, r01, r02 = float(M[0, 0]), float(M[0, 1]), float(M[0, 2])
    r10, r11, r12 = float(M[1, 0]), float(M[1, 1]), float(M[1, 2])
    r20, r21, r22 = float(M[2, 0]), float(M[2, 1]), float(M[2, 2])

    tr = r00 + r11 + r22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (r21 - r12) / s
        y = (r02 - r20) / s
        z = (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
        w = (r21 - r12) / s
        x = 0.25 * s
        y = (r01 + r10) / s
        z = (r02 + r20) / s
    elif r11 > r22:
        s = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
        w = (r02 - r20) / s
        x = (r01 + r10) / s
        y = 0.25 * s
        z = (r12 + r21) / s
    else:
        s = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
        w = (r10 - r01) / s
        x = (r02 + r20) / s
        y = (r12 + r21) / s
        z = 0.25 * s

    inv_n = 1.0 / max(math.sqrt(w * w + x * x + y * y + z * z), 1e-12)
    w *= inv_n
    x *= inv_n
    y *= inv_n
    z *= inv_n

    tx, ty, tz = float(M[0, 3]), float(M[1, 3]), float(M[2, 3])
    # qd = 0.5 * (0, tx, ty, tz) * (w, x, y, z)
    dw = -0.5 * (tx * x + ty * y + tz * z)
    dx = 0.5 * (tx * w + ty * z - tz * y)
    dy = 0.5 * (-tx * z + ty * w + tz * x)
    dz = 0.5 * (tx * y - ty * x + tz * w)
    return (
        np.array([w, x, y, z], dtype=np.float32),
        np.array([dw, dx, dy, dz], dtype=np.float32),
    )

KNOWN_WEIGHT_PARAM_NAMES = {
    "index", "idx", "pos", "local_pos", "world_pos", "bone_pos", "relative_pos",
    "bone", "bone_index", "barycentric", "t", "skeleton_barycentric", "u",
    "distance", "mesh", "object_pos"
}

KNOWN_TRANSFORM_PARAM_NAMES = {
    "bone", "bone_index", "pos", "object_pos", "bone_pos", "relative_pos",
    "barycentric", "t", "skeleton_barycentric", "u", "distance", "mesh"
}


def heatmap_color(val: float) -> Tuple[int, int, int]:
    """
    Convert a normalized value in [0, 1] into a smooth scientific heatmap RGB color:
    0.0 -> Blue, 0.25 -> Cyan, 0.5 -> Green, 0.75 -> Yellow, 1.0 -> Red.
    """
    v = float(np.clip(val, 0.0, 1.0))
    if v < 0.25:
        t = v / 0.25
        return (0, int(t * 255), 255)
    elif v < 0.5:
        t = (v - 0.25) / 0.25
        return (0, 255, int((1.0 - t) * 255))
    elif v < 0.75:
        t = (v - 0.5) / 0.25
        return (int(t * 255), 255, 0)
    else:
        t = (v - 0.75) / 0.25
        return (255, int((1.0 - t) * 255), 0)


def compile_weight_lambda(fn: Callable) -> Callable:
    """
    Inspect a user-supplied vertex skinning lambda/callable once and return a fast,
    optimized dispatcher that avoids per-vertex inspection overhead.
    """
    try:
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        param_names = [p.name for p in params]
    except Exception:
        has_var_kw = False
        param_names = ["index", "pos", "bone"]

    if has_var_kw:
        def caller(idx, local_pos, world_pos, bone_pos, bone, bone_idx, barycentric, skeleton_barycentric, dist, mesh):
            return fn(
                index=idx, idx=idx,
                pos=local_pos, local_pos=local_pos,
                world_pos=world_pos,
                bone_pos=bone_pos, relative_pos=bone_pos,
                bone=bone, bone_index=bone_idx,
                barycentric=barycentric, t=barycentric,
                skeleton_barycentric=skeleton_barycentric, u=skeleton_barycentric,
                distance=dist, mesh=mesh, object_pos=world_pos
            )
        return caller

    if all(name in KNOWN_WEIGHT_PARAM_NAMES for name in param_names):
        def caller(idx, local_pos, world_pos, bone_pos, bone, bone_idx, barycentric, skeleton_barycentric, dist, mesh):
            all_kwargs = {
                "index": idx, "idx": idx,
                "pos": local_pos, "local_pos": local_pos,
                "world_pos": world_pos,
                "bone_pos": bone_pos, "relative_pos": bone_pos,
                "bone": bone, "bone_index": bone_idx,
                "barycentric": barycentric, "t": barycentric,
                "skeleton_barycentric": skeleton_barycentric, "u": skeleton_barycentric,
                "distance": dist, "mesh": mesh, "object_pos": world_pos,
            }
            return fn(**{name: all_kwargs[name] for name in param_names})
        return caller

    n = len(params)
    if n == 1:
        return lambda idx, local_pos, world_pos, bone_pos, bone, bone_idx, barycentric, skeleton_barycentric, dist, mesh: fn(bone)
    elif n == 2:
        return lambda idx, local_pos, world_pos, bone_pos, bone, bone_idx, barycentric, skeleton_barycentric, dist, mesh: fn(local_pos, bone)
    elif n == 3:
        return lambda idx, local_pos, world_pos, bone_pos, bone, bone_idx, barycentric, skeleton_barycentric, dist, mesh: fn(idx, local_pos, bone)
    elif n == 4:
        return lambda idx, local_pos, world_pos, bone_pos, bone, bone_idx, barycentric, skeleton_barycentric, dist, mesh: fn(idx, local_pos, bone, barycentric)
    elif n == 5:
        return lambda idx, local_pos, world_pos, bone_pos, bone, bone_idx, barycentric, skeleton_barycentric, dist, mesh: fn(idx, local_pos, bone, barycentric, skeleton_barycentric)
    else:
        return lambda idx, local_pos, world_pos, bone_pos, bone, bone_idx, barycentric, skeleton_barycentric, dist, mesh: fn(idx, local_pos, bone)


def compile_transform_lambda(fn: Callable) -> Callable:
    """
    Inspect a user-supplied transform skinning lambda/callable once and return a fast dispatcher.
    """
    try:
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        param_names = [p.name for p in params]
    except Exception:
        has_var_kw = False
        param_names = ["bone"]

    if has_var_kw:
        def caller(bone, bone_idx, obj_pos, bone_pos, barycentric, skeleton_barycentric, dist, mesh):
            return fn(
                bone=bone, bone_index=bone_idx,
                pos=obj_pos, object_pos=obj_pos,
                bone_pos=bone_pos, relative_pos=bone_pos,
                barycentric=barycentric, t=barycentric,
                skeleton_barycentric=skeleton_barycentric, u=skeleton_barycentric,
                distance=dist, mesh=mesh
            )
        return caller

    if all(name in KNOWN_TRANSFORM_PARAM_NAMES for name in param_names):
        def caller(bone, bone_idx, obj_pos, bone_pos, barycentric, skeleton_barycentric, dist, mesh):
            all_kwargs = {
                "bone": bone, "bone_index": bone_idx,
                "pos": obj_pos, "object_pos": obj_pos,
                "bone_pos": bone_pos, "relative_pos": bone_pos,
                "barycentric": barycentric, "t": barycentric,
                "skeleton_barycentric": skeleton_barycentric, "u": skeleton_barycentric,
                "distance": dist, "mesh": mesh,
            }
            return fn(**{name: all_kwargs[name] for name in param_names})
        return caller

    n = len(params)
    if n == 1:
        return lambda bone, bone_idx, obj_pos, bone_pos, barycentric, skeleton_barycentric, dist, mesh: fn(bone)
    elif n == 2:
        return lambda bone, bone_idx, obj_pos, bone_pos, barycentric, skeleton_barycentric, dist, mesh: fn(bone, obj_pos)
    elif n == 3:
        return lambda bone, bone_idx, obj_pos, bone_pos, barycentric, skeleton_barycentric, dist, mesh: fn(bone, obj_pos, barycentric)
    else:
        return lambda bone, bone_idx, obj_pos, bone_pos, barycentric, skeleton_barycentric, dist, mesh: fn(bone)



class SkinMethod(str, Enum):
    """Skeletal skinning vertex deformation algorithms."""
    DUAL_QUATERNION = "dual_quaternion"   # DQS / DLB: Preserves volume under twists, zero candy-wrapper collapse (Maya standard)
    CLASSIC_LINEAR = "classic_linear"     # LBS: Traditional linear blend skinning

class SkinBinding:
    """
    Manages skeletal bind poses, inverse bind matrices, vertex-bone weights,
    and transform skinning for any MeshObject.
    Performs fast, vectorized Linear Blend Skinning (LBS) on 3D vertices, normals, and transforms.
    """

    def __init__(
        self,
        bones: List[Bone],
        rest_vertices: Optional[np.ndarray] = None,
        target_mesh: Optional[MeshObject] = None,
        weights: Optional[np.ndarray] = None,
        weight_fn: Optional[Callable] = None,
        transform_weights: Optional[Sequence[float]] = None,
        transform_fn: Optional[Callable] = None,
        bind_matrices: Optional[List[np.ndarray]] = None,
        mesh_bind_matrix: Optional[np.ndarray] = None,
        skin_method: Union[str, SkinMethod] = SkinMethod.DUAL_QUATERNION,
    ):
        if not bones:
            raise ValueError("SkinBinding requires at least one Bone.")

        self.bones: List[Bone] = list(bones)
        self.num_bones: int = len(self.bones)
        self.target_mesh: Optional[MeshObject] = target_mesh
        self.skin_method: SkinMethod = SkinMethod(skin_method)

        # Resolve rest vertices and mesh reference bind transform
        if target_mesh is not None:
            if rest_vertices is None:
                existing_rest = getattr(target_mesh, "rest_vertices", None)
                if existing_rest is not None and len(existing_rest) > 0:
                    rest_vertices = existing_rest
                else:
                    if getattr(target_mesh, "_vertices", None) is None or len(target_mesh._vertices) == 0:
                        if hasattr(target_mesh, "construct_mesh"):
                            target_mesh.construct_mesh()
                    loc_v = getattr(target_mesh, "_vertices", None)
                    if loc_v is not None and len(loc_v) > 0:
                        rest_vertices = loc_v.copy()
                    else:
                        rest_vertices = target_mesh.get_vertices()
            if getattr(target_mesh, "rest_vertices", None) is None and rest_vertices is not None:
                target_mesh.rest_vertices = np.asarray(rest_vertices, dtype=np.float32).copy()
            if getattr(target_mesh, "rest_transform", None) is None:
                target_mesh.rest_transform = (
                    target_mesh.transform.copy()
                    if hasattr(target_mesh, "transform")
                    else Transform.from_matrix(target_mesh.transform_matrix)
                )
            if mesh_bind_matrix is None:
                mesh_bind_matrix = (
                    target_mesh.world_transform.copy()
                    if hasattr(target_mesh, "world_transform")
                    else Transform.from_matrix(target_mesh.world_transform_matrix)
                )

        if rest_vertices is not None:
            self.rest_vertices: np.ndarray = np.asarray(rest_vertices, dtype=np.float32).copy()
            self.num_vertices: int = len(self.rest_vertices)
        else:
            self.rest_vertices = np.empty((0, 3), dtype=np.float32)
            self.num_vertices = 0

        # Resolve mesh reference bind Transform
        if mesh_bind_matrix is not None:
            self.mesh_bind_transform: Transform = (
                mesh_bind_matrix.copy()
                if isinstance(mesh_bind_matrix, Transform)
                else Transform.from_matrix(mesh_bind_matrix)
            )
        else:
            self.mesh_bind_transform = Transform()

        # Store bind pose transforms for each bone: B_j
        for bone in self.bones:
            if getattr(bone, "rest_transform", None) is None and hasattr(bone, "capture_rest_pose"):
                bone.capture_rest_pose(recursive=False)

        if bind_matrices is not None:
            if len(bind_matrices) != self.num_bones:
                raise ValueError(f"Expected {self.num_bones} bind matrices, got {len(bind_matrices)}.")
            self.bind_transforms: List[Transform] = [
                m.copy() if isinstance(m, Transform) else Transform.from_matrix(m) for m in bind_matrices
            ]
        else:
            self.bind_transforms = [
                bone.world_transform.copy()
                if hasattr(bone, "world_transform")
                else Transform.from_matrix(bone.world_transform_matrix)
                for bone in self.bones
            ]

        # Compute inverse bind transforms: B_j^{-1}
        self.inverse_bind_transforms: List[Transform] = [~tf for tf in self.bind_transforms]

        # Setup or compute per-vertex weights
        if weight_fn is not None and self.num_vertices > 0:
            self.weights: Optional[np.ndarray] = self.compute_weights_from_lambda(weight_fn, target_mesh=target_mesh)
        elif weights is not None and self.num_vertices > 0:
            self.set_weights(weights)
        elif self.num_vertices > 0 and transform_fn is None and transform_weights is None:
            self.weights = self.auto_compute_distance_weights()
        else:
            self.weights = None

        # Setup or compute per-object transform skinning weights
        if transform_fn is not None:
            self.transform_weights: Optional[np.ndarray] = self.compute_transform_weights_from_lambda(
                transform_fn, target_mesh=target_mesh
            )
        elif transform_weights is not None:
            self.set_transform_weights(transform_weights)
        else:
            self.transform_weights = None

        self._last_applied_bone_transforms: Optional[List[Transform]] = None
        self._dirty: bool = True
        self.paused: bool = False

        # Automatically register target mesh with influencing bones for reactive updates on bone movement
        if self.target_mesh is not None:
            for b in self.bones:
                if hasattr(b, "_register_skinned_target"):
                    b._register_skinned_target(self.target_mesh)

    def unbind(self) -> None:
        """Remove this binding from target_mesh and unregister from influencing bones."""
        if self.target_mesh is not None:
            for b in self.bones:
                if hasattr(b, "_unregister_skinned_target"):
                    b._unregister_skinned_target(self.target_mesh)
            self.target_mesh._skin_binding = None
            self.target_mesh = None

    def set_weights(self, weights: np.ndarray) -> None:
        """Set and normalize the (num_vertices, num_bones) vertex weight matrix."""
        w_arr = np.asarray(weights, dtype=np.float32)
        if w_arr.shape != (self.num_vertices, self.num_bones):
            raise ValueError(
                f"Weight matrix shape {w_arr.shape} does not match (num_verts={self.num_vertices}, num_bones={self.num_bones})."
            )
        row_sums = np.sum(w_arr, axis=1, keepdims=True)
        safe_sums = np.where(row_sums < 1e-8, 1.0, row_sums)
        self.weights = (w_arr / safe_sums).astype(np.float32)

    def set_transform_weights(self, weights: Sequence[float]) -> None:
        """Set and normalize the (num_bones,) transform skinning weight vector."""
        w_arr = np.asarray(weights, dtype=np.float32).flatten()
        if len(w_arr) != self.num_bones:
            raise ValueError(f"Transform weights length {len(w_arr)} does not match num_bones {self.num_bones}.")
        s = float(np.sum(w_arr))
        self.transform_weights = (w_arr / (s if s > 1e-8 else 1.0)).astype(np.float32)

    def compute_weights_from_lambda(
        self,
        weight_fn: Callable,
        target_mesh: Optional[MeshObject] = None,
    ) -> np.ndarray:
        """
        Evaluate a custom vertex skinning lambda across all vertices and bones.
        Supports signatures like:
            lambda idx, pos, bone: weight
            lambda idx, pos, bone, barycentric: weight
            lambda bone, skeleton_barycentric: weight
            lambda **kwargs: weight
        """
        N = self.num_vertices
        K = self.num_bones
        weights = np.zeros((N, K), dtype=np.float32)
        caller = compile_weight_lambda(weight_fn)

        M_mesh = self.mesh_bind_matrix
        root_bone = self.bones[0].root_bone

        # Precompute world positions and skeleton barycentric coordinates for all vertices
        v_homo = np.hstack([self.rest_vertices, np.ones((N, 1), dtype=np.float32)])
        world_verts = (v_homo @ M_mesh.T)[:, :3].astype(np.float32)

        skel_barys = np.array([
            root_bone.get_skeleton_barycentric_coordinate(world_verts[i], world_space=True)
            for i in range(N)
        ], dtype=np.float32)

        # Precompute bone head/tail positions in reference bind pose
        bone_heads_bind = [self.bind_matrices[j][:3, 3] for j in range(K)]
        bone_tails_bind = []
        for j, b in enumerate(self.bones):
            tails_loc = b.get_bone_tails_local()
            tail_loc = tails_loc[0] if len(tails_loc) > 0 else np.array([0.0, 0.0, float(b.length)], dtype=np.float32)
            t_w = (self.bind_matrices[j] @ vec3_to_pos4(tail_loc))[:3]
            bone_tails_bind.append(t_w)

        for i in range(N):
            l_pos = self.rest_vertices[i]
            w_pos = world_verts[i]
            u_bary = float(skel_barys[i])

            for j, b in enumerate(self.bones):
                # Vertex in bone reference local coordinate frame
                B_inv = self.inverse_bind_matrices[j]
                bone_pos = pos4_to_vec3(B_inv @ vec3_to_pos4(w_pos))

                # Bone 1D barycentric coordinate t along this bone
                head_w = bone_heads_bind[j]
                tail_w = bone_tails_bind[j]
                seg = tail_w - head_w
                seg_len_sq = float(np.dot(seg, seg))
                if seg_len_sq < 1e-8:
                    t_bary = 0.0
                    proj = head_w
                else:
                    t_bary = float(np.dot(w_pos - head_w, seg) / seg_len_sq)
                    proj = head_w + float(np.clip(t_bary, 0.0, 1.0)) * seg

                dist = float(np.linalg.norm(w_pos - proj))

                val = caller(
                    idx=i,
                    local_pos=l_pos,
                    world_pos=w_pos,
                    bone_pos=bone_pos,
                    bone=b,
                    bone_idx=j,
                    barycentric=t_bary,
                    skeleton_barycentric=u_bary,
                    dist=dist,
                    mesh=target_mesh,
                )
                weights[i, j] = max(0.0, float(val))

            # Normalize row
            row_sum = float(np.sum(weights[i]))
            if row_sum > 1e-8:
                weights[i] /= row_sum
            else:
                # Fallback to closest bone
                dists = [
                    float(np.linalg.norm(w_pos - (bone_heads_bind[j] + float(np.clip(
                        np.dot(w_pos - bone_heads_bind[j], bone_tails_bind[j] - bone_heads_bind[j]) /
                        max(1e-8, np.dot(bone_tails_bind[j] - bone_heads_bind[j], bone_tails_bind[j] - bone_heads_bind[j])),
                        0.0, 1.0
                    )) * (bone_tails_bind[j] - bone_heads_bind[j]))))
                    for j in range(K)
                ]
                weights[i, int(np.argmin(dists))] = 1.0

        return weights

    def compute_transform_weights_from_lambda(
        self,
        transform_fn: Callable,
        target_mesh: Optional[MeshObject] = None,
    ) -> np.ndarray:
        """
        Evaluate a custom transform skinning lambda for this object across all bones.
        Supports signatures like:
            lambda bone: weight
            lambda bone, object_pos: weight
            lambda bone, object_pos, barycentric: weight
            lambda **kwargs: weight
        """
        K = self.num_bones
        weights = np.zeros(K, dtype=np.float32)
        caller = compile_transform_lambda(transform_fn)

        M_mesh = self.mesh_bind_matrix
        obj_pos = M_mesh[:3, 3].astype(np.float32)
        root_bone = self.bones[0].root_bone
        skeleton_bary = root_bone.get_skeleton_barycentric_coordinate(obj_pos, world_space=True)

        for j, b in enumerate(self.bones):
            B_inv = self.inverse_bind_matrices[j]
            bone_pos = pos4_to_vec3(B_inv @ vec3_to_pos4(obj_pos))

            head_w = self.bind_matrices[j][:3, 3]
            tails_loc = b.get_bone_tails_local()
            tail_loc = tails_loc[0] if len(tails_loc) > 0 else np.array([0.0, 0.0, float(b.length)], dtype=np.float32)
            tail_w = (self.bind_matrices[j] @ vec3_to_pos4(tail_loc))[:3]
            seg = tail_w - head_w
            seg_len_sq = float(np.dot(seg, seg))
            if seg_len_sq < 1e-8:
                t_bary = 0.0
                proj = head_w
            else:
                t_bary = float(np.dot(obj_pos - head_w, seg) / seg_len_sq)
                proj = head_w + float(np.clip(t_bary, 0.0, 1.0)) * seg

            dist = float(np.linalg.norm(obj_pos - proj))

            val = caller(
                bone=b,
                bone_idx=j,
                obj_pos=obj_pos,
                bone_pos=bone_pos,
                barycentric=t_bary,
                skeleton_barycentric=skeleton_bary,
                dist=dist,
                mesh=target_mesh,
            )
            weights[j] = max(0.0, float(val))

        total = float(np.sum(weights))
        if total > 1e-8:
            weights /= total
        else:
            weights[0] = 1.0

        return weights

    def auto_compute_distance_weights(
        self,
        falloff_power: float = 2.0,
        eps: float = 1e-4,
    ) -> np.ndarray:
        """
        Compute skinning weights based on Euclidean distance from each vertex to bone line segments.
        Closer bone segments receive higher influence, with smooth falloff.
        """
        N = self.num_vertices
        K = self.num_bones
        weights = np.zeros((N, K), dtype=np.float32)

        for j, bone in enumerate(self.bones):
            M = self.bind_matrices[j]
            head_w = M[:3, 3]
            tails_loc = bone.get_bone_tails_local()
            tail_loc = tails_loc[0] if len(tails_loc) > 0 else np.array([0.0, 0.0, float(bone.length)], dtype=np.float32)
            tail_w = (M @ vec3_to_pos4(tail_loc))[:3]

            seg = tail_w - head_w
            seg_len_sq = float(np.dot(seg, seg))

            if seg_len_sq < 1e-8:
                diff = self.rest_vertices - head_w
                dist = np.linalg.norm(diff, axis=1)
            else:
                v_head = self.rest_vertices - head_w
                t = np.clip(np.sum(v_head * seg, axis=1) / seg_len_sq, 0.0, 1.0)
                proj = head_w + t[:, np.newaxis] * seg
                dist = np.linalg.norm(self.rest_vertices - proj, axis=1)

            weights[:, j] = 1.0 / np.power(dist / max(1.0, bone.radius) + eps, falloff_power)

        row_sums = np.sum(weights, axis=1, keepdims=True)
        safe_sums = np.where(row_sums < 1e-8, 1.0, row_sums)
        return (weights / safe_sums).astype(np.float32)

    def auto_compute_axis_weights(
        self,
        joint_positions: Sequence[float],
        axis: int = 2,
        blend_width: Optional[float] = None,
    ) -> np.ndarray:
        """
        Compute smooth linear blend skinning weights along a specified coordinate axis (0=X, 1=Y, 2=Z).
        Ideal for cylindrical arms, tentacles, spine columns, and articulated limbs.
        """
        coords = self.rest_vertices[:, axis]
        N = self.num_vertices
        K = self.num_bones
        weights = np.zeros((N, K), dtype=np.float32)

        j_pos = list(joint_positions)
        if len(j_pos) != K:
            raise ValueError(f"Number of joint positions ({len(j_pos)}) must match number of bones ({K}).")

        if blend_width is None:
            if K > 1:
                diffs = [abs(j_pos[i + 1] - j_pos[i]) for i in range(K - 1)]
                blend_width = float(np.mean(diffs) * 0.5) if diffs else 10.0
            else:
                blend_width = 10.0

        for i in range(N):
            c = coords[i]
            for j in range(K):
                pj = j_pos[j]
                dist = abs(c - pj)
                weights[i, j] = max(0.0, 1.0 - (dist / max(1e-4, blend_width * 1.5)))

            if np.sum(weights[i]) < 1e-6:
                closest_j = int(np.argmin([abs(c - pj) for pj in j_pos]))
                weights[i, closest_j] = 1.0

        row_sums = np.sum(weights, axis=1, keepdims=True)
        return (weights / np.where(row_sums < 1e-8, 1.0, row_sums)).astype(np.float32)


    @property
    def bind_matrices(self) -> List[np.ndarray]:
        """Bone bind matrices as 4x4 NumPy arrays for backward compatibility."""
        return [tf.to_matrix() for tf in self.bind_transforms]

    @bind_matrices.setter
    def bind_matrices(self, mats: List[Union[np.ndarray, Transform]]) -> None:
        self.bind_transforms = [
            m.copy() if isinstance(m, Transform) else Transform.from_matrix(m) for m in mats
        ]
        self.inverse_bind_transforms = [~tf for tf in self.bind_transforms]
        self._cached_inv_bind_mats = None
        self._last_applied_bone_matrices = None

    @property
    def inverse_bind_matrices(self) -> List[np.ndarray]:
        """Inverse bone bind matrices as 4x4 NumPy arrays for backward compatibility."""
        return [tf.to_matrix() for tf in self.inverse_bind_transforms]

    @property
    def mesh_bind_matrix(self) -> np.ndarray:
        """Mesh reference bind matrix as 4x4 NumPy array for backward compatibility."""
        return self.mesh_bind_transform.to_matrix()

    @mesh_bind_matrix.setter
    def mesh_bind_matrix(self, val: Union[np.ndarray, Transform]) -> None:
        self.mesh_bind_transform = val.copy() if isinstance(val, Transform) else Transform.from_matrix(val)

    def deform_vertices(
        self,
        world_space: bool = False,
        target_mesh: Optional[MeshObject] = None,
        method: Optional[Union[str, SkinMethod]] = None,
    ) -> np.ndarray:
        """
        Evaluate skeletal skinning deformation on all rest vertices.
        Supports both Dual Quaternion Skinning (DQS / DLB, default) and Classic Linear Blend Skinning (LBS).
        """
        if self.num_vertices == 0 or self.weights is None:
            return self.rest_vertices.copy()

        active_method = SkinMethod(method) if method is not None else self.skin_method

        # Convert rest local vertices to rest world vertices using mesh_bind_transform
        if self.mesh_bind_transform.is_identity:
            rest_world_verts = self.rest_vertices
        else:
            rest_world_verts = local_to_world(self.rest_vertices, self.mesh_bind_transform)

        # Fast path: single-bone rigid vertex skinning (no blending or quaternion overhead)
        inv_bind_mats = getattr(self, "_cached_inv_bind_mats", None)
        if inv_bind_mats is None or len(inv_bind_mats) != len(self.inverse_bind_transforms):
            inv_bind_mats = [tf.to_matrix() for tf in self.inverse_bind_transforms]
            self._cached_inv_bind_mats = inv_bind_mats

        if len(self.bones) == 1:
            delta_mat = self.bones[0].world_transform_matrix @ inv_bind_mats[0]
            deformed_world = local_to_world(rest_world_verts, delta_mat)
        elif active_method == SkinMethod.DUAL_QUATERNION:
            # Dual Quaternion Linear Blending (DLB) - fast matrix-to-DQ path (zero scipy overhead)
            qr_list = []
            qd_list = []
            for bone, inv_bind_mat in zip(self.bones, inv_bind_mats):
                delta_mat = bone.world_transform_matrix @ inv_bind_mat
                qr, qd = _matrix_to_dual_quat_fast(delta_mat)
                qr_list.append(qr)
                qd_list.append(qd)

            qr_stack = np.stack(qr_list, axis=0)  # Shape: (K, 4)
            qd_stack = np.stack(qd_list, axis=0)  # Shape: (K, 4)

            # Antipodal alignment with reference bone 0 (shortest geodesic arc)
            ref_qr = qr_stack[0]
            dots = np.sum(qr_stack * ref_qr, axis=1)  # (K,)
            signs = np.where(dots < 0.0, -1.0, 1.0)[:, np.newaxis]
            qr_stack *= signs
            qd_stack *= signs

            # Blend dual quaternions across all vertices: (N, K) @ (K, 4) -> (N, 4)
            Qr = self.weights @ qr_stack
            Qd = self.weights @ qd_stack

            # Normalize blended dual quaternions by rotation quaternion norm
            norms = np.linalg.norm(Qr, axis=1, keepdims=True)
            norms = np.where(norms < 1e-8, 1.0, norms)
            Qr /= norms
            Qd /= norms

            # Vectorized Kavan closed-form point transformation (zero 4x4 matrix allocations)
            wr = Qr[:, 0:1]
            vr = Qr[:, 1:4]
            wd = Qd[:, 0:1]
            vd = Qd[:, 1:4]

            # Translation vector per vertex: t = 2 * (wr * vd - wd * vr + vr x vd)
            t = 2.0 * (wr * vd - wd * vr + np.cross(vr, vd))

            # Transformed position: p' = p + 2 * vr x (vr x p + wr * p) + t
            temp = np.cross(vr, rest_world_verts) + wr * rest_world_verts
            deformed_world = rest_world_verts + 2.0 * np.cross(vr, temp) + t

        else:
            # Classic Linear Blend Skinning (LBS) via 3D affine transform
            delta_mats = [
                bone.world_transform_matrix @ inv_bind_mat
                for bone, inv_bind_mat in zip(self.bones, inv_bind_mats)
            ]
            R_stack = np.stack([m[:3, :3] for m in delta_mats], axis=0)  # (K, 3, 3)
            t_stack = np.stack([m[:3, 3] for m in delta_mats], axis=0)   # (K, 3)
            transformed_bones = (rest_world_verts[np.newaxis, :, :] @ R_stack.transpose(0, 2, 1)) + t_stack[:, np.newaxis, :]
            deformed_world = np.sum(self.weights.T[:, :, np.newaxis] * transformed_bones, axis=0)

        # If local coordinates are requested (world_space=False):
        # Convert deformed world vertices back into target_mesh's local frame
        if not world_space:
            mesh = target_mesh or self.target_mesh
            if mesh is not None and not mesh.world_transform.is_identity:
                return world_to_local(deformed_world, mesh.world_transform_matrix).astype(np.float32)

        return deformed_world.astype(np.float32)

    def deform_transform(
        self,
        target_mesh: Optional[MeshObject] = None,
        method: str = "nlerp",
    ) -> Transform:
        """
        Evaluate blended Transform for object-level transform skinning.

        Operates directly on Transform objects using quaternion NLERP (default) or SLERP
        for rotation, and LERP for translation.

        Args:
            target_mesh: MeshObject being skinned.
            method: Blending method for rotation ('nlerp' or 'slerp'). Defaults to 'nlerp'.

        Returns:
            Blended Transform for target_mesh (supports array protocol and matrix indexing).
        """
        if self.transform_weights is None:
            return Transform()

        mesh = target_mesh or self.target_mesh
        rest_tf = (
            getattr(mesh, "rest_transform", None)
            if mesh is not None and getattr(mesh, "rest_transform", None) is not None
            else self.mesh_bind_transform
        )
        if not isinstance(rest_tf, Transform):
            rest_tf = Transform.from_matrix(rest_tf)

        delta_transforms: List[Transform] = []
        active_weights: List[float] = []

        for j, bone in enumerate(self.bones):
            w = float(self.transform_weights[j])
            if w <= 0.0:
                continue
            # Delta transform directly in Transform space: T_j = bone.world_transform @ inv_bind_transform
            delta_tf = bone.world_transform @ self.inverse_bind_transforms[j]
            delta_transforms.append(delta_tf)
            active_weights.append(w)

        if not active_weights:
            return rest_tf.copy()

        weights_arr = np.array(active_weights, dtype=np.float32).reshape(1, -1)
        w_sum = float(np.sum(weights_arr))
        if w_sum > 1e-8:
            weights_arr /= w_sum

        active_method = self.skin_method
        if active_method == SkinMethod.DUAL_QUATERNION:
            qr_list = []
            qd_list = []
            for tf in delta_transforms:
                qr, qd = tf.to_dual_quaternion()
                qr_list.append(qr)
                qd_list.append(qd)

            qr_stack = np.stack(qr_list, axis=0)  # Shape: (K, 4)
            qd_stack = np.stack(qd_list, axis=0)  # Shape: (K, 4)

            # Antipodal alignment with reference bone 0
            ref_qr = qr_stack[0]
            dots = np.sum(qr_stack * ref_qr, axis=1)
            signs = np.where(dots < 0.0, -1.0, 1.0)[:, np.newaxis]
            qr_stack *= signs
            qd_stack *= signs

            # Blend dual quaternions across active bones
            Qr = weights_arr @ qr_stack
            Qd = weights_arr @ qd_stack

            norm = float(np.linalg.norm(Qr))
            if norm < 1e-8:
                norm = 1.0
            Qr /= norm
            Qd /= norm

            # Kavan closed-form point transformation for object rest position
            p0 = rest_tf.position.reshape(1, 3)
            wr = Qr[:, 0:1]
            vr = Qr[:, 1:4]
            wd = Qd[:, 0:1]
            vd = Qd[:, 1:4]

            t = 2.0 * (wr * vd - wd * vr + np.cross(vr, vd))
            temp = np.cross(vr, p0) + wr * p0
            new_pos = (p0 + 2.0 * np.cross(vr, temp) + t).flatten().astype(np.float32)

            if method == "slerp" and len(delta_transforms) == 2:
                rot_delta = Transform.blend(delta_transforms, active_weights, method="slerp")
                new_quat = quat_multiply(rot_delta.quaternion, rest_tf.quaternion)
            else:
                new_quat = quat_multiply(Qr[0], rest_tf.quaternion)
        else:
            # Classic Linear Blend Skinning (LBS)
            new_pos = np.zeros(3, dtype=np.float32)
            for w, tf in zip(weights_arr.flatten(), delta_transforms):
                new_pos += w * tf.transform_point(rest_tf.position)

            rot_delta = Transform.blend(delta_transforms, active_weights, method=method)
            new_quat = quat_multiply(rot_delta.quaternion, rest_tf.quaternion)

        new_world_tf = Transform(
            position=new_pos,
            quaternion=new_quat,
            scale=rest_tf.scale.copy(),
        )

        # If mesh has a parent, convert from world transform to local transform: ~parent_world @ new_world
        if mesh is not None and getattr(mesh, "_parent", None) is not None:
            parent_world_tf = mesh._parent.world_transform
            return ~parent_world_tf @ new_world_tf

        return new_world_tf

    def mark_dirty(self) -> None:
        """Mark this binding as needing re-evaluation upon next vertex or transform access."""
        if getattr(self, "paused", False):
            return
        self._dirty = True
        if self.target_mesh is not None:
            # Invalidate cached transformed geometry on target mesh so get_vertices evaluates
            self.target_mesh.invalidate_transform_cache()

    def rebind_pose(
        self,
        recompute_weights: bool = False,
        method: str = "geodesic",
        capture_current_mesh: bool = True,
    ) -> None:
        """
        Recapture current world transforms of all bound bones as the new canonical bind pose
        (updating ``bind_transforms``, ``inverse_bind_transforms``, and each bone's ``rest_transform``)
        without jumping the mesh.

        When ``capture_current_mesh=True`` (default), also snapshots the target mesh's currently
        visible (possibly deformed) vertices and/or world transform as the new canonical rest
        geometry so editing bones *after* posing a mesh never snaps the mesh back to its original
        unposed shape on subsequent bone movement.

        When ``recompute_weights=True`` and vertex weights exist, recomputes vertex weights
        for the newly edited bone positions against the current mesh geometry.
        """
        if capture_current_mesh and self.target_mesh is not None:
            if self.weights is not None and self.num_vertices > 0:
                curr_v = getattr(self.target_mesh, "_vertices", None)
                if curr_v is not None and len(curr_v) == self.num_vertices:
                    self.rest_vertices = np.asarray(curr_v, dtype=np.float32).copy()
                    self.target_mesh.rest_vertices = self.rest_vertices.copy()
            curr_world_tf = (
                self.target_mesh.world_transform.copy()
                if hasattr(self.target_mesh, "world_transform")
                else Transform.from_matrix(self.target_mesh.world_transform_matrix)
            )
            self.mesh_bind_transform = curr_world_tf
            if self.transform_weights is not None:
                self.target_mesh.rest_transform = curr_world_tf.copy()
        elif self.target_mesh is not None:
            self.mesh_bind_transform = (
                self.target_mesh.world_transform.copy()
                if hasattr(self.target_mesh, "world_transform")
                else Transform.from_matrix(self.target_mesh.world_transform_matrix)
            )

        for bone in self.bones:
            if hasattr(bone, "capture_rest_pose"):
                bone.capture_rest_pose(recursive=False)

        self.bind_transforms = [
            bone.world_transform.copy()
            if hasattr(bone, "world_transform")
            else Transform.from_matrix(bone.world_transform_matrix)
            for bone in self.bones
        ]
        self.inverse_bind_transforms = [~tf for tf in self.bind_transforms]
        self._cached_inv_bind_mats = None
        self._last_applied_bone_matrices = None
        self._last_applied_bone_transforms = [b.world_transform.copy() for b in self.bones]
        self._dirty = False

        if self.target_mesh is not None:
            if recompute_weights and self.weights is not None and self.num_vertices > 0:
                try:
                    new_w = compute_bone_weights(self.target_mesh, self.bones, method=method)
                    self.set_weights(new_w)
                except Exception:
                    self.weights = self.auto_compute_distance_weights()
            self.target_mesh._cached_weight_face_colors = None
            self.target_mesh.invalidate_transform_cache()

    def apply(self, target_mesh: MeshObject, world_space: bool = False) -> None:
        """
        Apply active skinning deformation to target_mesh:
        - Deforms vertices if vertex skinning weights are present.
        - Deforms object transform if transform skinning weights are present.
        """
        if getattr(self, "paused", False) or getattr(self, "_updating", False):
            return
        self._updating = True
        try:
            self._dirty = False
            if self.weights is not None and self.num_vertices > 0:
                cur_v = getattr(target_mesh, "_vertices", None)
                if cur_v is not None and len(cur_v) > 0 and len(cur_v) != self.num_vertices:
                    # Topology changed since binding was created (e.g. boolean/SDF rebuild): re-sync rest & weights
                    self.rest_vertices = np.asarray(cur_v, dtype=np.float32).copy()
                    self.num_vertices = len(self.rest_vertices)
                    target_mesh._rest_vertices = self.rest_vertices.copy()
                    self.weights = compute_bone_weights(
                        target_mesh,
                        self.bones,
                        method="distance",
                        power=4.0,
                        max_influences=4,
                        smooth_iters=2,
                    )
                target_mesh._vertices = self.deform_vertices(world_space=world_space, target_mesh=target_mesh)
                target_mesh._mesh_cached = True
                target_mesh._mesh_sdf = None
                target_mesh._cached_weight_face_colors = None
                target_mesh.invalidate_transform_cache()
                if len(target_mesh.faces) > 0:
                    target_mesh.recompute_normals()

            if self.transform_weights is not None:
                new_tf = self.deform_transform(target_mesh=target_mesh)
                target_mesh._transform = new_tf
                target_mesh.invalidate_transform_cache()

            self._last_applied_bone_matrices = [b.world_transform_matrix.copy() for b in self.bones]
        finally:
            self._updating = False

    def ensure_updated(self, target_mesh: MeshObject) -> None:
        """
        Check if binding is dirty or any bone world transform has changed since last evaluation.
        If changed, automatically re-evaluate skinning deformation (skipped when ``paused=True``).
        """
        if getattr(self, "paused", False) or getattr(self, "_updating", False):
            return
        if getattr(self, "_dirty", True):
            self.apply(target_mesh, world_space=False)
            return

        last_mats = getattr(self, "_last_applied_bone_matrices", None)
        if last_mats is None or len(last_mats) != len(self.bones):
            self.apply(target_mesh, world_space=False)
            return
        for bone, last_m in zip(self.bones, last_mats):
            if not np.array_equal(bone.world_transform_matrix, last_m):
                self.apply(target_mesh, world_space=False)
                return

    def get_vertex_weight_colors(
        self,
        bone_idx: Optional[int] = None,
        palette: Optional[List[Tuple[int, int, int]]] = None,
    ) -> np.ndarray:
        """Generate (N, 4) uint8 RGBA vertex colors visualizing bone influences."""
        N = self.num_vertices
        if N == 0 or self.weights is None:
            return np.empty((0, 4), dtype=np.uint8)

        colors = np.zeros((N, 4), dtype=np.uint8)
        colors[:, 3] = 255  # Fully opaque

        if bone_idx is not None and 0 <= bone_idx < self.num_bones:
            w = self.weights[:, bone_idx]
            for i in range(N):
                rgb = heatmap_color(w[i])
                colors[i, 0] = rgb[0]
                colors[i, 1] = rgb[1]
                colors[i, 2] = rgb[2]
        else:
            pal = palette or DEFAULT_BONE_PALETTE
            pal_arr = np.array([pal[j % len(pal)] for j in range(self.num_bones)], dtype=np.float32)
            blended_rgb = np.clip(self.weights @ pal_arr, 0.0, 255.0).astype(np.uint8)
            colors[:, :3] = blended_rgb

        return colors


# Backward compatibility alias: any MeshObject is now skinnable
SkinnedMesh = MeshObject


# ==============================================================================
# Vectorized Anatomical & Geodesic Skinning Weight Helpers
# ==============================================================================

def _classify_bone_side(bone_name: str) -> Optional[str]:
    """Return 'L' or 'R' if a bone name denotes left/right lateral symmetry, else None."""
    import re

    name = str(bone_name or "").strip()
    if re.search(r"(?:[_\.\-\s]L$|^Left[_\.\-\s]|[_\.\-\s]Left$)", name, re.IGNORECASE):
        return "L"
    if re.search(r"(?:[_\.\-\s]R$|^Right[_\.\-\s]|[_\.\-\s]Right$)", name, re.IGNORECASE):
        return "R"
    return None


def _point_to_segment_distances(
    verts: np.ndarray,
    heads: np.ndarray,
    tails: np.ndarray,
) -> np.ndarray:
    """
    Vectorized Euclidean distance from N 3D vertices to K 3D bone segments.

    Args:
        verts: (N, 3) float64 vertex coordinates in world space.
        heads: (K, 3) float64 bone head positions in world space.
        tails: (K, 3) float64 bone tail positions in world space.

    Returns:
        (N, K) float64 distance matrix.
    """
    N = len(verts)
    K = len(heads)
    dists = np.empty((N, K), dtype=np.float64)
    segs = tails - heads
    seg_len_sq = np.sum(segs * segs, axis=1)

    for j in range(K):
        rel = verts - heads[j]
        l2 = float(seg_len_sq[j])
        if l2 < 1e-12:
            diff = rel
        else:
            t = np.clip((rel @ segs[j]) / l2, 0.0, 1.0)
            diff = rel - t[:, None] * segs[j][None, :]
        dists[:, j] = np.linalg.norm(diff, axis=1)
    return dists


def _build_mesh_edge_graph(verts: np.ndarray, faces: np.ndarray):
    """Build an undirected edge-length weighted CSR adjacency graph from mesh triangles."""
    from scipy.sparse import coo_matrix

    n_verts = len(verts)
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    u = np.concatenate([f0, f1, f2, f1, f2, f0])
    v = np.concatenate([f1, f2, f0, f0, f1, f2])
    edge_lens = np.linalg.norm(verts[u] - verts[v], axis=1)
    edge_lens = np.maximum(edge_lens, 1e-6)
    return coo_matrix((edge_lens, (u, v)), shape=(n_verts, n_verts)).tocsr()


def _prune_and_normalize_weights(
    weights: np.ndarray,
    raw_dists: np.ndarray,
    max_influences: int,
) -> np.ndarray:
    """Apply optional top-k influence cap, fallback for zero rows, and row-normalization."""
    N, K = weights.shape
    w = np.where(np.isfinite(weights) & (weights > 0.0), weights, 0.0)

    # Fallback for any unweighted vertex to its closest Euclidean bone
    row_sums = np.sum(w, axis=1)
    zero_rows = row_sums <= 1e-12
    if np.any(zero_rows):
        nearest = np.argmin(raw_dists[zero_rows], axis=1)
        w[zero_rows, nearest] = 1.0

    if max_influences > 0 and K > max_influences:
        # Keep only the top max_influences columns per row
        idx = np.argpartition(w, K - max_influences, axis=1)[:, : K - max_influences]
        row_idx = np.arange(N)[:, None]
        w[row_idx, idx] = 0.0

    row_sums = np.sum(w, axis=1, keepdims=True)
    safe_sums = np.where(row_sums <= 1e-12, 1.0, row_sums)
    return (w / safe_sums).astype(np.float32)


def _build_cotangent_laplacian(verts: np.ndarray, faces: np.ndarray):
    """
    Build symmetric positive-semidefinite cotangent Laplacian ``L`` and lumped mass vector ``M_diag``
    for Bone Heat Diffusion skinning (Baran & Popovic 2007).
    Automatically uses ``robust_laplacian`` if installed; otherwise uses pure vectorized NumPy/SciPy.
    """
    from scipy.sparse import coo_matrix, diags

    N = len(verts)
    try:
        import robust_laplacian  # type: ignore

        L_rob, M_rob = robust_laplacian.mesh_laplacian(
            np.asarray(verts, dtype=np.float64),
            np.asarray(faces, dtype=np.int32),
        )
        m_diag = np.asarray(M_rob.diagonal(), dtype=np.float64)
        m_diag = np.maximum(m_diag, 1e-10)
        return L_rob.tocsc(), m_diag
    except Exception:
        pass

    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    v0, v1, v2 = verts[f0], verts[f1], verts[f2]

    e0 = v2 - v1
    e1 = v0 - v2
    e2 = v1 - v0

    cross = np.cross(e2, -e1)
    dbl_area = np.linalg.norm(cross, axis=1)
    dbl_area_safe = np.maximum(dbl_area, 1e-12)
    tri_area = 0.5 * dbl_area

    cot0 = np.clip(np.einsum("ij,ij->i", -e1, e2) / dbl_area_safe, 0.0, 1e4)
    cot1 = np.clip(np.einsum("ij,ij->i", -e2, e0) / dbl_area_safe, 0.0, 1e4)
    cot2 = np.clip(np.einsum("ij,ij->i", -e0, e1) / dbl_area_safe, 0.0, 1e4)

    w01 = 0.5 * cot2
    w12 = 0.5 * cot0
    w20 = 0.5 * cot1

    rows = np.concatenate([f0, f1, f1, f2, f2, f0])
    cols = np.concatenate([f1, f0, f2, f1, f0, f2])
    vals = np.concatenate([w01, w01, w12, w12, w20, w20])

    W_adj = coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsc()
    deg = np.asarray(W_adj.sum(axis=1)).reshape(-1)
    L = (diags(deg, format="csc") - W_adj).tocsc()

    m_diag = np.zeros(N, dtype=np.float64)
    np.add.at(m_diag, f0, tri_area / 3.0)
    np.add.at(m_diag, f1, tri_area / 3.0)
    np.add.at(m_diag, f2, tri_area / 3.0)
    pos_m = m_diag[m_diag > 1e-12]
    floor_m = float(np.median(pos_m)) * 1e-4 if len(pos_m) > 0 else 1e-6
    m_diag = np.maximum(m_diag, max(floor_m, 1e-10))
    return L, m_diag


def _compute_bone_heat_weights(
    verts: np.ndarray,
    faces: np.ndarray,
    raw_dists: np.ndarray,
    allowed: np.ndarray,
    eps: float = 1e-4,
) -> np.ndarray:
    """
    Solve the Baran & Popovic (2007) Bone Heat Equilibrium PDE:
        (L + M * diag(H)) W = M * (H * P)
    producing smooth, topology-respecting automatic skinning weights.
    """
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve

    N, K = raw_dists.shape
    masked = np.where(allowed, raw_dists, np.inf)
    closest = np.argmin(masked, axis=1)
    min_d = masked[np.arange(N), closest]
    finite_mask = np.isfinite(min_d)
    if not np.any(finite_mask):
        return np.zeros((N, K), dtype=np.float64)

    b_ext = np.max(verts, axis=0) - np.min(verts, axis=0)
    char_scale = max(float(np.linalg.norm(b_ext)) * 0.02, eps, 1e-3)
    d_norm = np.where(finite_mask, np.maximum(min_d, char_scale * 0.05) / char_scale, 1e6)
    H = np.where(finite_mask, 1.0 / (d_norm ** 2), 0.0)
    H = np.clip(H, 0.0, 1e4)

    L, m_diag = _build_cotangent_laplacian(verts, faces)
    mh = m_diag * H
    A = (L + diags(mh + 1e-10, format="csc")).tocsc()

    RHS = np.zeros((N, K), dtype=np.float64)
    valid_idx = np.nonzero(finite_mask)[0]
    RHS[valid_idx, closest[valid_idx]] = mh[valid_idx]

    W = spsolve(A, RHS)
    if W.ndim == 1:
        W = W.reshape(N, 1)
    W = np.where(np.isfinite(W) & allowed, np.maximum(W, 0.0), 0.0)
    return W


def _compute_geodesic_voxel_distances(
    verts: np.ndarray,
    faces: Optional[np.ndarray],
    heads: np.ndarray,
    tails: np.ndarray,
    raw_dists: np.ndarray,
    allowed: np.ndarray,
    voxel_res: int = 56,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> np.ndarray:
    """
    Geodesic Voxel Binding (Maya / IKMAX style): rasterizes the mesh onto a sparse 3D
    voxel grid, fills interior cavities, and computes 26-neighbor volumetric Dijkstra
    distances from each bone without crossing exterior air gaps.
    """
    from scipy.ndimage import binary_fill_holes
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    N, K = raw_dists.shape
    bmin = np.min(verts, axis=0)
    bmax = np.max(verts, axis=0)
    span = np.maximum(bmax - bmin, 1e-3)
    res = max(12, min(128, int(voxel_res)))
    h = float(np.max(span)) / float(res)
    origin = bmin - 1.5 * h
    dims = np.ceil((bmax - origin) / h).astype(np.int32) + 2
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])

    def _pts_to_ijk(pts: np.ndarray) -> np.ndarray:
        ijk = np.floor((pts - origin[None, :]) / h).astype(np.int32)
        ijk[:, 0] = np.clip(ijk[:, 0], 0, nx - 1)
        ijk[:, 1] = np.clip(ijk[:, 1], 0, ny - 1)
        ijk[:, 2] = np.clip(ijk[:, 2], 0, nz - 1)
        return ijk

    occ = np.zeros((nx, ny, nz), dtype=bool)
    v_ijk = _pts_to_ijk(verts)
    occ[v_ijk[:, 0], v_ijk[:, 1], v_ijk[:, 2]] = True

    if faces is not None and len(faces) > 0:
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        extra_pts = np.vstack([
            (v0 + v1 + v2) / 3.0,
            0.5 * (v0 + v1),
            0.5 * (v1 + v2),
            0.5 * (v2 + v0),
        ])
        e_ijk = _pts_to_ijk(extra_pts)
        occ[e_ijk[:, 0], e_ijk[:, 1], e_ijk[:, 2]] = True

    occ = binary_fill_holes(occ) | occ

    occ_coords = np.argwhere(occ)
    M = len(occ_coords)
    if M == 0:
        return np.where(allowed, raw_dists, np.inf)

    grid_id = np.full((nx, ny, nz), -1, dtype=np.int32)
    grid_id[occ_coords[:, 0], occ_coords[:, 1], occ_coords[:, 2]] = np.arange(M, dtype=np.int32)

    src_list = []
    dst_list = []
    wt_list = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue
                step_len = float(np.sqrt(dx * dx + dy * dy + dz * dz)) * h
                nx0 = occ_coords[:, 0] + dx
                ny0 = occ_coords[:, 1] + dy
                nz0 = occ_coords[:, 2] + dz
                in_b = (
                    (nx0 >= 0) & (nx0 < nx)
                    & (ny0 >= 0) & (ny0 < ny)
                    & (nz0 >= 0) & (nz0 < nz)
                )
                idx_a = np.nonzero(in_b)[0]
                if len(idx_a) == 0:
                    continue
                idx_b = grid_id[nx0[idx_a], ny0[idx_a], nz0[idx_a]]
                valid = idx_b >= 0
                if np.any(valid):
                    a_ok = idx_a[valid]
                    b_ok = idx_b[valid]
                    src_list.append(a_ok)
                    dst_list.append(b_ok)
                    wt_list.append(np.full(len(a_ok), step_len, dtype=np.float64))

    if not src_list:
        return np.where(allowed, raw_dists, np.inf)

    u_all = np.concatenate(src_list)
    v_all = np.concatenate(dst_list)
    w_all = np.concatenate(wt_list)
    voxel_graph = coo_matrix(
        (np.concatenate([w_all, w_all]), (np.concatenate([u_all, v_all]), np.concatenate([v_all, u_all]))),
        shape=(M, M),
    ).tocsr()

    vert_vid = grid_id[v_ijk[:, 0], v_ijk[:, 1], v_ijk[:, 2]]
    occ_centers = origin[None, :] + (occ_coords.astype(np.float64) + 0.5) * h

    masked_euclid = np.where(allowed, raw_dists, np.inf)
    closest_bone = np.argmin(masked_euclid, axis=1)
    eff_dists = np.full((N, K), np.inf, dtype=np.float64)

    if progress_cb is not None:
        progress_cb(0.20)

    for j in range(K):
        valid_j = allowed[:, j]
        if not np.any(valid_j):
            if progress_cb is not None:
                progress_cb(0.20 + 0.78 * (float(j + 1) / float(max(1, K))))
            continue

        seg_len = float(np.linalg.norm(tails[j] - heads[j]))
        n_samp = max(2, int(np.ceil(seg_len / max(h * 0.5, 1e-4))) + 1)
        ts = np.linspace(0.0, 1.0, n_samp)[:, None]
        bone_pts = heads[j][None, :] * (1.0 - ts) + tails[j][None, :] * ts
        b_ijk = _pts_to_ijk(bone_pts)
        b_vids = grid_id[b_ijk[:, 0], b_ijk[:, 1], b_ijk[:, 2]]
        b_vids = b_vids[b_vids >= 0]

        owned_vids = vert_vid[(closest_bone == j) & valid_j]
        owned_vids = owned_vids[owned_vids >= 0]

        if len(b_vids) > 0 and len(owned_vids) > 0:
            seeds = np.unique(np.concatenate([b_vids, owned_vids]))
        elif len(owned_vids) > 0:
            seeds = np.unique(owned_vids)
        elif len(b_vids) > 0:
            seeds = np.unique(b_vids)
        else:
            mid_j = 0.5 * (heads[j] + tails[j])
            nearest_vid = int(np.argmin(np.linalg.norm(occ_centers - mid_j[None, :], axis=1)))
            seeds = np.array([nearest_vid], dtype=np.int32)

        v_geo = dijkstra(voxel_graph, directed=False, indices=seeds, min_only=True)
        d_vert = np.where(vert_vid >= 0, v_geo[np.maximum(vert_vid, 0)], np.inf)
        combined = np.where(np.isfinite(d_vert), np.maximum(raw_dists[:, j], d_vert + 0.5 * h), np.inf)
        eff_dists[:, j] = np.where(valid_j, combined, np.inf)
        if progress_cb is not None:
            progress_cb(0.20 + 0.78 * (float(j + 1) / float(max(1, K))))

    unreached = np.all(~np.isfinite(eff_dists), axis=1)
    if np.any(unreached):
        eff_dists[unreached] = masked_euclid[unreached]
    return eff_dists


def compute_bone_weights(
    mesh: Union[MeshObject, np.ndarray],
    bones: Sequence[Bone],
    *,
    method: str = "distance",
    power: float = 4.0,
    max_influences: int = 4,
    isolate_sides: bool = True,
    symmetry_axis: int = 0,
    symmetry_center: Optional[float] = None,
    midline_margin: float = 1.0,
    bone_radii: Optional[Dict[str, float]] = None,
    region_masks: Optional[Dict[str, np.ndarray]] = None,
    smooth_iters: int = 0,
    smooth_alpha: float = 0.35,
    voxel_res: int = 56,
    eps: float = 1e-4,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> np.ndarray:
    """
    Compute a normalized ``(N_verts, N_bones)`` float32 skinning weight matrix for ``mesh``
    and ``bones`` with built-in side isolation, per-bone radius cutoffs, region masks,
    optional mesh-surface geodesic distance (preventing weight bleed across adjacent fingers
    or hanging arms next to the torso), and optional Laplacian smoothing.

    Args:
        mesh: Target ``MeshObject`` or ``(N, 3)`` array of world-space vertices.
        bones: Ordered sequence of ``Bone`` objects in rest/bind pose.
        method: ``"distance"`` (fast vectorized point-to-segment Euclidean) or
            ``"geodesic"`` (surface shortest-path Dijkstra along mesh edges; falls back
            to Euclidean when ``mesh`` has no faces).
        power: Inverse-distance falloff exponent (default ``4.0``).
        max_influences: Maximum non-zero bone influences kept per vertex (default ``4``;
            set ``<= 0`` to disable pruning).
        isolate_sides: If True (default), prevents ``_L``/``_R`` (or ``Left``/``Right``)
            bones from influencing vertices on the opposite side of the symmetry plane.
        symmetry_axis: Coordinate axis of bilateral symmetry (``0``=X, ``1``=Y, ``2``=Z).
        symmetry_center: Explicit symmetry plane coordinate along ``symmetry_axis``; if
            None, inferred from midline bones or mesh bounding box midpoint.
        midline_margin: Half-width tolerance band around ``symmetry_center`` in mm.
        bone_radii: Optional mapping ``{bone_name: max_radius_mm}`` limiting influence range.
        region_masks: Optional mapping ``{bone_name: bool_mask_(N,)}`` restricting a bone
            strictly to specific vertices (e.g. ``mesh.get_material_vertex_mask("Eyeballs")``).
        smooth_iters: Number of mesh-edge Laplacian weight smoothing passes (default ``0``).
        smooth_alpha: Blend factor in ``(0, 1]`` for each smoothing pass (default ``0.35``).
        eps: Minimum distance clamp to prevent division by zero.

    Returns:
        Normalized ``(N_verts, N_bones)`` ``np.float32`` weight matrix.
    """
    bone_list = list(bones)
    K = len(bone_list)
    if K == 0:
        raise ValueError("compute_bone_weights requires at least one Bone.")

    faces: Optional[np.ndarray] = None
    if isinstance(mesh, MeshObject):
        verts = np.asarray(mesh.get_vertices(), dtype=np.float64)
        f_arr = mesh.get_faces()
        faces = np.asarray(f_arr, dtype=np.int32) if len(f_arr) > 0 else None
    else:
        verts = np.asarray(mesh, dtype=np.float64).reshape(-1, 3)

    N = len(verts)
    if N == 0:
        return np.empty((0, K), dtype=np.float32)

    heads = np.array([b.world_head for b in bone_list], dtype=np.float64)
    tails = np.array([b.world_tail for b in bone_list], dtype=np.float64)
    mids = 0.5 * (heads + tails)

    raw_dists = _point_to_segment_distances(verts, heads, tails)
    allowed = np.ones((N, K), dtype=bool)

    # 1. Bilateral side isolation (_L vs _R)
    if isolate_sides:
        ax = int(symmetry_axis)
        sides = [_classify_bone_side(b.name) for b in bone_list]
        if symmetry_center is None:
            mid_coords = [float(mids[j, ax]) for j, s in enumerate(sides) if s is None]
            if mid_coords:
                sym_c = float(np.median(mid_coords))
            else:
                sym_c = 0.5 * float(verts[:, ax].min() + verts[:, ax].max())
        else:
            sym_c = float(symmetry_center)

        v_rel = verts[:, ax] - sym_c
        margin = float(max(0.0, midline_margin))
        for j, side in enumerate(sides):
            if side is None:
                continue
            bone_rel = float(mids[j, ax]) - sym_c
            if abs(bone_rel) <= 1e-6:
                continue
            if bone_rel > 0.0:
                allowed[:, j] &= v_rel >= -margin
            else:
                allowed[:, j] &= v_rel <= margin

    # 2. Explicit per-bone region masks (e.g. material/island masks for eyes/jaw)
    if region_masks:
        for j, b in enumerate(bone_list):
            if b.name in region_masks:
                mask = np.asarray(region_masks[b.name], dtype=bool).reshape(-1)
                if len(mask) != N:
                    raise ValueError(
                        f"Region mask for bone '{b.name}' has length {len(mask)}, expected {N}."
                    )
                allowed[:, j] &= mask

    # 3. Optional per-bone cutoff radii
    if bone_radii:
        for j, b in enumerate(bone_list):
            if b.name in bone_radii:
                rad = float(bone_radii[b.name])
                allowed[:, j] &= raw_dists[:, j] <= rad

    # 4. Effective distances / weights: Euclidean, Geodesic Surface, Geodesic Voxel, or Bone Heat Diffusion
    method_key = str(method).strip().lower()
    if method_key not in ("distance", "euclidean", "geodesic", "heat", "bone_heat", "voxel", "geodesic_voxel"):
        raise ValueError(
            f"Unknown skinning weight method {method!r}. Expected 'distance', 'geodesic', 'heat', or 'voxel'."
        )

    weights: Optional[np.ndarray] = None
    if method_key in ("heat", "bone_heat") and faces is not None and len(faces) > 0:
        if progress_cb is not None:
            progress_cb(0.15)
        weights = _compute_bone_heat_weights(verts, faces, raw_dists, allowed, eps=eps)
        if progress_cb is not None:
            progress_cb(0.95)
    elif method_key in ("voxel", "geodesic_voxel"):
        eff_dists = _compute_geodesic_voxel_distances(
            verts, faces, heads, tails, raw_dists, allowed, voxel_res=voxel_res, progress_cb=progress_cb
        )
    elif method_key == "geodesic" and faces is not None and len(faces) > 0:
        from scipy.sparse.csgraph import dijkstra

        graph = _build_mesh_edge_graph(verts, faces)
        masked_euclid = np.where(allowed, raw_dists, np.inf)
        closest_bone = np.argmin(masked_euclid, axis=1)
        eff_dists = np.full((N, K), np.inf, dtype=np.float64)
        if progress_cb is not None:
            progress_cb(0.15)

        for j, b in enumerate(bone_list):
            valid_j = allowed[:, j]
            if not np.any(valid_j):
                if progress_cb is not None:
                    progress_cb(0.15 + 0.80 * (float(j + 1) / float(max(1, K))))
                continue

            # Primary seeds: vertices owned by bone j in Voronoi sense (prevents crossing air gaps)
            seeds = np.where((closest_bone == j) & valid_j)[0]
            if len(seeds) == 0:
                # Fallback seeds: nearest allowed vertices to bone j
                d_col = masked_euclid[:, j]
                d_min = float(np.min(d_col))
                if not np.isfinite(d_min):
                    if progress_cb is not None:
                        progress_cb(0.15 + 0.80 * (float(j + 1) / float(max(1, K))))
                    continue
                thresh = d_min + max(float(b.radius) * 0.5, d_min * 0.25, 1e-3)
                seeds = np.where(d_col <= thresh)[0]
            if len(seeds) == 0:
                if progress_cb is not None:
                    progress_cb(0.15 + 0.80 * (float(j + 1) / float(max(1, K))))
                continue

            geo = dijkstra(graph, directed=False, indices=seeds, min_only=True)
            base_offset = float(np.min(raw_dists[seeds, j]))
            # Combine geodesic surface distance with small radial offset; keep Euclidean inside seed patch
            combined = np.where(np.isfinite(geo), np.maximum(raw_dists[:, j], geo + base_offset), np.inf)
            eff_dists[:, j] = np.where(valid_j, combined, np.inf)
            if progress_cb is not None:
                progress_cb(0.15 + 0.80 * (float(j + 1) / float(max(1, K))))

        # Fallback to masked Euclidean for disconnected islands without seeds
        unreached = np.all(~np.isfinite(eff_dists), axis=1)
        if np.any(unreached):
            eff_dists[unreached] = masked_euclid[unreached]
    else:
        eff_dists = np.where(allowed, raw_dists, np.inf)

    # 5. Inverse-distance weighting (skipped when Bone Heat already solved W directly)
    if weights is None:
        p_exp = float(max(0.1, power))
        safe_eps = float(max(1e-8, eps))
        with np.errstate(divide="ignore", invalid="ignore"):
            weights = np.where(
                np.isfinite(eff_dists),
                1.0 / np.power(np.maximum(eff_dists, safe_eps), p_exp),
                0.0,
            )

    # Use masked raw_dists for fallback when possible so side-isolation is respected
    fallback_dists = np.where(allowed, raw_dists, np.inf)
    no_allowed = np.all(~np.isfinite(fallback_dists), axis=1)
    if np.any(no_allowed):
        fallback_dists[no_allowed] = raw_dists[no_allowed]

    w_norm = _prune_and_normalize_weights(weights, fallback_dists, max_influences=max_influences)

    # 6. Optional Laplacian mesh-edge smoothing
    if smooth_iters > 0 and faces is not None and len(faces) > 0:
        from scipy.sparse import coo_matrix

        f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
        u = np.concatenate([f0, f1, f2, f1, f2, f0])
        v = np.concatenate([f1, f2, f0, f0, f1, f2])
        adj = coo_matrix((np.ones(len(u), dtype=np.float64), (u, v)), shape=(N, N)).tocsr()
        adj.data[:] = 1.0  # binary adjacency
        deg = np.asarray(adj.sum(axis=1)).reshape(-1)
        inv_deg = np.where(deg > 0, 1.0 / deg, 0.0)
        alpha = float(np.clip(smooth_alpha, 0.0, 1.0))

        w_work = w_norm.astype(np.float64)
        for _ in range(int(smooth_iters)):
            nbr_avg = (adj @ w_work) * inv_deg[:, None]
            has_nbr = deg > 0
            w_work[has_nbr] = (1.0 - alpha) * w_work[has_nbr] + alpha * nbr_avg[has_nbr]
            w_work = np.where(allowed, w_work, 0.0)
        w_norm = _prune_and_normalize_weights(w_work, fallback_dists, max_influences=max_influences)

    return w_norm


__all__ = [
    "SkinBinding",
    "SkinMethod",
    "SkinnedMesh",
    "compute_bone_weights",
    "heatmap_color",
    "compile_weight_lambda",
    "compile_transform_lambda",
    "DEFAULT_BONE_PALETTE",
]
