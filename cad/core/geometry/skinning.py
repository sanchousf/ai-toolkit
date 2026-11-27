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
from .transform import Transform, combine_transforms, quat_slerp, quat_nlerp, matrix_to_quat, quat_to_matrix, quat_multiply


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
            t_w = (self.bind_matrices[j] @ np.append(tail_loc, 1.0))[:3]
            bone_tails_bind.append(t_w)

        for i in range(N):
            l_pos = self.rest_vertices[i]
            w_pos = world_verts[i]
            u_bary = float(skel_barys[i])

            for j, b in enumerate(self.bones):
                # Vertex in bone reference local coordinate frame
                B_inv = self.inverse_bind_matrices[j]
                bone_pos = (B_inv @ np.append(w_pos, 1.0))[:3].astype(np.float32)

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
            bone_pos = (B_inv @ np.append(obj_pos, 1.0))[:3].astype(np.float32)

            head_w = self.bind_matrices[j][:3, 3]
            tails_loc = b.get_bone_tails_local()
            tail_loc = tails_loc[0] if len(tails_loc) > 0 else np.array([0.0, 0.0, float(b.length)], dtype=np.float32)
            tail_w = (self.bind_matrices[j] @ np.append(tail_loc, 1.0))[:3]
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
            tail_w = (M @ np.append(tail_loc, 1.0))[:3]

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

        # Compute delta transforms for each bone directly in Transform space: T_j = M_j @ B_j^{-1}
        delta_transforms = [
            bone.world_transform @ inv_bind
            for bone, inv_bind in zip(self.bones, self.inverse_bind_transforms)
        ]

        # Convert rest local vertices to rest world vertices using mesh_bind_transform
        rest_world_verts = self.mesh_bind_transform.transform_point(self.rest_vertices)

        if active_method == SkinMethod.DUAL_QUATERNION:
            # Dual Quaternion Linear Blending (DLB) - Maya DQS standard
            qr_list = []
            qd_list = []
            for tf in delta_transforms:
                qr, qd = tf.to_dual_quaternion()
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
            R_stack = np.stack([tf.rotation_matrix for tf in delta_transforms], axis=0)  # (K, 3, 3)
            t_stack = np.stack([tf.position for tf in delta_transforms], axis=0)         # (K, 3)
            transformed_bones = (rest_world_verts[np.newaxis, :, :] @ R_stack.transpose(0, 2, 1)) + t_stack[:, np.newaxis, :]
            deformed_world = np.sum(self.weights.T[:, :, np.newaxis] * transformed_bones, axis=0)

        # If local coordinates are requested (world_space=False):
        # Convert deformed world vertices back into target_mesh's local frame using its Transform
        if not world_space:
            mesh = target_mesh or self.target_mesh
            if mesh is not None:
                return mesh.world_transform.inverse_transform_point(deformed_world).astype(np.float32)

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
        self._dirty = True
        if self.target_mesh is not None:
            # Invalidate cached transformed geometry on target mesh so get_vertices evaluates
            self.target_mesh.invalidate_transform_cache()

    def apply(self, target_mesh: MeshObject, world_space: bool = False) -> None:
        """
        Apply active skinning deformation to target_mesh:
        - Deforms vertices if vertex skinning weights are present.
        - Deforms object transform if transform skinning weights are present.
        """
        self._dirty = False
        if self.weights is not None and self.num_vertices > 0:
            target_mesh._vertices = self.deform_vertices(world_space=world_space, target_mesh=target_mesh)
            target_mesh._mesh_cached = True
            target_mesh._cached_weight_face_colors = None
            target_mesh.invalidate_transform_cache()
            if len(target_mesh.faces) > 0:
                target_mesh.recompute_normals()

        if self.transform_weights is not None:
            new_tf = self.deform_transform(target_mesh=target_mesh)
            target_mesh._transform = new_tf
            target_mesh.invalidate_transform_cache()

        self._last_applied_bone_transforms = [b.world_transform.copy() for b in self.bones]

    def ensure_updated(self, target_mesh: MeshObject) -> None:
        """
        Check if binding is dirty or any bone world transform has changed since last evaluation.
        If changed, automatically re-evaluate skinning deformation.
        """
        if getattr(self, "_dirty", True):
            self.apply(target_mesh, world_space=False)
            return

        curr_tfs = [b.world_transform for b in self.bones]
        if self._last_applied_bone_transforms is None or not all(
            curr == last
            for curr, last in zip(curr_tfs, self._last_applied_bone_transforms)
        ):
            self.apply(target_mesh, world_space=False)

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


__all__ = [
    "SkinBinding",
    "SkinMethod",
    "SkinnedMesh",
    "heatmap_color",
    "compile_weight_lambda",
    "compile_transform_lambda",
    "DEFAULT_BONE_PALETTE",
]
