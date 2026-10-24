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
import inspect
import math
from typing import Optional, List, Tuple, Union, Sequence, Dict, Any, Callable
import numpy as np

from .object import MeshObject, DEFAULT_CAD_COLOR
from .bone import Bone
from .transform import combine_transforms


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
    ):
        if not bones:
            raise ValueError("SkinBinding requires at least one Bone.")

        self.bones: List[Bone] = list(bones)
        self.num_bones: int = len(self.bones)
        self.target_mesh: Optional[MeshObject] = target_mesh

        # Resolve rest vertices and mesh reference bind matrix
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
                target_mesh.rest_transform = target_mesh.transform_matrix.copy()
            if mesh_bind_matrix is None:
                mesh_bind_matrix = target_mesh.world_transform_matrix.copy()

        if rest_vertices is not None:
            self.rest_vertices: np.ndarray = np.asarray(rest_vertices, dtype=np.float32).copy()
            self.num_vertices: int = len(self.rest_vertices)
        else:
            self.rest_vertices = np.empty((0, 3), dtype=np.float32)
            self.num_vertices = 0

        self.mesh_bind_matrix: np.ndarray = (
            np.asarray(mesh_bind_matrix, dtype=np.float32).copy()
            if mesh_bind_matrix is not None
            else np.eye(4, dtype=np.float32)
        )

        # Store bind pose transforms for each bone: B_j
        if bind_matrices is not None:
            if len(bind_matrices) != self.num_bones:
                raise ValueError(f"Expected {self.num_bones} bind matrices, got {len(bind_matrices)}.")
            self.bind_matrices: List[np.ndarray] = [np.asarray(m, dtype=np.float32).copy() for m in bind_matrices]
        else:
            self.bind_matrices = [bone.world_transform_matrix.copy() for bone in self.bones]

        # Compute inverse bind matrices: B_j^{-1}
        self.inverse_bind_matrices: List[np.ndarray] = []
        for M in self.bind_matrices:
            try:
                inv_m = np.linalg.inv(M)
            except np.linalg.LinAlgError:
                inv_m = np.eye(4, dtype=np.float32)
            self.inverse_bind_matrices.append(inv_m.astype(np.float32))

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

        self._last_applied_bone_matrices: Optional[List[np.ndarray]] = None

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

    def deform_vertices(self, world_space: bool = False, target_mesh: Optional[MeshObject] = None) -> np.ndarray:
        """
        Evaluate Linear Blend Skinning (LBS) on all rest vertices.
        v'_i = sum_j ( w_{i, j} * M_j * B_j^{-1} * (M_mesh_bind * v_rest_local_i) )
        """
        if self.num_vertices == 0 or self.weights is None:
            return self.rest_vertices.copy()

        # Compute skinning transformation matrices: T_j = M_j @ B_j^{-1}
        T_mats = []
        for j, bone in enumerate(self.bones):
            M_curr = bone.world_transform_matrix
            B_inv = self.inverse_bind_matrices[j]
            T = (M_curr @ B_inv).astype(np.float32)
            T_mats.append(T)

        T_stack = np.stack(T_mats, axis=0)  # Shape: (K, 4, 4)

        # 1. Convert rest local vertices to rest world vertices using mesh_bind_matrix
        v_homo = np.hstack([self.rest_vertices, np.ones((self.num_vertices, 1), dtype=np.float32)])
        rest_world_verts = (v_homo @ self.mesh_bind_matrix.T)[:, :3].astype(np.float32)
        rest_world_homo = np.hstack([rest_world_verts, np.ones((self.num_vertices, 1), dtype=np.float32)])

        # 2. Transform rest world vertices by every bone: (K, N, 3)
        transformed_bones = np.einsum("ni,kji->kjn", rest_world_homo, T_stack)[:, :3, :]
        transformed_bones = np.swapaxes(transformed_bones, 1, 2)  # (K, N, 3)

        # 3. Blend across bones using weights (N, K)
        deformed_world = np.sum(self.weights.T[:, :, np.newaxis] * transformed_bones, axis=0)  # (N, 3)

        # 4. If local coordinates are requested (world_space=False):
        # Convert deformed world vertices back into target_mesh's current local coordinate frame
        if not world_space:
            mesh = target_mesh or self.target_mesh
            if mesh is not None:
                M_curr = mesh.world_transform_matrix
                try:
                    M_curr_inv = np.linalg.inv(M_curr)
                except np.linalg.LinAlgError:
                    M_curr_inv = np.eye(4, dtype=np.float32)
                def_homo = np.hstack([deformed_world, np.ones((self.num_vertices, 1), dtype=np.float32)])
                return (def_homo @ M_curr_inv.T)[:, :3].astype(np.float32)

        return deformed_world.astype(np.float32)

    def deform_transform(self, target_mesh: Optional[MeshObject] = None) -> np.ndarray:
        """
        Evaluate blended transform matrix for object-level transform skinning.
        Returns:
            Blended 4x4 local transform matrix for target_mesh.
        """
        if self.transform_weights is None:
            return np.eye(4, dtype=np.float32)

        mesh = target_mesh or self.target_mesh
        rest_world_mat = (
            getattr(mesh, "rest_transform", None)
            if mesh is not None and getattr(mesh, "rest_transform", None) is not None
            else self.mesh_bind_matrix
        )

        # Compute blended delta matrix: T_blend = sum_j ( w_j * M_j @ B_j^{-1} )
        T_blend = np.zeros((4, 4), dtype=np.float32)
        for j, bone in enumerate(self.bones):
            w = float(self.transform_weights[j])
            if w <= 0.0:
                continue
            M_curr = bone.world_transform_matrix
            B_inv = self.inverse_bind_matrices[j]
            T_j = M_curr @ B_inv
            T_blend += (w * T_j).astype(np.float32)

        new_world_mat = T_blend @ rest_world_mat

        # Ensure rotational part remains a pure orthonormal rotation without scale distortion
        try:
            R_raw = new_world_mat[:3, :3]
            U, _, Vt = np.linalg.svd(R_raw)
            R_ortho = U @ Vt
            if np.linalg.det(R_ortho) < 0:
                U[:, -1] *= -1
                R_ortho = U @ Vt
            rest_scales = np.linalg.norm(rest_world_mat[:3, :3], axis=0)
            new_world_mat[:3, :3] = R_ortho * rest_scales[np.newaxis, :]
        except Exception:
            pass

        # Convert to local matrix if mesh has parent
        if mesh is not None and getattr(mesh, "_parent", None) is not None:
            try:
                parent_world = mesh._parent.world_transform_matrix
                p_inv = np.linalg.inv(parent_world)
                return (p_inv @ new_world_mat).astype(np.float32)
            except Exception:
                return new_world_mat

        return new_world_mat

    def apply(self, target_mesh: MeshObject, world_space: bool = False) -> None:
        """
        Apply active skinning deformation to target_mesh:
        - Deforms vertices if vertex skinning weights are present.
        - Deforms object transform if transform skinning weights are present.
        """
        if self.weights is not None and self.num_vertices > 0:
            target_mesh._vertices = self.deform_vertices(world_space=world_space, target_mesh=target_mesh)
            target_mesh._mesh_cached = True
            target_mesh._cached_weight_face_colors = None
            target_mesh.invalidate_transform_cache()
            if len(target_mesh.faces) > 0:
                target_mesh.recompute_normals()

        if self.transform_weights is not None:
            target_mesh.transform_matrix = self.deform_transform(target_mesh=target_mesh)

        self._last_applied_bone_matrices = [b.world_transform_matrix.copy() for b in self.bones]

    def ensure_updated(self, target_mesh: MeshObject) -> None:
        """
        Check if any bone world transform has changed since last evaluation.
        If changed, automatically re-evaluate skinning deformation.
        """
        current_mats = [b.world_transform_matrix for b in self.bones]
        if self._last_applied_bone_matrices is None or not all(
            np.array_equal(curr, last)
            for curr, last in zip(current_mats, self._last_applied_bone_matrices)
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


def create_skinned_cylinder(
    length: float = 60.0,
    radius: float = 6.0,
    num_bones: int = 3,
    radial_segments: int = 24,
    height_segments: int = 36,
    name: str = "SkinnedArm",
) -> Tuple[MeshObject, Bone, List[Bone]]:
    """
    Generate an articulated multi-segment cylinder MeshObject rigged with an organic Bone chain.
    Returns:
        (skinned_mesh_object, root_bone, bone_list)
    """
    # 1. Create subdivision cylinder vertices and faces along Z axis from 0 to length
    zs = np.linspace(0.0, length, height_segments + 1, dtype=np.float32)
    thetas = np.linspace(0.0, 2.0 * math.pi, radial_segments, endpoint=False, dtype=np.float32)

    verts = []
    for z in zs:
        rel_z = z / length
        bulge = 1.0 + 0.15 * math.sin(rel_z * math.pi * num_bones)
        r = radius * bulge
        for th in thetas:
            x = float(r * math.cos(th))
            y = float(r * math.sin(th))
            verts.append([x, y, float(z)])

    verts_arr = np.array(verts, dtype=np.float32)

    faces = []
    for h in range(height_segments):
        ring0 = h * radial_segments
        ring1 = (h + 1) * radial_segments
        for r_idx in range(radial_segments):
            next_r = (r_idx + 1) % radial_segments
            v0 = ring0 + r_idx
            v1 = ring0 + next_r
            v2 = ring1 + next_r
            v3 = ring1 + r_idx
            faces.append([v0, v1, v2])
            faces.append([v0, v2, v3])

    faces_arr = np.array(faces, dtype=np.int32)

    # 2. Build hierarchical bone chain
    bone_len = length / float(num_bones)
    root_bone = Bone(f"{name}_RootBone", length=bone_len, radius=radius * 0.45)
    bone_list = [root_bone]

    curr_parent = root_bone
    for b_idx in range(1, num_bones):
        child_bone = Bone(f"{name}_Bone{b_idx}", length=bone_len, radius=radius * 0.4)
        curr_parent.add_child_bone(child_bone, position=[0.0, 0.0, bone_len])
        bone_list.append(child_bone)
        curr_parent = child_bone

    # 3. Create standard MeshObject and skin it to root_bone
    mesh = MeshObject(
        name=name,
        vertices=verts_arr,
        faces=faces_arr,
        color=(210, 180, 150, 255),
    )

    # Use lambda skinning based on skeleton barycentric coordinate u along the arm
    binding = root_bone.skin(
        mesh,
        bones=bone_list,
        weight_fn=lambda idx, pos, bone, barycentric, skeleton_barycentric: (
            max(0.0, 1.0 - abs(skeleton_barycentric - (bone_list.index(bone) / float(num_bones))) * num_bones)
        ),
    )

    return mesh, root_bone, bone_list


__all__ = [
    "SkinBinding",
    "SkinnedMesh",
    "create_skinned_cylinder",
    "heatmap_color",
    "compile_weight_lambda",
    "compile_transform_lambda",
    "DEFAULT_BONE_PALETTE",
]
