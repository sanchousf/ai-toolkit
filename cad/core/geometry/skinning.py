"""
Skinning & Linear Blend Skinning (LBS) Module for 3D CAD & Rigging.
Provides SkinnedMesh and SkinBinding for binding meshes to skeletal hierarchies
with automatic distance/linear-axis weighting, real-time deformation, and weight heatmap visualization.
"""

from __future__ import annotations
import math
from typing import Optional, List, Tuple, Union, Sequence, Dict, Any
import numpy as np

try:
    from .object import MeshObject, DEFAULT_CAD_COLOR
    from .bone import Bone
    from .transform import combine_transforms
except (ImportError, ValueError):
    from core.geometry.object import MeshObject, DEFAULT_CAD_COLOR
    from core.geometry.bone import Bone
    from core.geometry.transform import combine_transforms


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


class SkinBinding:
    """
    Manages skeletal bind poses, inverse bind matrices, and vertex-bone weights.
    Performs fast, vectorized Linear Blend Skinning (LBS) on 3D vertices and normals.
    """

    def __init__(
        self,
        bones: List[Bone],
        rest_vertices: np.ndarray,
        weights: Optional[np.ndarray] = None,
        bind_matrices: Optional[List[np.ndarray]] = None,
    ):
        if not bones:
            raise ValueError("SkinBinding requires at least one Bone.")

        self.bones: List[Bone] = list(bones)
        self.num_bones: int = len(self.bones)
        self.rest_vertices: np.ndarray = np.asarray(rest_vertices, dtype=np.float32).copy()
        self.num_vertices: int = len(self.rest_vertices)

        # Store bind pose transforms for each bone
        if bind_matrices is not None:
            if len(bind_matrices) != self.num_bones:
                raise ValueError(f"Expected {self.num_bones} bind matrices, got {len(bind_matrices)}.")
            self.bind_matrices: List[np.ndarray] = [np.asarray(m, dtype=np.float32).copy() for m in bind_matrices]
        else:
            # Capture current world transform of each bone as its rest bind pose
            self.bind_matrices = [bone.world_transform_matrix.copy() for bone in self.bones]

        # Compute inverse bind matrices: B_j^{-1}
        self.inverse_bind_matrices: List[np.ndarray] = []
        for M in self.bind_matrices:
            try:
                inv_m = np.linalg.inv(M)
            except np.linalg.LinAlgError:
                inv_m = np.eye(4, dtype=np.float32)
            self.inverse_bind_matrices.append(inv_m.astype(np.float32))

        # Setup or auto-calculate weights: (N, K)
        if weights is not None:
            w_arr = np.asarray(weights, dtype=np.float32)
            if w_arr.shape != (self.num_vertices, self.num_bones):
                raise ValueError(
                    f"Weight matrix shape {w_arr.shape} does not match (num_verts={self.num_vertices}, num_bones={self.num_bones})."
                )
            # Ensure row normalization
            row_sums = np.sum(w_arr, axis=1, keepdims=True)
            safe_sums = np.where(row_sums < 1e-8, 1.0, row_sums)
            self.weights: np.ndarray = (w_arr / safe_sums).astype(np.float32)
        else:
            self.weights = self.auto_compute_distance_weights()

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
            # Bone head is at local (0, 0, 0)
            head_w = M[:3, 3]
            # Bone tail
            tails_loc = bone.get_bone_tails_local()
            tail_loc = tails_loc[0] if len(tails_loc) > 0 else np.array([0.0, 0.0, float(bone.length)], dtype=np.float32)
            tail_w = (M @ np.append(tail_loc, 1.0))[:3]

            seg = tail_w - head_w
            seg_len_sq = float(np.dot(seg, seg))

            if seg_len_sq < 1e-8:
                # Point joint
                diff = self.rest_vertices - head_w
                dist = np.linalg.norm(diff, axis=1)
            else:
                # Projection along line segment [head_w, tail_w]
                v_head = self.rest_vertices - head_w
                t = np.clip(np.sum(v_head * seg, axis=1) / seg_len_sq, 0.0, 1.0)
                proj = head_w + t[:, np.newaxis] * seg
                dist = np.linalg.norm(self.rest_vertices - proj, axis=1)

            # Weight inversely proportional to distance
            weights[:, j] = 1.0 / np.power(dist / max(1.0, bone.radius) + eps, falloff_power)

        # Normalize rows to sum to 1.0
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
        Ideal for cylindrical arms, tentacles, spine columns, and articulated mechanical limbs.
        """
        coords = self.rest_vertices[:, axis]
        N = self.num_vertices
        K = self.num_bones
        weights = np.zeros((N, K), dtype=np.float32)

        j_pos = list(joint_positions)
        if len(j_pos) != K:
            raise ValueError(f"Number of joint positions ({len(j_pos)}) must match number of bones ({K}).")

        # Compute default blend width based on distance between joints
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
                # Distance to this joint's domain
                dist = abs(c - pj)
                weights[i, j] = max(0.0, 1.0 - (dist / max(1e-4, blend_width * 1.5)))

            # Fallback if no bone got weight
            if np.sum(weights[i]) < 1e-6:
                closest_j = int(np.argmin([abs(c - pj) for pj in j_pos]))
                weights[i, closest_j] = 1.0

        # Normalize
        row_sums = np.sum(weights, axis=1, keepdims=True)
        return (weights / np.where(row_sums < 1e-8, 1.0, row_sums)).astype(np.float32)

    def deform_vertices(self, world_space: bool = False) -> np.ndarray:
        """
        Evaluate Linear Blend Skinning (LBS) on all rest vertices.
        v'_i = sum_j ( w_{i, j} * M_j * B_j^{-1} * v_i )
        
        Returns:
            Deformed vertices array of shape (N, 3), float32.
        """
        # 1. Compute skinning transformation matrices: T_j = M_j @ B_j^{-1}
        T_mats = []
        for j, bone in enumerate(self.bones):
            M_curr = bone.world_transform_matrix
            B_inv = self.inverse_bind_matrices[j]
            T = (M_curr @ B_inv).astype(np.float32)
            T_mats.append(T)

        T_stack = np.stack(T_mats, axis=0)  # Shape: (K, 4, 4)

        # 2. Vectorized Homogeneous coordinates: (N, 4)
        v_homo = np.hstack([self.rest_vertices, np.ones((self.num_vertices, 1), dtype=np.float32)])

        # 3. Transform rest vertices by every bone: (K, N, 3)
        # T_stack is (K, 4, 4), v_homo is (N, 4)
        # (v_homo @ T_j.T) gives shape (N, 4) for each bone
        transformed_bones = np.einsum("ni,kji->kjn", v_homo, T_stack)[:, :3, :] # (K, 3, N)
        transformed_bones = np.swapaxes(transformed_bones, 1, 2)  # (K, N, 3)

        # 4. Blend across bones using weights (N, K):
        # weights[:, j, None] * transformed_bones[j] summed over j
        deformed = np.sum(self.weights.T[:, :, np.newaxis] * transformed_bones, axis=0)  # (N, 3)

        if not world_space and self.bones:
            # If local space relative to root bone is requested
            root_inv = np.linalg.inv(self.bones[0].root_bone.world_transform_matrix)
            def_homo = np.hstack([deformed, np.ones((self.num_vertices, 1), dtype=np.float32)])
            deformed = (def_homo @ root_inv.T)[:, :3].astype(np.float32)

        return deformed.astype(np.float32)

    def get_vertex_weight_colors(
        self,
        bone_idx: Optional[int] = None,
        palette: Optional[List[Tuple[int, int, int]]] = None,
    ) -> np.ndarray:
        """
        Generate (N, 4) uint8 RGBA vertex colors visualizing bone influences.
        
        Args:
            bone_idx: If set, renders a scientific heatmap (Blue -> Cyan -> Green -> Yellow -> Red)
                      for that specific bone's weights.
                      If None, blends distinct vibrant colors for all bones simultaneously.
        """
        N = self.num_vertices
        colors = np.zeros((N, 4), dtype=np.uint8)
        colors[:, 3] = 255  # Fully opaque

        if bone_idx is not None and 0 <= bone_idx < self.num_bones:
            # Single bone heatmap
            w = self.weights[:, bone_idx]
            for i in range(N):
                rgb = heatmap_color(w[i])
                colors[i, 0] = rgb[0]
                colors[i, 1] = rgb[1]
                colors[i, 2] = rgb[2]
        else:
            # Blended multi-bone visualization
            pal = palette or DEFAULT_BONE_PALETTE
            K = min(self.num_bones, len(pal))
            pal_arr = np.array([pal[j % len(pal)] for j in range(self.num_bones)], dtype=np.float32)  # (K, 3)
            # Weighted sum: (N, 3)
            blended_rgb = np.clip(self.weights @ pal_arr, 0.0, 255.0).astype(np.uint8)
            colors[:, :3] = blended_rgb

        return colors


class SkinnedMesh(MeshObject):
    """
    Deformable 3D Mesh entity driven by an underlying skeleton of Bone objects.
    Subclasses MeshObject to drop seamlessly into existing CAD scenes, viewports,
    and rendering pipelines.
    """

    def __init__(
        self,
        name: str = "SkinnedMesh",
        base_mesh: Optional[MeshObject] = None,
        vertices: Optional[np.ndarray] = None,
        faces: Optional[np.ndarray] = None,
        bones: Optional[List[Bone]] = None,
        weights: Optional[np.ndarray] = None,
        color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
        show_weights: bool = False,
        weight_bone_index: Optional[int] = None,
        user_data: Any = None,
        visible: bool = True,
    ):
        if base_mesh is not None:
            v = base_mesh.get_vertices()
            f = base_mesh.get_faces()
            col = getattr(base_mesh, "color", color)
        else:
            v = vertices if vertices is not None else np.empty((0, 3), dtype=np.float32)
            f = faces if faces is not None else np.empty((0, 3), dtype=np.int32)
            col = color

        super().__init__(name=name, vertices=v, faces=f, color=col, user_data=user_data, visible=visible)

        self.rest_vertices: np.ndarray = self.vertices.copy()
        self.rest_faces: np.ndarray = self.faces.copy()
        self.binding: Optional[SkinBinding] = None
        self._show_weights: bool = bool(show_weights)
        self._weight_bone_index: Optional[int] = weight_bone_index
        self._cached_weight_face_colors: Optional[np.ndarray] = None

        if bones:
            self.bind(bones, weights=weights)

    # ---------------- Binding & Weighting ----------------

    def bind(
        self,
        bones: List[Bone],
        weights: Optional[np.ndarray] = None,
        bind_matrices: Optional[List[np.ndarray]] = None,
    ) -> SkinBinding:
        """
        Bind this mesh to a skeleton of Bone objects.
        Captures the current bone positions as the reference rest bind pose.
        """
        self.binding = SkinBinding(
            bones=bones,
            rest_vertices=self.rest_vertices,
            weights=weights,
            bind_matrices=bind_matrices,
        )
        self.update_skin()
        return self.binding

    @property
    def bones(self) -> List[Bone]:
        """List of bones influencing this skinned mesh."""
        return self.binding.bones if self.binding else []

    @property
    def weights(self) -> Optional[np.ndarray]:
        """Per-vertex bone weight matrix of shape (num_vertices, num_bones)."""
        return self.binding.weights if self.binding else None

    @weights.setter
    def weights(self, val: np.ndarray) -> None:
        if self.binding:
            w_arr = np.asarray(val, dtype=np.float32)
            row_sums = np.sum(w_arr, axis=1, keepdims=True)
            self.binding.weights = (w_arr / np.where(row_sums < 1e-8, 1.0, row_sums)).astype(np.float32)
            self.update_skin()

    # ---------------- Weight Visualization ----------------

    @property
    def show_weights(self) -> bool:
        """Whether vertex bone weights are visualized as face colors."""
        return self._show_weights

    @show_weights.setter
    def show_weights(self, val: bool) -> None:
        self._show_weights = bool(val)
        self._cached_weight_face_colors = None
        self.invalidate_transform_cache()

    @property
    def weight_bone_index(self) -> Optional[int]:
        """Index of specific bone to visualize as heatmap, or None for multi-bone blend."""
        return self._weight_bone_index

    @weight_bone_index.setter
    def weight_bone_index(self, val: Optional[int]) -> None:
        self._weight_bone_index = val
        self._cached_weight_face_colors = None
        self.invalidate_transform_cache()

    @property
    def face_colors(self) -> np.ndarray:
        """
        Provide face colors for 3D viewport rendering.
        If show_weights is enabled, returns vibrant per-face bone influence colors.
        """
        if self._show_weights and self.binding is not None and len(self.faces) > 0:
            if self._cached_weight_face_colors is None:
                v_cols = self.binding.get_vertex_weight_colors(bone_idx=self._weight_bone_index)
                # Average vertex colors to faces: (N_faces, 3) vertices per face
                f = self.faces
                f_cols = np.mean(v_cols[f, :3], axis=1).astype(np.uint8)
                alpha = np.full((len(f), 1), 255, dtype=np.uint8)
                self._cached_weight_face_colors = np.hstack([f_cols, alpha])
            return self._cached_weight_face_colors.copy()

        return super().face_colors

    # ---------------- Deformation & Evaluation ----------------

    def update_skin(self, world_space: bool = False) -> None:
        """
        Recompute linear blend skinning deformation from active bone world transforms.
        Updates mesh vertices, recomputes surface normals, and invalidates caches.
        """
        if self.binding is None or len(self.rest_vertices) == 0:
            return

        deformed_v = self.binding.deform_vertices(world_space=world_space)
        self._vertices = deformed_v
        self._cached_weight_face_colors = None
        self.invalidate_transform_cache()

        if len(self.faces) > 0:
            self.recompute_normals()

    def reset_pose(self) -> None:
        """Reset deformed vertices back to rest pose."""
        self._vertices = self.rest_vertices.copy()
        self.invalidate_transform_cache()
        if len(self.faces) > 0:
            self.recompute_normals()


# ---------------- Procedural Skinned Model Generators ----------------

def create_skinned_cylinder(
    length: float = 60.0,
    radius: float = 6.0,
    num_bones: int = 3,
    radial_segments: int = 24,
    height_segments: int = 36,
    name: str = "SkinnedArm",
) -> Tuple[SkinnedMesh, Bone, List[Bone]]:
    """
    Generate an articulated multi-segment cylinder mesh rigged with an organic Bone chain.
    Returns:
        (skinned_mesh, root_bone, bone_list)
    """
    # 1. Create subdivision cylinder vertices and faces along Z axis from 0 to length
    zs = np.linspace(0.0, length, height_segments + 1, dtype=np.float32)
    thetas = np.linspace(0.0, 2.0 * math.pi, radial_segments, endpoint=False, dtype=np.float32)

    verts = []
    for z in zs:
        # Subtle organic taper and joint bulging
        rel_z = z / length
        bulge = 1.0 + 0.15 * math.sin(rel_z * math.pi * num_bones)
        r = radius * bulge
        for th in thetas:
            x = float(r * math.cos(th))
            y = float(r * math.sin(th))
            verts.append([x, y, float(z)])

    verts_arr = np.array(verts, dtype=np.float32)

    # Faces connecting rings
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

    # 3. Create SkinnedMesh and bind
    skinned_mesh = SkinnedMesh(
        name=name,
        vertices=verts_arr,
        faces=faces_arr,
        color=(210, 180, 150, 255),
    )
    binding = skinned_mesh.bind(bone_list)

    # Compute smooth axis weights along Z
    joint_zs = [i * bone_len for i in range(num_bones)]
    skinned_mesh.weights = binding.auto_compute_axis_weights(joint_zs, axis=2, blend_width=bone_len * 0.6)

    return skinned_mesh, root_bone, bone_list


__all__ = [
    "SkinBinding",
    "SkinnedMesh",
    "create_skinned_cylinder",
    "heatmap_color",
    "DEFAULT_BONE_PALETTE",
]

