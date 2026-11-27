"""
Rigging and Skinning Bone Entity Module.
Provides the Bone class, an ObjectGroup subclass for hierarchical skeletal rigging.
"""

from __future__ import annotations
import math
import weakref
from typing import Optional, List, Tuple, Union, Sequence, Any, Set, Iterator
import numpy as np

try:
    import dearpygui.dearpygui as dpg
    import dearpygui._dearpygui as _internal_dpg

    if not getattr(_internal_dpg, "_context_guard_installed", False):
        _dpg_orig_create_context = _internal_dpg.create_context
        _dpg_orig_destroy_context = _internal_dpg.destroy_context
        _dpg_orig_does_item_exist = _internal_dpg.does_item_exist
        _dpg_context_active = False

        def _safe_create_context(*args, **kwargs):
            global _dpg_context_active
            res = _dpg_orig_create_context(*args, **kwargs)
            _dpg_context_active = True
            return res

        def _safe_destroy_context(*args, **kwargs):
            global _dpg_context_active
            _dpg_context_active = False
            return _dpg_orig_destroy_context(*args, **kwargs)

        def _safe_does_item_exist(item, **kwargs):
            global _dpg_context_active
            if not _dpg_context_active:
                return False
            try:
                return _dpg_orig_does_item_exist(item, **kwargs)
            except Exception:
                return False

        _internal_dpg.create_context = _safe_create_context
        _internal_dpg.destroy_context = _safe_destroy_context
        _internal_dpg.does_item_exist = _safe_does_item_exist
        dpg.create_context = _safe_create_context
        dpg.destroy_context = _safe_destroy_context
        dpg.does_item_exist = _safe_does_item_exist
        _internal_dpg._context_guard_installed = True
except (ImportError, Exception):
    dpg = None

from .object import MeshObject, ObjectGroup
from .transform import Transform, combine_transforms, euler_to_matrix, matrix_to_euler


def _rotation_matrix_align_z(
    direction: Sequence[float],
    hint_up: Sequence[float] = (0.0, 1.0, 0.0),
    roll_deg: float = 0.0,
) -> np.ndarray:
    """Build a right-handed 3x3 rotation matrix whose local +Z axis aligns with ``direction``."""
    z = np.asarray(direction, dtype=np.float64).reshape(3)
    z_norm = float(np.linalg.norm(z))
    if z_norm < 1e-8:
        R = np.eye(3, dtype=np.float64)
    else:
        z = z / z_norm
        up = np.asarray(hint_up, dtype=np.float64).reshape(3)
        up_norm = float(np.linalg.norm(up))
        if up_norm < 1e-8 or abs(float(np.dot(z, up / up_norm))) > 0.98:
            up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(float(np.dot(z, up))) > 0.98:
                up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            up = up / up_norm
        x = np.cross(up, z)
        x /= max(1e-12, float(np.linalg.norm(x)))
        y = np.cross(z, x)
        y /= max(1e-12, float(np.linalg.norm(y)))
        R = np.column_stack([x, y, z])

    if abs(float(roll_deg)) > 1e-8:
        R_roll = np.asarray(euler_to_matrix(0.0, 0.0, float(roll_deg), order="XYZ", degrees=True), dtype=np.float64)
        R = R @ R_roll
    return R


# Default Maya-style color palette for bones and skeleton rigs
DEFAULT_BONE_COLOR: Tuple[int, int, int, int] = (235, 215, 175, 255)      # Warm bone / ivory
DEFAULT_SELECTED_BONE_COLOR: Tuple[int, int, int, int] = (50, 215, 75, 255)  # Maya bright green selection
DEFAULT_JOINT_COLOR: Tuple[int, int, int, int] = (80, 160, 240, 255)       # Cyan/blue joint pivot
DEFAULT_SHADOW_COLOR: Tuple[int, int, int, int] = (15, 15, 20, 200)        # Contrast drop-shadow


class Bone(ObjectGroup):
    """
    Hierarchical Bone entity for character and mechanical rigging.

    Subclasses ObjectGroup to support child bones and attached mesh objects.
    Acts purely as a parent spatial transformation node for downstream objects,
    while keeping its own visual gizmo representation strictly isolated from
    scene geometry (vertices, faces, normals, SDF evaluation, and boolean CSG).
    """

    def __init__(
        self,
        name: str = "Bone",
        length: float = 10.0,
        radius: float = 2.0,
        color: Tuple[int, int, int, int] = DEFAULT_BONE_COLOR,
        selected_color: Tuple[int, int, int, int] = DEFAULT_SELECTED_BONE_COLOR,
        joint_color: Tuple[int, int, int, int] = DEFAULT_JOINT_COLOR,
        show_gizmo: bool = True,
        objects: Optional[List[MeshObject]] = None,
        user_data: Any = None,
        visible: bool = True,
    ):
        super().__init__(name=name, objects=objects, color=color, user_data=user_data, visible=visible)
        self.length: float = float(max(1e-4, length))
        self.radius: float = float(max(1e-4, radius))
        self.selected_color: Tuple[int, int, int, int] = selected_color
        self.joint_color: Tuple[int, int, int, int] = joint_color
        self._show_gizmo: bool = bool(show_gizmo)

    # ---------------- Visual Representation (Gizmo) Toggle ----------------

    @property
    def show_gizmo(self) -> bool:
        """Whether this bone's visual gizmo (and its skeleton overlay) is displayed."""
        return self._show_gizmo

    @show_gizmo.setter
    def show_gizmo(self, val: bool) -> None:
        self._show_gizmo = bool(val)

    @property
    def gizmo_visible(self) -> bool:
        """Alias for show_gizmo."""
        return self._show_gizmo

    @gizmo_visible.setter
    def gizmo_visible(self, val: bool) -> None:
        self._show_gizmo = bool(val)

    # ---------------- Skeletal Hierarchy Navigation ----------------

    @property
    def child_bones(self) -> List[Bone]:
        """Direct child Bone instances parented under this bone."""
        return [c for c in self.children if isinstance(c, Bone)]

    @property
    def child_meshes(self) -> List[MeshObject]:
        """Direct non-bone child objects (geometry) parented under this bone."""
        return [c for c in self.children if not isinstance(c, Bone)]

    @property
    def is_leaf(self) -> bool:
        """Whether this bone is a terminal/leaf bone in the skeleton (has no child bones)."""
        return len(self.child_bones) == 0

    @property
    def parent_bone(self) -> Optional[Bone]:
        """Immediate ancestor Bone in the hierarchy, or None if root."""
        curr = getattr(self, "_parent", None)
        while curr is not None:
            if isinstance(curr, Bone):
                return curr
            curr = getattr(curr, "_parent", None)
        return None

    @property
    def root_bone(self) -> Bone:
        """The root/topmost Bone of this skeleton hierarchy."""
        curr = self
        while curr.parent_bone is not None:
            curr = curr.parent_bone
        return curr

    @property
    def skeleton_bones(self) -> List[Bone]:
        """All Bone instances belonging to this entire skeleton."""
        return self.root_bone.get_all_bones()

    @property
    def leaf_bones(self) -> List[Bone]:
        """
        Recursively find and return all leaf bones in this bone's hierarchy.
        Filters out any non-bone objects.
        """
        return self.get_leaf_bones()

    def get_leaf_bones(self) -> List[Bone]:
        """
        Recursively find and return all leaf bones under this bone (inclusive).
        A leaf bone is a Bone with no child bones.
        Non-bone child objects (meshes, groups) are completely filtered out.
        """
        children = self.child_bones
        if not children:
            return [self]
        leaves: List[Bone] = []
        for cb in children:
            leaves.extend(cb.get_leaf_bones())
        return leaves

    def get_all_bones(self) -> List[Bone]:
        """Recursively collect all Bone instances in this sub-hierarchy (inclusive)."""
        bones = [self]
        for cb in self.child_bones:
            bones.extend(cb.get_all_bones())
        return bones

    def get_descendant_bones(self) -> List[Bone]:
        """Recursively collect all descendant Bone instances under this bone (exclusive)."""
        bones: List[Bone] = []
        for cb in self.child_bones:
            bones.extend(cb.get_all_bones())
        return bones

    def belongs_to_skeleton(self, obj: Any) -> bool:
        """
        Check if obj belongs to this bone's skeleton (either as a bone,
        as a dependent object parented under any bone in the skeleton,
        or as a mesh skinned to any bone in the skeleton).
        """
        if obj is None:
            return False
        skeleton = set(self.skeleton_bones)
        curr = obj
        while curr is not None:
            if curr in skeleton:
                return True
            sb = getattr(curr, "_skin_binding", None)
            if sb is not None:
                sb_bones = getattr(sb, "bones", None)
                if sb_bones and any(b in skeleton for b in sb_bones):
                    return True
            curr = getattr(curr, "_parent", None)
        return False

    def add_child_bone(self, bone: Bone, position: Optional[Sequence[float]] = None) -> Bone:
        """Add a child bone, optionally setting its local translation."""
        if position is not None:
            bone.position = np.asarray(position, dtype=np.float32)
        self.add(bone)
        return bone

    @classmethod
    def from_points(
        cls,
        name: str,
        head: Sequence[float],
        tail: Sequence[float],
        radius: float = 2.0,
        roll: float = 0.0,
        hint_up: Sequence[float] = (0.0, 1.0, 0.0),
        parent: Optional[Bone] = None,
        color: Tuple[int, int, int, int] = DEFAULT_BONE_COLOR,
        show_gizmo: bool = True,
        **kwargs: Any,
    ) -> Bone:
        """
        Construct a Bone directly from world-space ``(head, tail)`` coordinates.

        Aligns the bone's local ``+Z`` axis from ``head`` to ``tail`` (with optional
        axial ``roll`` in degrees around ``+Z``). If ``parent`` is supplied, transforms
        the placement into ``parent``-local space and attaches the bone to ``parent``.
        Captures the resulting placement as the bone's rest pose.
        """
        h = np.asarray(head, dtype=np.float64).reshape(3)
        t = np.asarray(tail, dtype=np.float64).reshape(3)
        vec = t - h
        length = max(1e-4, float(np.linalg.norm(vec)))

        R_world = _rotation_matrix_align_z(vec, hint_up=hint_up, roll_deg=roll)
        T_world = np.eye(4, dtype=np.float64)
        T_world[:3, :3] = R_world
        T_world[:3, 3] = h

        if parent is not None:
            parent_M = np.asarray(parent.world_transform_matrix, dtype=np.float64)
            T_local = np.linalg.inv(parent_M) @ T_world
        else:
            T_local = T_world

        bone = cls(
            name=name,
            length=length,
            radius=radius,
            color=color,
            show_gizmo=show_gizmo,
            **kwargs,
        )
        bone.position = T_local[:3, 3].astype(np.float32)
        bone.rotation_euler = np.asarray(
            matrix_to_euler(T_local[:3, :3], order="XYZ", degrees=True),
            dtype=np.float32,
        )
        if parent is not None:
            parent.add(bone)
        bone.capture_rest_pose(recursive=False)
        return bone

    def add_child_bone_world(
        self,
        child: Union[Bone, str],
        head: Sequence[float],
        tail: Sequence[float],
        radius: Optional[float] = None,
        roll: float = 0.0,
        hint_up: Sequence[float] = (0.0, 1.0, 0.0),
        **kwargs: Any,
    ) -> Bone:
        """
        Place and parent a child bone using world-space ``(head, tail)`` coordinates.

        ``child`` may be an existing ``Bone`` instance or a bone name string (which
        creates a new ``Bone`` automatically).
        """
        if isinstance(child, str):
            return Bone.from_points(
                name=child,
                head=head,
                tail=tail,
                radius=float(radius) if radius is not None else max(0.5, float(self.radius) * 0.85),
                roll=roll,
                hint_up=hint_up,
                parent=self,
                **kwargs,
            )

        h = np.asarray(head, dtype=np.float64).reshape(3)
        t = np.asarray(tail, dtype=np.float64).reshape(3)
        vec = t - h
        child.length = max(1e-4, float(np.linalg.norm(vec)))
        if radius is not None:
            child.radius = float(max(1e-4, radius))

        R_world = _rotation_matrix_align_z(vec, hint_up=hint_up, roll_deg=roll)
        T_world = np.eye(4, dtype=np.float64)
        T_world[:3, :3] = R_world
        T_world[:3, 3] = h

        parent_M = np.asarray(self.world_transform_matrix, dtype=np.float64)
        T_local = np.linalg.inv(parent_M) @ T_world

        child.position = T_local[:3, 3].astype(np.float32)
        child.rotation_euler = np.asarray(
            matrix_to_euler(T_local[:3, :3], order="XYZ", degrees=True),
            dtype=np.float32,
        )
        if child not in self.children:
            self.add(child)
        child.capture_rest_pose(recursive=False)
        return child

    @property
    def world_head(self) -> np.ndarray:
        """World-space 3D position [x, y, z] of this bone's head pivot."""
        return np.asarray(self.world_transform_matrix[:3, 3], dtype=np.float32).copy()

    @property
    def world_tail(self) -> np.ndarray:
        """World-space 3D position [x, y, z] of this bone's tail tip (local [0, 0, length])."""
        M = self.world_transform_matrix
        tail_h = np.array([0.0, 0.0, float(self.length), 1.0], dtype=np.float32)
        return np.asarray((M @ tail_h)[:3], dtype=np.float32).copy()

    @property
    def head(self) -> np.ndarray:
        """Alias for ``world_head`` (world-space 3D head joint position)."""
        return self.world_head

    @property
    def tail(self) -> np.ndarray:
        """Alias for ``world_tail`` (world-space 3D tail tip position)."""
        return self.world_tail

    # ---------------- Rest Pose & Relative Pose Offsets ----------------

    def capture_rest_pose(self, recursive: bool = True) -> Bone:
        """Snapshot the current local transform as this bone's canonical rest pose."""
        self.rest_transform = self.transform.copy()
        if recursive:
            for cb in self.child_bones:
                cb.capture_rest_pose(recursive=True)
        return self

    def set_pose_offset(
        self,
        rx: Union[float, Sequence[float]] = 0.0,
        ry: float = 0.0,
        rz: float = 0.0,
        *,
        translation: Optional[Sequence[float]] = None,
        order: str = "XYZ",
    ) -> Bone:
        """
        Apply a relative rotation (in degrees) and optional translation offset on top of
        this bone's captured ``rest_transform`` without mutating the rest pose.

        Accepts either ``bone.set_pose_offset(rx, ry, rz)`` or ``bone.set_pose_offset([rx, ry, rz])``.
        """
        if isinstance(rx, (list, tuple, np.ndarray)):
            arr = np.asarray(rx, dtype=np.float64).reshape(-1)
            if len(arr) != 3:
                raise ValueError(f"Pose rotation offset must have 3 angles, got {len(arr)}")
            ang_x, ang_y, ang_z = float(arr[0]), float(arr[1]), float(arr[2])
        else:
            ang_x, ang_y, ang_z = float(rx), float(ry), float(rz)

        rest_tf = self.rest_transform
        if rest_tf is None:
            self.capture_rest_pose(recursive=False)
            rest_tf = self.rest_transform

        assert rest_tf is not None
        R_rest = np.asarray(rest_tf.rotation_matrix, dtype=np.float64)
        R_off = np.asarray(euler_to_matrix(ang_x, ang_y, ang_z, order=order, degrees=True), dtype=np.float64)
        R_posed = R_rest @ R_off

        pos = np.asarray(rest_tf.position, dtype=np.float64).copy()
        if translation is not None:
            pos = pos + np.asarray(translation, dtype=np.float64).reshape(3)

        new_tf = Transform(
            position=pos.astype(np.float32),
            rotation=matrix_to_euler(R_posed, order="XYZ", degrees=True),
            scale=rest_tf.scale.copy(),
        )
        self.transform = new_tf
        return self

    def reset_pose(self, recursive: bool = True) -> None:
        """Restore this bone (and optionally its descendants and skinned meshes) to rest pose."""
        rest_tf = self.rest_transform
        if rest_tf is not None:
            self.transform = rest_tf.copy()
        self._cached_weight_face_colors = None
        self.invalidate_transform_cache()
        if recursive:
            for child in list(getattr(self, "children", [])):
                if isinstance(child, Bone):
                    child.reset_pose(recursive=True)
                elif hasattr(child, "reset_pose"):
                    child.reset_pose()
            # Also trigger lazy update on any skinned targets bound to this bone hierarchy
            self._notify_skinned_targets()

    def attach_mesh(self, mesh: MeshObject) -> Bone:
        """Parent a geometric MeshObject to this bone."""
        self.add(mesh)
        return self

    # ---------------- Skinning & Barycentric Coordinates ----------------

    def get_barycentric_coordinate(self, point: np.ndarray, world_space: bool = True) -> float:
        """
        Calculate 1D barycentric projection parameter t of a 3D point onto this bone's segment [head, tail].
        t = 0.0 at the bone's head pivot, t = 1.0 at its tail.
        """
        pt = np.asarray(point, dtype=np.float32)
        head = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        tails = self.get_bone_tails_local()
        tail = tails[0] if len(tails) > 0 else np.array([0.0, 0.0, float(self.length)], dtype=np.float32)

        if world_space:
            M = self.world_transform_matrix
            head_w = M[:3, 3]
            tail_w = (M @ np.append(tail, 1.0))[:3]
        else:
            head_w = head
            tail_w = tail

        seg = tail_w - head_w
        seg_len_sq = float(np.dot(seg, seg))
        if seg_len_sq < 1e-8:
            return 0.0
        return float(np.dot(pt - head_w, seg) / seg_len_sq)

    def get_skeleton_barycentric_coordinate(self, point: np.ndarray, world_space: bool = True) -> float:
        """
        Calculate global normalized barycentric coordinate u in [0, 1] of a 3D point
        projected onto the entire skeleton chain containing this bone.
        u = 0.0 at the root bone head, u = 1.0 at the furthest leaf bone tail.
        """
        pt = np.asarray(point, dtype=np.float32)
        skel_bones = self.skeleton_bones
        if not skel_bones:
            return 0.0

        lengths = []
        segments = []
        for b in skel_bones:
            head = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            tails = b.get_bone_tails_local()
            tail = tails[0] if len(tails) > 0 else np.array([0.0, 0.0, float(b.length)], dtype=np.float32)
            if world_space:
                M = b.world_transform_matrix
                h_w = M[:3, 3]
                t_w = (M @ np.append(tail, 1.0))[:3]
            else:
                h_w = head
                t_w = tail
            seg = t_w - h_w
            l = float(np.linalg.norm(seg))
            lengths.append(l)
            segments.append((h_w, t_w))

        total_length = sum(lengths)
        if total_length < 1e-8:
            return 0.0

        cum_lengths = [0.0]
        for l in lengths:
            cum_lengths.append(cum_lengths[-1] + l)

        best_dist = float("inf")
        best_u = 0.0

        for j, (h_w, t_w) in enumerate(segments):
            seg = t_w - h_w
            l_sq = float(np.dot(seg, seg))
            if l_sq < 1e-8:
                t = 0.0
                proj = h_w
            else:
                t = float(np.clip(np.dot(pt - h_w, seg) / l_sq, 0.0, 1.0))
                proj = h_w + t * seg
            dist = float(np.linalg.norm(pt - proj))
            if dist < best_dist:
                best_dist = dist
                best_u = (cum_lengths[j] + t * lengths[j]) / total_length

        return float(np.clip(best_u, 0.0, 1.0))

    def skin(
        self,
        target: MeshObject,
        weight_fn: Optional[Any] = None,
        transform_fn: Optional[Any] = None,
        bones: Optional[Sequence[Bone]] = None,
        weights: Optional[np.ndarray] = None,
        transform_weights: Optional[Sequence[float]] = None,
        bind_matrices: Optional[Sequence[np.ndarray]] = None,
        auto_update: bool = True,
        skin_method: str = "dual_quaternion",
    ) -> Any:
        """
        Skin any MeshObject to this bone or its skeletal hierarchy.

        Args:
            target: MeshObject to skin (standard mesh, CAD solid primitive, or composite group).
            weight_fn: Optional lambda or callable computing per-vertex bone weights.
                       Can take (index, pos, bone), (index, pos, bone, barycentric), kwargs, etc.
            transform_fn: Optional lambda or callable computing transform/rigid skinning weights for the object.
                          Can take (bone), (bone, object_pos), (bone, object_pos, barycentric), etc.
            bones: Optional list of influencing bones. Defaults to self.skeleton_bones.
            weights: Explicit (num_vertices, num_bones) weight matrix.
            transform_weights: Explicit (num_bones,) weight vector for transform skinning.
            bind_matrices: Optional reference bind matrices for each bone.
            auto_update: Whether to evaluate initial skinning deformation immediately.

        Returns:
            SkinBinding instance attached to target.
        """
        from .skinning import SkinBinding

        target_bones = list(bones) if bones is not None else self.skeleton_bones

        binding = SkinBinding(
            bones=target_bones,
            target_mesh=target,
            weights=weights,
            weight_fn=weight_fn,
            transform_weights=transform_weights,
            transform_fn=transform_fn,
            bind_matrices=bind_matrices,
            skin_method=skin_method,
        )
        target.skin_binding = binding
        for b in target_bones:
            if hasattr(b, "_register_skinned_target"):
                b._register_skinned_target(target)
        if auto_update:
            target.update_skin()
        return binding

    # ---------------- Rig Edit Mode & Bilateral Bone Mirroring ----------------

    @property
    def rig_edit_mode(self) -> bool:
        """Whether this bone's skeleton is in Rig Edit Mode (bones editable without deforming bound meshes)."""
        return bool(getattr(self.root_bone, "_rig_edit_mode", False))

    def get_skinned_targets(self) -> List[Any]:
        """Collect all unique MeshObjects bound via SkinBinding to any bone in this skeleton."""
        targets: List[Any] = []
        seen_ids: Set[int] = set()
        for bone in self.root_bone.skeleton_bones:
            for target in getattr(bone, "_skinned_targets", ()):
                if target is not None and id(target) not in seen_ids:
                    seen_ids.add(id(target))
                    targets.append(target)
        return targets

    def set_rig_edit_mode(
        self,
        enabled: bool,
        *,
        apply_bind_pose: bool = True,
        recompute_weights: bool = False,
        capture_current_mesh: bool = True,
    ) -> None:
        """
        Toggle Rig Edit Mode for this bone's entire skeleton.

        - When ``enabled=True``: flushes any pending deformation so each mesh reflects its
          current pose, then pauses all bound ``SkinBinding`` instances so bones can be
          repositioned, rotated, or resized freely without deforming the skinned mesh(es).
        - When ``enabled=False``: optionally recaptures both the current mesh shape (when
          ``capture_current_mesh=True``) and the edited bone transforms as the new canonical
          bind pose (``apply_bind_pose=True``), optionally recomputes vertex weights
          (``recompute_weights=True``), and resumes reactive skinning.
        """
        root = self.root_bone
        targets = root.get_skinned_targets()

        if enabled:
            for target in targets:
                binding = getattr(target, "_skin_binding", None)
                if binding is not None:
                    if not getattr(binding, "paused", False):
                        binding.ensure_updated(target)
                    binding.paused = True
            root._rig_edit_mode = True
        else:
            root._rig_edit_mode = False
            if apply_bind_pose:
                root.capture_rest_pose(recursive=True)
            for target in targets:
                binding = getattr(target, "_skin_binding", None)
                if binding is not None:
                    if apply_bind_pose and hasattr(binding, "rebind_pose"):
                        binding.rebind_pose(
                            recompute_weights=recompute_weights,
                            capture_current_mesh=capture_current_mesh,
                        )
                    binding.paused = False

    def rebind_skinned_targets(
        self,
        recompute_weights: bool = False,
        method: str = "geodesic",
        capture_current_mesh: bool = True,
    ) -> int:
        """
        Recapture current mesh shape and bone transforms as the new bind pose for all skinned meshes
        bound to this skeleton (and optionally recompute skinning weights). Returns number of rebound targets.
        """
        root = self.root_bone
        root.capture_rest_pose(recursive=True)
        count = 0
        for target in root.get_skinned_targets():
            binding = getattr(target, "_skin_binding", None)
            if binding is not None and hasattr(binding, "rebind_pose"):
                binding.rebind_pose(
                    recompute_weights=recompute_weights,
                    method=method,
                    capture_current_mesh=capture_current_mesh,
                )
                count += 1
        return count

    @staticmethod
    def _mirror_bone_name(name: str) -> Optional[str]:
        """Swap lateral L/R marker in a bone name (e.g. 'UpperArm_L' <-> 'UpperArm_R', 'LeftHand' <-> 'RightHand')."""
        import re

        s = str(name or "")
        if not s:
            return None

        # Suffix patterns: _L/_R, .L/.R, -L/-R, ' L'/' R', _Left/_Right, etc.
        suffix_rules = [
            (r"^(.*?)([_\.\-\s])Left$", r"\1\2Right"),
            (r"^(.*?)([_\.\-\s])Right$", r"\1\2Left"),
            (r"^(.*?)([_\.\-\s])left$", r"\1\2right"),
            (r"^(.*?)([_\.\-\s])right$", r"\1\2left"),
            (r"^(.*?)([_\.\-\s])L$", r"\1\2R"),
            (r"^(.*?)([_\.\-\s])R$", r"\1\2L"),
            (r"^(.*?)([_\.\-\s])l$", r"\1\2r"),
            (r"^(.*?)([_\.\-\s])r$", r"\1\2l"),
        ]
        for pat, repl in suffix_rules:
            if re.match(pat, s):
                return re.sub(pat, repl, s)

        # Prefix patterns: Left_/Right_, L_/R_, LeftHand/RightHand
        prefix_rules = [
            (r"^Left([_\.\-\s]?)(.+)$", r"Right\1\2"),
            (r"^Right([_\.\-\s]?)(.+)$", r"Left\1\2"),
            (r"^left([_\.\-\s]?)(.+)$", r"right\1\2"),
            (r"^right([_\.\-\s]?)(.+)$", r"left\1\2"),
            (r"^L([_\.\-\s])(.+)$", r"R\1\2"),
            (r"^R([_\.\-\s])(.+)$", r"L\1\2"),
        ]
        for pat, repl in prefix_rules:
            if re.match(pat, s):
                return re.sub(pat, repl, s)

        return None

    def find_mirror_bone(self) -> Optional[Bone]:
        """Find the opposite-side counterpart Bone in this skeleton (e.g. 'Elbow_L' -> 'Elbow_R')."""
        target_name = self._mirror_bone_name(self.name)
        if not target_name or target_name == self.name:
            return None
        bones = self.root_bone.skeleton_bones
        for b in bones:
            if b is not self and b.name == target_name:
                return b
        target_low = target_name.lower()
        for b in bones:
            if b is not self and b.name.lower() == target_low:
                return b
        return None

    def mirror_to_opposite(
        self,
        axis: int = 0,
        center: float = 0.0,
        recursive: bool = False,
    ) -> List[Bone]:
        """
        Mirror this bone's world position, orientation, length, and radius across the symmetry plane
        ``coord[axis] == center`` onto its opposite-side counterpart bone (e.g. ``_L`` <-> ``_R``).

        Preserves a proper right-handed rotation matrix (``det(R') == +1``) where the bone shaft
        (``+Z``) and dorsal/up vector (``+Y``) reflect across the symmetry plane and ``+X = +Y x +Z``
        so bilateral hinge rotations bend symmetrically.

        When ``recursive=True``, mirrors the entire sub-branch top-down (parent before children).
        Returns the list of opposite ``Bone`` instances that were updated.
        """
        ax = int(axis)
        if ax not in (0, 1, 2):
            raise ValueError(f"Symmetry axis must be 0 (X), 1 (Y), or 2 (Z), got {axis!r}")

        S = np.eye(3, dtype=np.float64)
        S[ax, ax] = -1.0

        sources = self.get_all_bones() if recursive else [self]
        mirrored: List[Bone] = []

        for src in sources:
            opp = src.find_mirror_bone()
            if opp is None or opp is src:
                continue

            M_src = np.asarray(src.world_transform_matrix, dtype=np.float64)
            h_src = M_src[:3, 3].copy()
            R_src = np.asarray(src.world_rotation_matrix, dtype=np.float64)

            # Mirror world head across plane coord[ax] == center
            h_mir = h_src.copy()
            h_mir[ax] = 2.0 * float(center) - h_src[ax]

            # Mirror +Z (bone shaft) and +Y (dorsal/up), reconstruct +X = +Y x +Z for det=+1
            z_mir = S @ R_src[:, 2]
            z_norm = float(np.linalg.norm(z_mir))
            z_mir = z_mir / max(1e-12, z_norm)

            y_mir = S @ R_src[:, 1]
            # Orthonormalize y_mir against z_mir
            y_mir = y_mir - float(np.dot(y_mir, z_mir)) * z_mir
            y_norm = float(np.linalg.norm(y_mir))
            if y_norm < 1e-8:
                ref = np.array([1.0, 0.0, 0.0]) if abs(z_mir[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                y_mir = np.cross(z_mir, ref)
                y_norm = float(np.linalg.norm(y_mir))
            y_mir = y_mir / max(1e-12, y_norm)
            x_mir = np.cross(y_mir, z_mir)
            x_mir = x_mir / max(1e-12, float(np.linalg.norm(x_mir)))

            R_mir = np.column_stack([x_mir, y_mir, z_mir])

            T_world_mir = np.eye(4, dtype=np.float64)
            T_world_mir[:3, :3] = R_mir
            T_world_mir[:3, 3] = h_mir

            opp_parent = getattr(opp, "_parent", None)
            if opp_parent is not None and hasattr(opp_parent, "world_transform_matrix"):
                parent_M = np.asarray(opp_parent.world_transform_matrix, dtype=np.float64)
                try:
                    T_local = np.linalg.inv(parent_M) @ T_world_mir
                except np.linalg.LinAlgError:
                    T_local = T_world_mir
            else:
                T_local = T_world_mir

            opp.length = float(src.length)
            opp.radius = float(src.radius)
            opp.transform = Transform(
                position=T_local[:3, 3].astype(np.float32),
                rotation=T_local[:3, :3].astype(np.float32),
                scale=src.scale.copy(),
            )
            mirrored.append(opp)

        return mirrored

    # ---------------- Automatic Reactive Skinning on Bone Movement ----------------

    def _register_skinned_target(self, target: Any) -> None:
        """Register a MeshObject whose skinning deformation depends on this bone."""
        if not hasattr(self, "_skinned_targets"):
            self._skinned_targets = weakref.WeakSet()
        self._skinned_targets.add(target)

    def _unregister_skinned_target(self, target: Any) -> None:
        """Unregister a previously skinned MeshObject."""
        if hasattr(self, "_skinned_targets"):
            self._skinned_targets.discard(target)

    def _notify_skinned_targets(self) -> None:
        """
        Mark all skinned targets bound to this bone or any of its descendant bones
        as needing a skinning update upon next access.
        """
        if self.rig_edit_mode:
            return
        targets = set()
        for bone in self.get_all_bones():
            if hasattr(bone, "_skinned_targets"):
                for target in bone._skinned_targets:
                    targets.add(target)
        for target in targets:
            binding = getattr(target, "_skin_binding", None)
            if binding is not None:
                if not getattr(binding, "paused", False):
                    binding.mark_dirty()
            elif hasattr(target, "update_skin"):
                # If target has a custom update_skin without standard SkinBinding
                target.update_skin()

    def invalidate_transform_cache(self) -> None:
        """Invalidate spatial transform caches and automatically update all skinned targets."""
        super().invalidate_transform_cache()
        self._notify_skinned_targets()

    # ---------------- Geometry & SDF Isolation Overrides ----------------
    # A Bone's own visual gizmo must NEVER leak into parent vertices, faces,
    # or signed distance field queries. It only passes downstream mesh children.

    def get_vertices(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Collect and transform vertices only from attached non-bone children.
        The Bone's visual gizmo geometry is completely excluded.
        """
        if not getattr(self, "visible", True):
            return np.empty((0, 3), dtype=np.float32)

        M = self.get_child_transform(parent_transform)
        child_verts = []
        for child in self.children:
            if child is None or not getattr(child, "visible", True):
                continue
            cv = child.get_vertices(M)
            if cv is not None and len(cv) > 0:
                child_verts.append(cv)

        if not child_verts:
            return np.empty((0, 3), dtype=np.float32)
        return np.vstack(child_verts)

    def get_normals(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        """Collect normals only from attached non-bone children."""
        if not getattr(self, "visible", True):
            return np.empty((0, 3), dtype=np.float32)

        M = self.get_child_transform(parent_transform)
        child_norms = []
        for child in self.children:
            if child is None or not getattr(child, "visible", True):
                continue
            cn = child.get_normals(M)
            if cn is not None and len(cn) > 0:
                child_norms.append(cn)

        if not child_norms:
            return np.empty((0, 3), dtype=np.float32)
        return np.vstack(child_norms)

    def get_vertex_normals(self, parent_transform: Optional[np.ndarray] = None) -> np.ndarray:
        """Collect vertex normals only from attached non-bone children."""
        if not getattr(self, "visible", True):
            return np.empty((0, 3), dtype=np.float32)

        M = self.get_child_transform(parent_transform)
        child_vnorms = []
        for child in self.children:
            if child is None or not getattr(child, "visible", True):
                continue
            cvn = child.get_vertex_normals(M)
            if cvn is not None and len(cvn) > 0:
                child_vnorms.append(cvn)

        if not child_vnorms:
            return np.empty((0, 3), dtype=np.float32)
        return np.vstack(child_vnorms)

    def get_faces(self, offset: int = 0) -> np.ndarray:
        """Merge triangular faces only from attached non-bone children."""
        if not getattr(self, "visible", True):
            return np.empty((0, 3), dtype=np.int32)

        all_faces = []
        curr_offset = offset
        for child in self.children:
            if child is None or not getattr(child, "visible", True):
                continue
            cf = child.get_faces(curr_offset)
            if cf is not None and len(cf) > 0:
                all_faces.append(cf)
            curr_offset += getattr(child, "vertex_count", 0)

        if not all_faces:
            return np.empty((0, 3), dtype=np.int32)
        return np.vstack(all_faces)

    @property
    def vertex_count(self) -> int:
        """Aggregated vertex count of attached non-bone children."""
        if not getattr(self, "visible", True):
            return 0
        return sum(child.vertex_count for child in self.children if child and getattr(child, "visible", True))

    @property
    def face_count(self) -> int:
        """Aggregated face count of attached non-bone children."""
        if not getattr(self, "visible", True):
            return 0
        return sum(child.face_count for child in self.children if child and getattr(child, "visible", True))

    @property
    def face_colors(self) -> np.ndarray:
        """Collect face colors only from attached non-bone children."""
        if not getattr(self, "visible", True):
            return np.empty((0, 4), dtype=np.uint8)
        child_cols = []
        for child in self.children:
            if child is None or not getattr(child, "visible", True):
                continue
            fc = getattr(child, "face_colors", None)
            if fc is not None and len(fc) > 0:
                child_cols.append(fc)
        if not child_cols:
            return np.empty((0, 4), dtype=np.uint8)
        return np.vstack(child_cols)

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]:
        """
        Signed distance queries on a Bone ONLY evaluate attached mesh children.
        The Bone's own gizmo representation never participates in SDF or CSG booleans.
        """
        p_arr = np.asarray(point, dtype=np.float32)
        active_children = [c for c in self.children if getattr(c, "vertex_count", 0) > 0]
        if not active_children:
            if p_arr.ndim == 1:
                return float("inf")
            return np.full(p_arr.shape[0], float("inf"), dtype=np.float32)

        child_dists = [c.signed_distance(point) for c in active_children]
        if p_arr.ndim == 1:
            return float(min(child_dists))
        return np.minimum.reduce(child_dists)

    @property
    def bounding_box(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute bone bounding box in world space, encapsulating its diamond gizmo
        and any attached non-bone children.
        """
        all_verts = []
        try:
            gizmo_mesh = self.get_gizmo_mesh(world_space=True)
            if len(gizmo_mesh.vertices) > 0:
                all_verts.append(gizmo_mesh.vertices)
        except Exception:
            pass

        try:
            child_verts = self.get_vertices()
            if len(child_verts) > 0:
                all_verts.append(child_verts)
        except Exception:
            pass

        if not all_verts:
            zeros = np.zeros(3, dtype=np.float32)
            return zeros, zeros, zeros

        combined = np.vstack(all_verts)
        min_xyz = np.min(combined, axis=0)
        max_xyz = np.max(combined, axis=0)
        size_xyz = max_xyz - min_xyz
        return min_xyz, max_xyz, size_xyz

    @property
    def centroid(self) -> np.ndarray:
        """Centroid of the bone in world space."""
        min_p, max_p, _ = self.bounding_box
        return ((min_p + max_p) / 2.0).astype(np.float32)

    @property
    def head_world_position(self) -> np.ndarray:
        """Head (origin) of the bone in world coordinates."""
        return self.world_position

    # ---------------- Maya-Style Bone Gizmo Geometry ----------------

    def get_bone_tails_local(self) -> List[np.ndarray]:
        """
        Compute local tail positions for this bone.
        If child bones exist, returns their local positions.
        If this is a leaf bone, returns a default tail along local +Z axis.
        """
        c_bones = self.child_bones
        if c_bones:
            tails = []
            for cb in c_bones:
                pos = np.asarray(cb.position, dtype=np.float32)
                if np.linalg.norm(pos) < 1e-4:
                    pos = np.array([0.0, 0.0, float(self.length)], dtype=np.float32)
                tails.append(pos)
            return tails
        return [np.array([0.0, 0.0, float(self.length)], dtype=np.float32)]

    @staticmethod
    def _compute_diamond_vertices(
        head: np.ndarray, tail: np.ndarray, radius: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the 4 mid-cross-section vertices of a Maya-style octahedral bone.
        Returns: (M_pos, M0, M1, M2, M3)
        """
        v = tail - head
        dist = float(np.linalg.norm(v))
        if dist < 1e-4:
            v = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            dist = 1.0

        w = v / dist
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(w, up))) > 0.85:
            up = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        u = np.cross(w, up)
        u_norm = np.linalg.norm(u)
        u = u / (u_norm if u_norm > 1e-6 else 1.0)
        v_ax = np.cross(w, u)
        v_ax_norm = np.linalg.norm(v_ax)
        v_ax = v_ax / (v_ax_norm if v_ax_norm > 1e-6 else 1.0)

        # Widest point of diamond is located at 20% along the length from head
        m_pos = head + 0.2 * v
        r = float(radius)

        m0 = m_pos + r * u
        m1 = m_pos + r * v_ax
        m2 = m_pos - r * u
        m3 = m_pos - r * v_ax

        return m_pos, m0, m1, m2, m3

    def get_wireframe_segments(self, world_space: bool = True) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate 3D line segments representing the Maya-style bone diamond and joint pivot.
        Returns: List of (point_start, point_end) arrays of shape (3,).
        """
        segments: List[Tuple[np.ndarray, np.ndarray]] = []
        head = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        tails = self.get_bone_tails_local()

        for tail in tails:
            length = float(np.linalg.norm(tail - head))
            r = min(float(self.radius), max(0.5, length * 0.2))
            _, m0, m1, m2, m3 = self._compute_diamond_vertices(head, tail, r)

            # 4 Edges from Head to Mid-Diamond
            segments.append((head, m0))
            segments.append((head, m1))
            segments.append((head, m2))
            segments.append((head, m3))

            # 4 Ring Edges around Mid-Diamond
            segments.append((m0, m1))
            segments.append((m1, m2))
            segments.append((m2, m3))
            segments.append((m3, m0))

            # 4 Edges from Mid-Diamond to Tail
            segments.append((m0, tail))
            segments.append((m1, tail))
            segments.append((m2, tail))
            segments.append((m3, tail))

        if world_space:
            M = self.world_transform_matrix
            world_segs = []
            for p0, p1 in segments:
                p0_w = (M @ np.append(p0, 1.0))[:3].astype(np.float32)
                p1_w = (M @ np.append(p1, 1.0))[:3].astype(np.float32)
                world_segs.append((p0_w, p1_w))
            return world_segs

        return segments

    def get_skeleton_wireframe_segments(self, world_space: bool = True) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generate world-space line segments for all bones in the entire skeleton."""
        all_segs: List[Tuple[np.ndarray, np.ndarray]] = []
        for bone in self.root_bone.skeleton_bones:
            all_segs.extend(bone.get_wireframe_segments(world_space=world_space))
        return all_segs

    def get_gizmo_mesh(self, world_space: bool = False) -> MeshObject:
        """
        Generate a concrete 3D MeshObject representing this bone's Maya-style octahedron.
        Useful for mesh inspection, headless validation, or exporting visual skeleton models.
        """
        verts_list: List[np.ndarray] = []
        faces_list: List[np.ndarray] = []
        v_offset = 0

        head = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        tails = self.get_bone_tails_local()

        for tail in tails:
            length = float(np.linalg.norm(tail - head))
            r = min(float(self.radius), max(0.5, length * 0.2))
            _, m0, m1, m2, m3 = self._compute_diamond_vertices(head, tail, r)

            # Vertices: 0: Head, 1: M0, 2: M1, 3: M2, 4: M3, 5: Tail
            b_verts = np.array([head, m0, m1, m2, m3, tail], dtype=np.float32)
            # 8 Triangular Faces
            b_faces = np.array([
                [0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1],
                [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 1, 4],
            ], dtype=np.int32) + v_offset

            verts_list.append(b_verts)
            faces_list.append(b_faces)
            v_offset += len(b_verts)

        if not verts_list:
            all_v = np.empty((0, 3), dtype=np.float32)
            all_f = np.empty((0, 3), dtype=np.int32)
        else:
            all_v = np.vstack(verts_list)
            all_f = np.vstack(faces_list)

        if world_space:
            M = self.world_transform_matrix
            all_v = (M[:3, :3] @ all_v.T + M[:3, 3:4]).T.astype(np.float32)

        return MeshObject(
            name=f"{self.name}_GizmoMesh",
            vertices=all_v,
            faces=all_f,
            color=self._color,
        )

    def get_skeleton_mesh(self, world_space: bool = True) -> MeshObject:
        """Generate a unified 3D MeshObject representing all bones in this skeleton."""
        verts_list: List[np.ndarray] = []
        faces_list: List[np.ndarray] = []
        v_offset = 0

        for bone in self.root_bone.skeleton_bones:
            b_mesh = bone.get_gizmo_mesh(world_space=world_space)
            if len(b_mesh.vertices) > 0 and len(b_mesh.faces) > 0:
                verts_list.append(b_mesh.vertices)
                faces_list.append(b_mesh.faces + v_offset)
                v_offset += len(b_mesh.vertices)

        if not verts_list:
            all_v = np.empty((0, 3), dtype=np.float32)
            all_f = np.empty((0, 3), dtype=np.int32)
        else:
            all_v = np.vstack(verts_list)
            all_f = np.vstack(faces_list)

        return MeshObject(
            name=f"{self.root_bone.name}_SkeletonMesh",
            vertices=all_v,
            faces=all_f,
            color=self._color,
        )

    # ---------------- 2D/3D Viewport Overlay Rendering (On-Top) ----------------

    def distance_to_point(self, point: Sequence[float]) -> float:
        """
        Compute minimum Euclidean distance in world space from ``point`` to this bone's
        displayed segment(s) connecting ``world_head`` to each bone tail.
        """
        pt = np.asarray(point, dtype=np.float64).reshape(3)
        M = np.asarray(self.world_transform_matrix, dtype=np.float64)
        head_w = M[:3, 3]

        tails_local = self.get_bone_tails_local()
        if not tails_local:
            return float(np.linalg.norm(pt - head_w))

        min_dist = float("inf")
        for tail_local in tails_local:
            tail_h = np.array([float(tail_local[0]), float(tail_local[1]), float(tail_local[2]), 1.0], dtype=np.float64)
            tail_w = (M @ tail_h)[:3]
            seg = tail_w - head_w
            seg_len_sq = float(np.dot(seg, seg))
            if seg_len_sq < 1e-12:
                d = float(np.linalg.norm(pt - head_w))
            else:
                t = float(np.clip(np.dot(pt - head_w, seg) / seg_len_sq, 0.0, 1.0))
                closest = head_w + t * seg
                d = float(np.linalg.norm(pt - closest))
            if d < min_dist:
                min_dist = d
        return min_dist

    def hit_test_screen(
        self,
        screen_pos: Sequence[float],
        camera: Any,
        view_width: float,
        view_height: float,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        joint_radius_px: float = 12.0,
        segment_radius_px: float = 9.0,
    ) -> Optional[Tuple[float, float, bool]]:
        """
        Test whether a 2D viewport pixel position hits this bone's joint pivot or body segment(s).

        Returns:
            ``(camera_depth, screen_distance_px, is_joint_hit)`` if hit, else ``None``.
        """
        if not self.show_gizmo or not getattr(self, "visible", True):
            return None

        px, py = float(screen_pos[0]), float(screen_pos[1])
        p2 = np.array([px, py], dtype=np.float64)

        M = np.asarray(self.world_transform_matrix, dtype=np.float32)
        head_w = M[:3, 3]

        # 1. Check joint sphere hit at head
        head_sc, head_depth, head_valid = camera.project_points(
            head_w.reshape(1, 3),
            view_width=view_width,
            view_height=view_height,
            origin_x=origin_x,
            origin_y=origin_y,
        )
        best_hit: Optional[Tuple[float, float, bool]] = None
        if len(head_valid) > 0 and bool(head_valid[0]):
            d_head = float(np.linalg.norm(p2 - np.asarray(head_sc[0], dtype=np.float64)))
            if d_head <= joint_radius_px:
                best_hit = (float(head_depth[0]), d_head, True)

        # 2. Check bone body segment(s) from head to each tail
        tails_local = self.get_bone_tails_local()
        if tails_local:
            tail_pts = []
            for tl in tails_local:
                th = np.array([float(tl[0]), float(tl[1]), float(tl[2]), 1.0], dtype=np.float32)
                tail_pts.append((M @ th)[:3])
            tails_w = np.asarray(tail_pts, dtype=np.float32)
            tail_sc, tail_depths, tail_valid = camera.project_points(
                tails_w,
                view_width=view_width,
                view_height=view_height,
                origin_x=origin_x,
                origin_y=origin_y,
            )
            if len(head_valid) > 0 and bool(head_valid[0]):
                a = np.asarray(head_sc[0], dtype=np.float64)
                da = float(head_depth[0])
                for i in range(min(len(tails_w), len(tail_valid))):
                    if not bool(tail_valid[i]):
                        continue
                    b = np.asarray(tail_sc[i], dtype=np.float64)
                    db = float(tail_depths[i])
                    ab = b - a
                    ab_len_sq = float(np.dot(ab, ab))
                    if ab_len_sq < 1e-6:
                        t = 0.0
                        proj = a
                    else:
                        t = float(np.clip(np.dot(p2 - a, ab) / ab_len_sq, 0.0, 1.0))
                        proj = a + t * ab
                    d_seg = float(np.linalg.norm(p2 - proj))
                    if d_seg <= segment_radius_px:
                        seg_depth = da + t * (db - da)
                        if best_hit is None:
                            best_hit = (seg_depth, d_seg, False)
                        elif not best_hit[2] and (d_seg < best_hit[1]):
                            best_hit = (seg_depth, d_seg, False)

        return best_hit

    def draw_gizmos(
        self,
        camera: Any,
        view_width: float,
        view_height: float,
        drawlist_tag: str = "viewport_drawlist",
        selected_object: Optional[Any] = None,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        visited: Optional[Set[int]] = None,
        max_distance: Optional[float] = None,
        hovered_bone: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """
        Draw skeletal overlay gizmo for this bone hierarchy.
        Determines whether this bone/skeleton is part of the selected hierarchy,
        rendering the skeleton overlay once per skeleton root.
        """
        if visited is None:
            visited = set()

        root = self.root_bone
        if id(root) not in visited:
            visited.add(id(root))
            if root.show_gizmo:
                if selected_object is None or root.belongs_to_skeleton(selected_object):
                    root.render_skeleton_overlay(
                        camera=camera,
                        view_width=view_width,
                        view_height=view_height,
                        drawlist_tag=drawlist_tag,
                        selected_object=selected_object,
                        origin_x=origin_x,
                        origin_y=origin_y,
                        max_distance=max_distance,
                        hovered_bone=hovered_bone,
                    )

        super().draw_gizmos(
            camera=camera,
            view_width=view_width,
            view_height=view_height,
            drawlist_tag=drawlist_tag,
            selected_object=selected_object,
            origin_x=origin_x,
            origin_y=origin_y,
            visited=visited,
            max_distance=max_distance,
            hovered_bone=hovered_bone,
            **kwargs,
        )


    def render_skeleton_overlay(
        self,
        camera: Any,
        view_width: float,
        view_height: float,
        drawlist_tag: str = "viewport_drawlist",
        selected_object: Optional[Any] = None,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        max_distance: Optional[float] = None,
        hovered_bone: Optional[Any] = None,
    ) -> None:
        """
        Render all bones in the skeleton onto the viewport drawlist.
        Drawn on top of 3D geometry like scratchpad strokes, ensuring high visibility.
        If bone's gizmo is on, renders the whole skeleton if any object belonging
        to the skeleton is selected.

        When ``max_distance`` is positive, bones farther than ``max_distance`` from
        the camera eye are hidden so distant bones do not clutter nearby ones
        (the actively selected bone is always kept visible). Visible bones are
        depth-sorted far-to-near so closer bones draw cleanly on top.
        """
        if not self.show_gizmo:
            return

        # Check if DearPyGui drawlist is available
        if dpg is None:
            return
        try:
            if not dpg.does_item_exist(drawlist_tag):
                return
        except Exception:
            return

        # Condition: render the whole skeleton if any object belonging to the skeleton is selected
        if selected_object is not None and not self.belongs_to_skeleton(selected_object):
            return

        cam_eye_raw = getattr(camera, "eye", getattr(camera, "position", None))
        cam_eye = None
        if cam_eye_raw is not None:
            try:
                cam_eye = np.asarray(cam_eye_raw, dtype=np.float64).reshape(3)
            except Exception:
                cam_eye = None

        cull_dist = float(max_distance) if (max_distance is not None and float(max_distance) > 0.0) else None

        visible_entries: List[Tuple[int, float, Bone]] = []
        for bone in self.root_bone.skeleton_bones:
            if not bone.show_gizmo or not getattr(bone, "visible", True):
                continue

            is_selected = (selected_object is bone)
            is_hovered = (hovered_bone is bone)
            dist = bone.distance_to_point(cam_eye) if cam_eye is not None else 0.0

            if cull_dist is not None and not is_selected and dist > cull_dist:
                continue

            # Sort key: regular (0), hovered (1), selected (2); then far-to-near (-dist)
            priority = 2 if is_selected else (1 if is_hovered else 0)
            visible_entries.append((priority, -dist, bone))

        if cam_eye is not None:
            visible_entries.sort(key=lambda item: (item[0], item[1]))

        # Render each visible bone in back-to-front order (hovered/selected bone on top)
        in_edit_mode = bool(getattr(self.root_bone, "_rig_edit_mode", False))
        edit_bone_col = (255, 175, 65, 255)
        edit_joint_col = (255, 120, 45, 255)
        for _, _, bone in visible_entries:
            is_selected = (selected_object is bone)
            is_hovered = (hovered_bone is bone) and not is_selected
            hover_col = (120, 255, 255, 255)
            base_bone_col = edit_bone_col if in_edit_mode else bone._color
            base_joint_col = edit_joint_col if in_edit_mode else bone.joint_color
            bone_col = bone.selected_color if is_selected else (hover_col if is_hovered else base_bone_col)
            joint_col = bone.selected_color if is_selected else (hover_col if is_hovered else base_joint_col)
            line_thickness = 3.0 if is_selected else (2.6 if is_hovered else 2.0)

            # 1. Project joint pivot (head)
            head_w = bone.world_position.reshape(1, 3)
            head_screen, _, head_valid = camera.project_points(
                head_w, view_width=view_width, view_height=view_height, origin_x=origin_x, origin_y=origin_y
            )

            # 2. Project wireframe segments
            segs = bone.get_wireframe_segments(world_space=True)
            if segs:
                pts_start = np.array([s[0] for s in segs], dtype=np.float32)
                pts_end = np.array([s[1] for s in segs], dtype=np.float32)

                s_screen, _, s_valid = camera.project_points(
                    pts_start, view_width=view_width, view_height=view_height, origin_x=origin_x, origin_y=origin_y
                )
                e_screen, _, e_valid = camera.project_points(
                    pts_end, view_width=view_width, view_height=view_height, origin_x=origin_x, origin_y=origin_y
                )

                count = min(len(segs), len(s_valid), len(e_valid))
                for i in range(count):
                    if s_valid[i] and e_valid[i]:
                        p0 = (float(s_screen[i][0]), float(s_screen[i][1]))
                        p1 = (float(e_screen[i][0]), float(e_screen[i][1]))

                        # Drop-shadow / contrast line (rendered first)
                        dpg.draw_line(
                            (p0[0] + 1.0, p0[1] + 1.0),
                            (p1[0] + 1.0, p1[1] + 1.0),
                            color=DEFAULT_SHADOW_COLOR,
                            thickness=line_thickness + 2.0,
                            parent=drawlist_tag,
                        )

                        # Primary Maya bone diamond line
                        dpg.draw_line(
                            p0,
                            p1,
                            color=bone_col,
                            thickness=line_thickness,
                            parent=drawlist_tag,
                        )

            # 3. Draw joint pivot sphere on top
            if head_valid[0]:
                hp = (float(head_screen[0][0]), float(head_screen[0][1]))
                jr = 5.0 if is_selected else 4.0
                # Dark joint border
                dpg.draw_circle(
                    hp, radius=jr + 1.5, color=DEFAULT_SHADOW_COLOR, fill=DEFAULT_SHADOW_COLOR, parent=drawlist_tag
                )
                # Colored joint sphere
                dpg.draw_circle(
                    hp, radius=jr, color=(255, 255, 255, 255), fill=joint_col, parent=drawlist_tag
                )


__all__ = [
    "Bone",
    "DEFAULT_BONE_COLOR",
    "DEFAULT_SELECTED_BONE_COLOR",
    "DEFAULT_JOINT_COLOR",
]
