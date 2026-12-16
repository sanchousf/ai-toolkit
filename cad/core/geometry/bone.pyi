from __future__ import annotations
from typing import Optional, List, Tuple, Union, Sequence, Set, Any
import numpy as np

from .object import MeshObject
from .object_group import ObjectGroup

DEFAULT_BONE_COLOR: Tuple[int, int, int, int]
DEFAULT_SELECTED_BONE_COLOR: Tuple[int, int, int, int]
DEFAULT_JOINT_COLOR: Tuple[int, int, int, int]

class Bone(ObjectGroup):
    length: float
    radius: float
    selected_color: Tuple[int, int, int, int]
    joint_color: Tuple[int, int, int, int]

    def __init__(
        self,
        name: str = ...,
        length: float = ...,
        radius: float = ...,
        color: Tuple[int, int, int, int] = ...,
        selected_color: Tuple[int, int, int, int] = ...,
        joint_color: Tuple[int, int, int, int] = ...,
        show_gizmo: bool = ...,
        objects: Optional[List[MeshObject]] = ...,
        user_data: Any = ...,
        visible: bool = ...,
    ) -> None: ...

    @property
    def show_gizmo(self) -> bool: ...
    @show_gizmo.setter
    def show_gizmo(self, val: bool) -> None: ...

    @property
    def gizmo_visible(self) -> bool: ...
    @gizmo_visible.setter
    def gizmo_visible(self, val: bool) -> None: ...

    @property
    def child_bones(self) -> List[Bone]: ...

    @property
    def child_meshes(self) -> List[MeshObject]: ...

    @property
    def is_leaf(self) -> bool: ...

    @property
    def parent_bone(self) -> Optional[Bone]: ...

    @property
    def root_bone(self) -> Bone: ...

    @property
    def skeleton_bones(self) -> List[Bone]: ...

    @property
    def leaf_bones(self) -> List[Bone]: ...

    def get_leaf_bones(self) -> List[Bone]: ...
    def get_all_bones(self) -> List[Bone]: ...
    def get_descendant_bones(self) -> List[Bone]: ...
    def belongs_to_skeleton(self, obj: Any) -> bool: ...

    def add_child_bone(self, bone: Bone, position: Optional[Sequence[float]] = ...) -> Bone: ...
    @classmethod
    def from_points(
        cls,
        name: str,
        head: Sequence[float],
        tail: Sequence[float],
        radius: float = ...,
        roll: float = ...,
        hint_up: Sequence[float] = ...,
        parent: Optional[Bone] = ...,
        color: Tuple[int, int, int, int] = ...,
        show_gizmo: bool = ...,
        bend_axis: Optional[Sequence[float]] = ...,
        bend_direction: Optional[Sequence[float]] = ...,
        **kwargs: Any,
    ) -> Bone: ...
    def add_child_bone_world(
        self,
        child: Union[Bone, str],
        head: Sequence[float],
        tail: Sequence[float],
        radius: Optional[float] = ...,
        roll: float = ...,
        hint_up: Sequence[float] = ...,
        bend_axis: Optional[Sequence[float]] = ...,
        bend_direction: Optional[Sequence[float]] = ...,
        **kwargs: Any,
    ) -> Bone: ...
    @property
    def world_head(self) -> np.ndarray: ...
    @property
    def world_tail(self) -> np.ndarray: ...
    def capture_rest_pose(self, recursive: bool = ...) -> Bone: ...
    def set_pose_offset(
        self,
        rx: Union[float, Sequence[float]] = ...,
        ry: float = ...,
        rz: float = ...,
        *,
        translation: Optional[Sequence[float]] = ...,
        order: str = ...,
    ) -> Bone: ...
    def reset_pose(self, recursive: bool = ...) -> None: ...
    def attach_mesh(self, mesh: MeshObject) -> Bone: ...

    def get_barycentric_coordinate(self, point: np.ndarray, world_space: bool = ...) -> float: ...
    def get_skeleton_barycentric_coordinate(self, point: np.ndarray, world_space: bool = ...) -> float: ...

    def skin(
        self,
        target: MeshObject,
        weight_fn: Optional[Any] = ...,
        transform_fn: Optional[Any] = ...,
        bones: Optional[Sequence[Bone]] = ...,
        weights: Optional[np.ndarray] = ...,
        transform_weights: Optional[Sequence[float]] = ...,
        bind_matrices: Optional[Sequence[np.ndarray]] = ...,
        auto_update: bool = ...,
        skin_method: str = ...,
    ) -> Any: ...

    def _register_skinned_target(self, target: Any) -> None: ...
    def _unregister_skinned_target(self, target: Any) -> None: ...
    def _notify_skinned_targets(self) -> None: ...
    def invalidate_transform_cache(self) -> None: ...

    def get_vertices(self, parent_transform: Optional[np.ndarray] = ...) -> np.ndarray: ...
    def get_normals(self, parent_transform: Optional[np.ndarray] = ...) -> np.ndarray: ...
    def get_vertex_normals(self, parent_transform: Optional[np.ndarray] = ...) -> np.ndarray: ...
    def get_faces(self, offset: int = ...) -> np.ndarray: ...

    @property
    def vertex_count(self) -> int: ...
    @property
    def face_count(self) -> int: ...
    @property
    def face_colors(self) -> np.ndarray: ...

    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]: ...

    @property
    def bounding_box(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]: ...

    @property
    def centroid(self) -> np.ndarray: ...

    @property
    def head_world_position(self) -> np.ndarray: ...

    def get_bone_tails_local(self) -> List[np.ndarray]: ...
    def get_wireframe_segments(self, world_space: bool = ...) -> List[Tuple[np.ndarray, np.ndarray]]: ...
    def get_skeleton_wireframe_segments(self, world_space: bool = ...) -> List[Tuple[np.ndarray, np.ndarray]]: ...
    def get_gizmo_mesh(self, world_space: bool = ...) -> MeshObject: ...
    def get_skeleton_mesh(self, world_space: bool = ...) -> MeshObject: ...

    @property
    def head(self) -> np.ndarray: ...

    @property
    def tail(self) -> np.ndarray: ...

    @property
    def rig_edit_mode(self) -> bool: ...
    def get_skinned_targets(self) -> List[Any]: ...
    def set_rig_edit_mode(
        self,
        enabled: bool,
        *,
        apply_bind_pose: bool = ...,
        recompute_weights: bool = ...,
        capture_current_mesh: bool = ...,
    ) -> None: ...
    def rebind_skinned_targets(
        self,
        recompute_weights: bool = ...,
        method: str = ...,
        capture_current_mesh: bool = ...,
    ) -> int: ...
    def find_mirror_bone(self) -> Optional[Bone]: ...
    def mirror_to_opposite(
        self,
        axis: int = ...,
        center: float = ...,
        recursive: bool = ...,
    ) -> List[Bone]: ...
    def align_roll_to_axis(
        self,
        target_axis: Sequence[float],
        *,
        local_axis: str = ...,
        preserve_children: bool = ...,
        update_rest_pose: bool = ...,
    ) -> float: ...
    @staticmethod
    def orient_chain_hinges(
        bones: Sequence[Bone],
        *,
        bend_axis: Optional[Sequence[float]] = ...,
        dorsal_normal: Optional[Sequence[float]] = ...,
        palm_normal: Optional[Sequence[float]] = ...,
        bend_direction: Optional[Sequence[float]] = ...,
        update_rest_pose: bool = ...,
    ) -> dict[str, float]: ...
    @staticmethod
    def orient_hand_digits(
        hand_bone: Bone,
        *,
        palm_normal: Optional[Sequence[float]] = ...,
        dorsal_normal: Optional[Sequence[float]] = ...,
        bend_direction: Optional[Sequence[float]] = ...,
        include_thumb: bool = ...,
        thumb_curl_direction: Optional[Sequence[float]] = ...,
        update_rest_pose: bool = ...,
    ) -> dict[str, float]: ...

    def distance_to_point(self, point: Sequence[float]) -> float: ...

    def hit_test_screen(
        self,
        screen_pos: Sequence[float],
        camera: Any,
        view_width: float,
        view_height: float,
        origin_x: float = ...,
        origin_y: float = ...,
        joint_radius_px: float = ...,
        segment_radius_px: float = ...,
    ) -> Optional[Tuple[float, float, bool]]: ...

    def draw_gizmos(
        self,
        camera: Any,
        view_width: float,
        view_height: float,
        drawlist_tag: str = ...,
        selected_object: Optional[Any] = ...,
        origin_x: float = ...,
        origin_y: float = ...,
        visited: Optional[Set[int]] = ...,
        max_distance: Optional[float] = ...,
        hovered_bone: Optional[Any] = ...,
        show_axes: bool = ...,
        **kwargs: Any,
    ) -> None: ...

    def render_skeleton_overlay(
        self,
        camera: Any,
        view_width: float,
        view_height: float,
        drawlist_tag: str = ...,
        selected_object: Optional[Any] = ...,
        origin_x: float = ...,
        origin_y: float = ...,
        max_distance: Optional[float] = ...,
        hovered_bone: Optional[Any] = ...,
        show_axes: bool = ...,
    ) -> None: ...

