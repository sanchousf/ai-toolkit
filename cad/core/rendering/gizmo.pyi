import numpy as np
from ..common.constants import GEOMETRIC_TOLERANCE as GEOMETRIC_TOLERANCE
from ..geometry.object import MeshObject as MeshObject
from ..geometry.transform import axis_angle_to_matrix as axis_angle_to_matrix, euler_to_matrix as euler_to_matrix, quat_to_matrix as quat_to_matrix
from .camera import FlyingCamera as FlyingCamera
from _typeshed import Incomplete
from enum import Enum
from typing import Any

class GizmoMode(str, Enum):
    TRANSLATE = 'translate'
    ROTATE = 'rotate'
    SCALE = 'scale'
    NONE = 'none'
    @classmethod
    def from_str(cls, val: str) -> GizmoMode: ...

class GizmoSpace(str, Enum):
    WORLD = 'world'
    LOCAL = 'local'

class TransformGizmo:
    mode: GizmoMode
    space: GizmoSpace
    size_px: float
    enabled: bool
    hover_handle: str | None
    active_handle: str | None
    is_dragging: bool
    drag_start_screen: tuple[float, float] | None
    initial_obj_pos: np.ndarray | None
    initial_obj_rot: np.ndarray | None
    initial_obj_scale: np.ndarray | None
    initial_axes: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    initial_view_plane_normal: np.ndarray | None
    initial_screen_axes: tuple[np.ndarray, np.ndarray] | None
    initial_hit_point: np.ndarray | None
    initial_angle: float
    snap_enabled: bool
    snap_step_translate: float
    snap_step_rotate: float
    snap_step_scale: float
    color_x: Incomplete
    color_y: Incomplete
    color_z: Incomplete
    color_center: Incomplete
    color_hover: Incomplete
    color_active: Incomplete
    def __init__(self, mode: GizmoMode | str = ..., space: GizmoSpace | str = ..., size_px: float = 85.0) -> None: ...
    @property
    def snap_step_rotate_deg(self) -> float: ...
    @snap_step_rotate_deg.setter
    def snap_step_rotate_deg(self, val: float) -> None: ...
    def get_target_world_position(self, target: MeshObject | None) -> np.ndarray: ...
    def get_axes(self, target: MeshObject | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
    def compute_world_scale(self, center: np.ndarray, camera: FlyingCamera, view_width: float, view_height: float, origin_x: float = 0.0, origin_y: float = 0.0) -> float: ...
    def hit_test(self, screen_pos: tuple[float, float], target: MeshObject, camera: FlyingCamera, view_width: float, view_height: float, origin_x: float = 0.0, origin_y: float = 0.0, threshold_px: float = 12.0) -> str | None: ...
    initial_world_pos: Incomplete
    def on_mouse_down(self, screen_pos: tuple[float, float], target: MeshObject, camera: FlyingCamera, view_width: float, view_height: float, origin_x: float = 0.0, origin_y: float = 0.0) -> bool: ...
    def on_mouse_drag(self, screen_pos: tuple[float, float], target: MeshObject, camera: FlyingCamera, view_width: float, view_height: float, origin_x: float = 0.0, origin_y: float = 0.0) -> dict[str, Any] | None: ...
    def on_mouse_up(self) -> None: ...
    def render(self, target: MeshObject | None, camera: FlyingCamera, view_width: float, view_height: float, drawlist_tag: str, origin_x: float = 0.0, origin_y: float = 0.0) -> None: ...
