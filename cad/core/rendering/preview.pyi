from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from .camera import FlyingCamera
from ..geometry.object import MeshObject

def get_object_name(obj: Any) -> str: ...
def find_object_parent_transform(
    root: MeshObject,
    target: MeshObject,
    parent_transform: Optional[np.ndarray] = ...,
) -> Optional[np.ndarray]: ...

class PreviewRenderer:
    camera: FlyingCamera
    width: int
    height: int
    render_mode: str
    show_bbox: bool
    show_axes: bool
    selection_highlight_mode: str
    show_selection_badge: bool
    show_bone_axes: bool
    @property
    def show_selection_aabb(self) -> bool: ...
    @show_selection_aabb.setter
    def show_selection_aabb(self, enabled: bool) -> None: ...
    supersample: int
    speed_coef: float
    pan_speed_coef: Optional[float]
    orbit_selected_object: bool
    clip_plane_enabled: bool
    clip_plane_axis: str
    clip_plane_offset: float
    clip_plane_relative_offset: float
    clip_plane_flip: bool
    clip_plane_normal: Optional[np.ndarray]
    clip_plane_cap: bool
    clip_plane_live_camera: bool
    clip_plane_fixed_camera: bool
    def __init__(
        self,
        width: int = ...,
        height: int = ...,
        camera: Optional[FlyingCamera] = ...,
        use_opengl: Optional[bool] = ...,
    ) -> None: ...
    def get_selected_object_center(self) -> Optional[np.ndarray]: ...
    def set_orbit_selected_object(self, enabled: bool) -> None: ...
    def sync_camera_target_to_selection(self) -> bool: ...
    def set_clip_plane(
        self,
        axis: Any = ...,
        offset: float = ...,
        flip: bool = ...,
        enabled: bool = ...,
        cap: bool = ...,
    ) -> None: ...
    def clear_clip_plane(self) -> None: ...
    def update_live_camera_clip_plane(self) -> None: ...
    def set_model(self, model: Optional[MeshObject]) -> None: ...
    def mark_dirty(self, reload_geometry: bool = ...) -> None: ...
    def resize(self, width: int, height: int) -> None: ...
    def render(self) -> np.ndarray: ...
    def cleanup(self) -> None: ...
    def pick_at_screen(
        self,
        screen_x: float,
        screen_y: float,
        origin_x: float = ...,
        origin_y: float = ...,
    ) -> Tuple[Optional[MeshObject], Optional[np.ndarray], float]: ...

__all__ = ["PreviewRenderer", "find_object_parent_transform"]

