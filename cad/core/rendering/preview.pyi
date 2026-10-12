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
    supersample: int
    speed_coef: float
    pan_speed_coef: Optional[float]
    orbit_selected_object: bool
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

