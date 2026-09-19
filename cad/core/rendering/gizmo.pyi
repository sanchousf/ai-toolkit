from __future__ import annotations
from enum import Enum
from typing import Any, Optional, Sequence, Tuple, Union
import numpy as np
from .camera import FlyingCamera
from ..geometry.object import MeshObject

class GizmoMode(str, Enum):
    TRANSLATE: str
    ROTATE: str
    SCALE: str
    NONE: str
    @classmethod
    def from_str(cls, val: str) -> GizmoMode: ...

class GizmoSpace(str, Enum):
    WORLD: str
    LOCAL: str

class TransformGizmo:
    mode: GizmoMode
    space: GizmoSpace
    snapping_enabled: bool
    snap_translation: float
    snap_rotation_deg: float
    snap_scale: float
    def __init__(
        self,
        mode: Union[GizmoMode, str] = ...,
        space: Union[GizmoSpace, str] = ...,
        snapping_enabled: bool = ...,
        snap_translation: float = ...,
        snap_rotation_deg: float = ...,
        snap_scale: float = ...,
    ) -> None: ...
    def set_target(self, obj: Optional[MeshObject]) -> None: ...
    def handle_mouse_down(self, mouse_x: float, mouse_y: float, camera: FlyingCamera, width: int, height: int) -> bool: ...
    def handle_mouse_drag(self, mouse_x: float, mouse_y: float, camera: FlyingCamera, width: int, height: int) -> bool: ...
    def handle_mouse_up(self) -> None: ...
    def render(self, draw_list: Any, camera: FlyingCamera, width: int, height: int) -> None: ...

__all__ = ["GizmoMode", "GizmoSpace", "TransformGizmo"]

