from __future__ import annotations
from enum import Enum
from typing import Any, Optional, Sequence, Tuple, Union
import numpy as np
from .camera import FlyingCamera

class GridPlane(str, Enum):
    XY: str
    XZ: str
    YZ: str
    @classmethod
    def from_str(cls, val: str) -> GridPlane: ...

class ViewportGrid:
    plane: GridPlane
    grid_size: float
    primary_spacing: float
    sub_spacing: float
    elevation: float
    visible: bool
    snapping_enabled: bool
    snap_step: float
    def __init__(
        self,
        plane: Union[GridPlane, str] = ...,
        grid_size: float = ...,
        primary_spacing: float = ...,
        sub_spacing: float = ...,
        elevation: float = ...,
        visible: bool = ...,
        snapping_enabled: bool = ...,
        snap_step: float = ...,
    ) -> None: ...
    def snap_point(self, point: Union[Sequence[float], np.ndarray]) -> np.ndarray: ...
    def render(self, draw_list: Any, camera: FlyingCamera, width: int, height: int) -> None: ...

__all__ = ["GridPlane", "ViewportGrid"]

