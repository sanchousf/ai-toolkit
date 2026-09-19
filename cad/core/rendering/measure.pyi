from __future__ import annotations
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple
import numpy as np
from .camera import FlyingCamera
from ..geometry.object import MeshObject

@dataclass
class Measurement:
    p1: np.ndarray
    p2: np.ndarray
    color: Tuple[int, int, int, int] = ...
    @property
    def distance(self) -> float: ...
    @property
    def distance_mm(self) -> float: ...
    @property
    def delta_xyz(self) -> Tuple[float, float, float]: ...
    @property
    def midpoint(self) -> np.ndarray: ...

class MeasurementTool:
    active: bool
    measurements: List[Measurement]
    snap_to_vertices: bool
    def __init__(self, snap_to_vertices: bool = ...) -> None: ...
    def clear(self) -> None: ...
    def handle_click(
        self,
        screen_x: float,
        screen_y: float,
        camera: FlyingCamera,
        root_object: Optional[MeshObject],
        width: int,
        height: int,
    ) -> Optional[Measurement]: ...
    def render(self, draw_list: Any, camera: FlyingCamera, width: int, height: int) -> None: ...

__all__ = ["Measurement", "MeasurementTool"]

