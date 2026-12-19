from typing import Any, Optional, List, Tuple, Union, Sequence
import numpy as np
from ..geometry.object import MeshObject
from ..geometry.enums import OriginMode

class Sketch2D:
    plane: str
    def __init__(self, plane: str = "XY") -> None: ...
    def line_to(self, x: float, y: float) -> Sketch2D: ...
    def move_to(self, x: float, y: float) -> Sketch2D: ...
    def close(self) -> Sketch2D: ...
    def rect(self, x: float, y: float, width: float, height: float) -> Sketch2D: ...
    def rounded_rect(self, x: float, y: float, width: float, height: float, radius: float) -> Sketch2D: ...
    def circle(self, cx: float, cy: float, radius: float) -> Sketch2D: ...
    def arc(self, cx: float, cy: float, radius: float, start_angle_deg: float, end_angle_deg: float) -> Sketch2D: ...
    def fillet_all(self, radius: float) -> Sketch2D: ...
    def cut(self, other_sketch: Sketch2D) -> Sketch2D: ...
    def union(self, other_sketch: Sketch2D) -> Sketch2D: ...
    def extrude(
        self,
        height: float,
        taper_angle: float = ...,
        both_directions: bool = ...,
        origin_mode: str = ...,
        color: Tuple[int, int, int, int] = ...,
        name: Optional[str] = ...,
    ) -> ExtrusionModel: ...
    def revolve(
        self,
        axis: str = ...,
        angle_deg: float = ...,
        sections: int = ...,
        origin_mode: str = ...,
        color: Tuple[int, int, int, int] = ...,
        name: Optional[str] = ...,
    ) -> RevolveModel: ...
    def sweep(
        self,
        path: Any,
        origin_mode: str = ...,
        color: Tuple[int, int, int, int] = ...,
        name: Optional[str] = ...,
    ) -> SweepModel: ...

class ExtrusionModel(MeshObject):
    sketch: Sketch2D
    height: float
    origin_mode: OriginMode

    def __init__(
        self,
        sketch: Sketch2D,
        height: float = 10.0,
        taper_angle: float = 0.0,
        origin_mode: Union[OriginMode, str] = OriginMode.CENTER,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        name: str = "Extrusion",
        **kwargs
    ) -> None: ...

class RevolveModel(MeshObject):
    sketch: Sketch2D
    angle_degrees: float
    axis: str

    def __init__(
        self,
        sketch: Sketch2D,
        angle_degrees: float = 360.0,
        axis: str = "Z",
        origin_mode: Union[OriginMode, str] = OriginMode.CENTER,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        name: str = "Revolve",
        **kwargs
    ) -> None: ...

class LoftModel(MeshObject):
    def __init__(
        self,
        sketches: Sequence[Sketch2D],
        heights: Sequence[float],
        closed: bool = False,
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        name: str = "Loft",
        **kwargs
    ) -> None: ...

class SweepModel(MeshObject):
    def __init__(
        self,
        sketch: Sketch2D,
        path_points: Sequence[Sequence[float]],
        color: Tuple[int, int, int, int] = (64, 150, 240, 255),
        name: str = "Sweep",
        **kwargs
    ) -> None: ...

