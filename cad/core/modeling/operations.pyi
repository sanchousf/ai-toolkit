from __future__ import annotations
from typing import Any, List, Optional, Sequence, Tuple, Union
import numpy as np
from ..geometry.object import MeshObject
from ..geometry.enums import OriginMode
from .sketch import Sketch2D, WorkPlane

class ExtrusionModel(MeshObject):
    sketch: Sketch2D
    def __init__(
        self,
        sketch: Sketch2D,
        height: float = ...,
        taper_angle: float = ...,
        both_directions: bool = ...,
        plane: Optional[Union[WorkPlane, str]] = ...,
        origin_mode: Union[OriginMode, str] = ...,
        color: Tuple[int, int, int, int] = ...,
        name: Optional[str] = ...,
        user_data: Any = ...,
    ) -> None: ...
    @property
    def height(self) -> float: ...
    @height.setter
    def height(self, val: float) -> None: ...
    @property
    def taper_angle(self) -> float: ...
    @taper_angle.setter
    def taper_angle(self, val: float) -> None: ...
    @property
    def both_directions(self) -> bool: ...
    @both_directions.setter
    def both_directions(self, val: bool) -> None: ...
    def construct_mesh(self) -> ExtrusionModel: ...

class RevolveModel(MeshObject):
    sketch: Sketch2D
    def __init__(
        self,
        sketch: Sketch2D,
        angle: float = ...,
        axis: str = ...,
        axis_offset: float = ...,
        segments: int = ...,
        origin_mode: Union[OriginMode, str] = ...,
        color: Tuple[int, int, int, int] = ...,
        name: Optional[str] = ...,
        user_data: Any = ...,
    ) -> None: ...
    @property
    def angle(self) -> float: ...
    @angle.setter
    def angle(self, val: float) -> None: ...
    @property
    def axis(self) -> str: ...
    @property
    def axis_offset(self) -> float: ...
    @property
    def segments(self) -> int: ...
    def construct_mesh(self) -> RevolveModel: ...

class LoftModel(MeshObject):
    sketches: List[Sketch2D]
    def __init__(
        self,
        sketches: Sequence[Sketch2D],
        loft_steps: int = ...,
        smooth: bool = ...,
        closed: bool = ...,
        origin_mode: Union[OriginMode, str] = ...,
        color: Tuple[int, int, int, int] = ...,
        name: Optional[str] = ...,
        user_data: Any = ...,
    ) -> None: ...
    def construct_mesh(self) -> LoftModel: ...

class SweepModel(MeshObject):
    profile: Sketch2D
    def __init__(
        self,
        profile: Sketch2D,
        path_points: Sequence[Sequence[float]],
        closed: bool = ...,
        origin_mode: Union[OriginMode, str] = ...,
        color: Tuple[int, int, int, int] = ...,
        name: Optional[str] = ...,
        user_data: Any = ...,
    ) -> None: ...
    @property
    def path_points(self) -> np.ndarray: ...
    def construct_mesh(self) -> SweepModel: ...

