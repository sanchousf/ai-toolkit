from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

class DrawStroke:
    stroke_id: int
    color: Tuple[int, int, int, int]
    thickness: float
    points_3d: List[np.ndarray]
    points_screen: List[Tuple[float, float]]
    closed: bool
    def __init__(
        self,
        stroke_id: int,
        color: Tuple[int, int, int, int] = ...,
        thickness: float = ...,
    ) -> None: ...
    def add_point(self, screen_pt: Tuple[float, float], pt_3d: np.ndarray) -> None: ...
    @property
    def point_count(self) -> int: ...
    def total_length_mm(self) -> float: ...
    def get_bounds_3d(self) -> Tuple[np.ndarray, np.ndarray]: ...
    def to_dict(self) -> Dict[str, Any]: ...
    def to_polyline(
        self,
        thickness: Optional[float] = ...,
        closed: Optional[bool] = ...,
        name: Optional[str] = ...,
    ) -> Any: ...
    def to_sweep(
        self,
        radius: float = ...,
        segments: int = ...,
        name: Optional[str] = ...,
    ) -> Any: ...

class SceneScratchpad:
    strokes: List[DrawStroke]
    is_drawing: bool
    color: Tuple[int, int, int, int]
    thickness: float
    def __init__(
        self,
        color: Tuple[int, int, int, int] = ...,
        thickness: float = ...,
    ) -> None: ...
    def start_stroke(self) -> DrawStroke: ...
    def add_sample(
        self,
        screen_x: float,
        screen_y: float,
        camera: Any,
        root_object: Optional[Any] = ...,
        width: int = ...,
        height: int = ...,
    ) -> None: ...
    def end_stroke(self) -> Optional[DrawStroke]: ...
    def clear(self) -> None: ...
    def undo(self) -> Optional[DrawStroke]: ...
    def to_dict(self) -> Dict[str, Any]: ...

__all__ = ["DrawStroke", "SceneScratchpad"]

