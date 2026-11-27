from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from ..primitives.polyline import PolylineModel
    from ..geometry.part import CADPart

DEFAULT_STROKE_PALETTE: Dict[str, Tuple[int, int, int, int]]

def parse_stroke_color(val: Any) -> Tuple[int, int, int, int]: ...
def color_to_name(
    color: Tuple[int, int, int, int],
    palette: Optional[Dict[str, Tuple[int, int, int, int]]] = ...,
) -> str: ...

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
    @property
    def start_point(self) -> Optional[np.ndarray]: ...
    @property
    def end_point(self) -> Optional[np.ndarray]: ...
    def total_length_mm(self) -> float: ...
    def get_bounds_3d(self) -> Tuple[np.ndarray, np.ndarray]: ...
    def to_dict(self) -> Dict[str, Any]: ...
    def to_polyline(
        self,
        thickness: Optional[float] = ...,
        closed: Optional[bool] = ...,
        name: Optional[str] = ...,
    ) -> PolylineModel: ...
    def to_sweep(
        self,
        radius: float = ...,
        segments: int = ...,
        name: Optional[str] = ...,
    ) -> CADPart: ...

class SceneScratchpad:
    strokes: List[DrawStroke]
    active_stroke: Optional[DrawStroke]
    is_drawing: bool
    is_enabled: bool
    eraser_mode: bool
    is_erasing: bool
    eraser_radius_px: float
    hovered_stroke_id: Optional[int]
    eraser_cursor_pos: Optional[Tuple[float, float]]
    on_strokes_changed: Optional[Callable[[str, Any], None]]
    ground_z: float
    palette: Dict[str, Tuple[int, int, int, int]]
    stroke_color: Tuple[int, int, int, int]
    active_color_name: str
    stroke_thickness: float
    min_screen_distance: float
    def __init__(
        self,
        ground_z: float = ...,
    ) -> None: ...
    def set_color(self, color: Any) -> Tuple[int, int, int, int]: ...
    def cycle_color(self, reverse: bool = ...) -> Tuple[str, Tuple[int, int, int, int]]: ...
    def recolor_stroke(self, stroke_idx_or_id: int, color: Any) -> bool: ...
    def get_color_name(self, color: Tuple[int, int, int, int]) -> str: ...
    def set_active_scene(self, scene: Any) -> None: ...
    def set_model(self, model: Optional[Any]) -> None: ...
    def on_mouse_down(
        self,
        screen_pos: Tuple[float, float],
        camera: Any,
        view_width: float,
        view_height: float,
        origin_x: float = ...,
        origin_y: float = ...,
        model: Optional[Any] = ...,
    ) -> None: ...
    def on_mouse_drag(
        self,
        screen_pos: Tuple[float, float],
        camera: Any,
        view_width: float,
        view_height: float,
        origin_x: float = ...,
        origin_y: float = ...,
        model: Optional[Any] = ...,
    ) -> bool: ...
    def on_mouse_up(self) -> None: ...
    def set_eraser_mode(self, enabled: bool) -> None: ...
    def hit_test_stroke(
        self,
        screen_pos: Tuple[float, float],
        camera: Any,
        view_width: float,
        view_height: float,
        origin_x: float = ...,
        origin_y: float = ...,
        threshold_px: Optional[float] = ...,
    ) -> Optional[DrawStroke]: ...
    def remove_stroke(self, stroke_or_id: Union[DrawStroke, int]) -> Optional[DrawStroke]: ...
    def erase_at_screen_pos(
        self,
        screen_pos: Tuple[float, float],
        camera: Any,
        view_width: float,
        view_height: float,
        origin_x: float = ...,
        origin_y: float = ...,
        threshold_px: Optional[float] = ...,
    ) -> Optional[DrawStroke]: ...
    def clear(self) -> None: ...
    def undo_last_stroke(self) -> bool: ...
    def render(
        self,
        camera: Any,
        view_width: float,
        view_height: float,
        origin_x: float = ...,
        origin_y: float = ...,
        drawlist_tag: str = ...,
    ) -> None: ...
    def get_annotations_summary(self) -> Dict[str, Any]: ...
    def stroke_to_polyline(
        self,
        stroke_idx_or_id: int = ...,
        thickness: float = ...,
    ) -> Optional[Any]: ...
    def stroke_to_sweep(
        self,
        stroke_idx_or_id: int = ...,
        radius: float = ...,
        segments: int = ...,
    ) -> Optional[Any]: ...
    def to_dict(self) -> Dict[str, Any]: ...

__all__ = [
    "DrawStroke",
    "SceneScratchpad",
    "DEFAULT_STROKE_PALETTE",
    "parse_stroke_color",
    "color_to_name",
]
