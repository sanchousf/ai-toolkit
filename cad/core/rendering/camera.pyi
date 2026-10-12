from __future__ import annotations
from typing import Any, Optional, Sequence, Tuple, Union
import numpy as np

def distance(p1: Any, p2: Any) -> float: ...

class FlyingCamera:
    eye: np.ndarray
    target: np.ndarray
    orbit_pivot: Optional[np.ndarray]
    world_up: np.ndarray
    fov_degrees: float
    move_speed: float
    speed_coef: float
    pan_speed_coef: Optional[float]
    effective_pan_speed_coef: float
    rotation_sensitivity: float
    near_clip: float
    far_clip: float
    def __init__(
        self,
        eye: Optional[Union[Sequence[float], np.ndarray]] = ...,
        target: Optional[Union[Sequence[float], np.ndarray]] = ...,
        fov_degrees: float = ...,
        move_speed: Optional[float] = ...,
        speed_coef: float = ...,
        pan_speed_coef: Optional[float] = ...,
        rotation_sensitivity: float = ...,
        near_clip: float = ...,
        far_clip: float = ...,
    ) -> None: ...
    @property
    def anchor(self) -> np.ndarray: ...
    @anchor.setter
    def anchor(self, val: Any) -> None: ...
    @property
    def anchor_pos(self) -> np.ndarray: ...
    @anchor_pos.setter
    def anchor_pos(self, val: Any) -> None: ...
    @property
    def camera_pos(self) -> np.ndarray: ...
    @camera_pos.setter
    def camera_pos(self, val: Any) -> None: ...
    def distance_to_anchor(self) -> float: ...
    def get_movement_speed(self, speed_coef: Optional[float] = ...) -> float: ...
    @property
    def forward(self) -> np.ndarray: ...
    @property
    def right(self) -> np.ndarray: ...
    @property
    def up(self) -> np.ndarray: ...
    def orbit(
        self,
        delta_yaw: float,
        delta_pitch: float,
        pivot: Optional[np.ndarray] = ...,
    ) -> None: ...
    def look(self, delta_yaw: float, delta_pitch: float) -> None: ...
    def update_target_from_look(self) -> None: ...
    def pan(
        self,
        delta_x: float,
        delta_y: float,
        viewport_height: float = ...,
        speed_coef: Optional[float] = ...,
    ) -> None: ...
    def zoom(self, delta_distance: float) -> None: ...
    def fly(
        self,
        forward: float,
        right: float,
        up: float,
        dt: float,
        speed_coef: Optional[float] = ...,
    ) -> None: ...
    def reset_view(self, center: Optional[Union[Sequence[float], np.ndarray]] = ..., extent: float = ...) -> None: ...
    def screen_point_to_ray(
        self,
        screen_x: float,
        screen_y: float,
        view_width: float,
        view_height: float,
        origin_x: float = ...,
        origin_y: float = ...,
    ) -> Tuple[np.ndarray, np.ndarray]: ...

__all__ = ["FlyingCamera", "distance"]


