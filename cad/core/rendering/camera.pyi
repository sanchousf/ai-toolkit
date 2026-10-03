from __future__ import annotations
from typing import Optional, Sequence, Tuple, Union
import numpy as np

class FlyingCamera:
    eye: np.ndarray
    target: np.ndarray
    world_up: np.ndarray
    fov_degrees: float
    move_speed: float
    rotation_sensitivity: float
    near_clip: float
    far_clip: float
    def __init__(
        self,
        eye: Optional[Union[Sequence[float], np.ndarray]] = ...,
        target: Optional[Union[Sequence[float], np.ndarray]] = ...,
        fov_degrees: float = ...,
        move_speed: float = ...,
        rotation_sensitivity: float = ...,
        near_clip: float = ...,
        far_clip: float = ...,
    ) -> None: ...
    @property
    def forward(self) -> np.ndarray: ...
    @property
    def right(self) -> np.ndarray: ...
    @property
    def up(self) -> np.ndarray: ...
    def orbit(self, delta_yaw: float, delta_pitch: float) -> None: ...
    def look(self, delta_yaw: float, delta_pitch: float) -> None: ...
    def update_target_from_look(self) -> None: ...
    def pan(self, delta_right: float, delta_up: float) -> None: ...
    def zoom(self, delta_distance: float) -> None: ...
    def reset_view(self, center: Optional[Union[Sequence[float], np.ndarray]] = ..., extent: float = ...) -> None: ...
    def screen_to_ray(
        self,
        screen_x: float,
        screen_y: float,
        view_width: float,
        view_height: float,
        origin_x: float = ...,
        origin_y: float = ...,
    ) -> Tuple[np.ndarray, np.ndarray]: ...

__all__ = ["FlyingCamera"]

