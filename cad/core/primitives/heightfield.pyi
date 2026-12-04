from __future__ import annotations
from typing import Any, Callable, Optional, Sequence, Tuple, Union
import numpy as np
from ..geometry.enums import OriginMode
from ..geometry.object import MeshObject

HeightCallable = Callable[[np.ndarray, np.ndarray], Union[np.ndarray, float]]

def _eval_height_fn(fn: HeightCallable, x: np.ndarray, y: np.ndarray) -> np.ndarray: ...

class HeightfieldModel(MeshObject):
    def __init__(
        self,
        height_fn: Optional[HeightCallable] = ...,
        mode: str = ...,
        length: float = ...,
        width: float = ...,
        nx: int = ...,
        ny: int = ...,
        radius: float = ...,
        inner_radius: float = ...,
        radial_segments: int = ...,
        angular_segments: int = ...,
        base_height: float = ...,
        z_bottom: float = ...,
        min_thickness: float = ...,
        bottom_fn: Optional[HeightCallable] = ...,
        origin_mode: Union[OriginMode, str] = ...,
        color: Tuple[int, int, int, int] = ...,
        name: Optional[str] = ...,
        user_data: Any = ...,
    ) -> None: ...
    @property
    def mode(self) -> str: ...
    @property
    def length(self) -> float: ...
    @property
    def width(self) -> float: ...
    @property
    def radius(self) -> float: ...
    @property
    def inner_radius(self) -> float: ...
    @property
    def base_height(self) -> float: ...
    @property
    def origin_mode(self) -> OriginMode: ...
    @origin_mode.setter
    def origin_mode(self, mode: Union[OriginMode, str]) -> None: ...
    def update_parameters(
        self,
        height_fn: Optional[HeightCallable] = ...,
        mode: Optional[str] = ...,
        length: Optional[float] = ...,
        width: Optional[float] = ...,
        nx: Optional[int] = ...,
        ny: Optional[int] = ...,
        radius: Optional[float] = ...,
        inner_radius: Optional[float] = ...,
        radial_segments: Optional[int] = ...,
        angular_segments: Optional[int] = ...,
        base_height: Optional[float] = ...,
        z_bottom: Optional[float] = ...,
        min_thickness: Optional[float] = ...,
        bottom_fn: Optional[HeightCallable] = ...,
        origin_mode: Optional[Union[OriginMode, str]] = ...,
    ) -> None: ...
    def construct_mesh(self) -> None: ...
    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]: ...

__all__: Sequence[str]
