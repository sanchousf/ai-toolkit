from __future__ import annotations
from typing import Any, Optional, Sequence, Tuple, Union
import numpy as np
from ..geometry.enums import OriginMode
from ..geometry.object import MeshObject

class RockModel(MeshObject):
    def __init__(
        self,
        size: Union[float, Sequence[float]] = ...,
        num_planes: int = ...,
        angularity: float = ...,
        flat_bottom: bool = ...,
        taper_top: float = ...,
        seed: int = ...,
        origin_mode: Union[OriginMode, str] = ...,
        color: Tuple[int, int, int, int] = ...,
        name: Optional[str] = ...,
        user_data: Any = ...,
    ) -> None: ...
    @property
    def size(self) -> Tuple[float, float, float]: ...
    @property
    def num_planes(self) -> int: ...
    @property
    def angularity(self) -> float: ...
    @property
    def flat_bottom(self) -> bool: ...
    @property
    def taper_top(self) -> float: ...
    @property
    def seed(self) -> int: ...
    @property
    def origin_mode(self) -> OriginMode: ...
    @origin_mode.setter
    def origin_mode(self, mode: Union[OriginMode, str]) -> None: ...
    def update_parameters(
        self,
        size: Optional[Union[float, Sequence[float]]] = ...,
        num_planes: Optional[int] = ...,
        angularity: Optional[float] = ...,
        flat_bottom: Optional[bool] = ...,
        taper_top: Optional[float] = ...,
        seed: Optional[int] = ...,
        origin_mode: Optional[Union[OriginMode, str]] = ...,
    ) -> None: ...
    def construct_mesh(self) -> None: ...
    def signed_distance_local(self, point: np.ndarray) -> Union[float, np.ndarray]: ...

__all__: Sequence[str]
