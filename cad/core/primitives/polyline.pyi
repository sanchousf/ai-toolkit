from __future__ import annotations
from typing import Any, Optional, Sequence, Tuple, Union
import numpy as np
from ..geometry.object import MeshObject
from ..geometry.enums import OriginMode

class PolylineModel(MeshObject):
    def __init__(
        self,
        points: Union[Sequence[Sequence[float]], np.ndarray],
        radius: float = ...,
        thickness: Optional[float] = ...,
        closed: bool = ...,
        capped: Union[bool, str] = ...,
        mesh_mode: str = ...,
        resolution: Union[int, Tuple[int, int, int]] = ...,
        radial_segments: int = ...,
        simplify: bool = ...,
        origin_mode: Union[OriginMode, str] = ...,
        color: Tuple[int, int, int, int] = ...,
        name: Optional[str] = ...,
        user_data: Any = ...,
    ) -> None: ...
    @property
    def points(self) -> np.ndarray: ...
    @points.setter
    def points(self, val: Union[Sequence[Sequence[float]], np.ndarray]) -> None: ...
    @property
    def radius(self) -> float: ...
    @radius.setter
    def radius(self, val: float) -> None: ...
    @property
    def closed(self) -> bool: ...
    @closed.setter
    def closed(self, val: bool) -> None: ...
    def construct_mesh(self) -> PolylineModel: ...
    def sample_sdf(self, points: Union[Sequence[float], np.ndarray]) -> Union[float, np.ndarray]: ...

PolylineObject = PolylineModel

__all__ = ["PolylineModel", "PolylineObject"]

