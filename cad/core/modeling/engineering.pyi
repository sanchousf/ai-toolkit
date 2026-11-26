from __future__ import annotations
from enum import Enum
from typing import Any, Dict, Optional, Sequence, Tuple, Union
from ..geometry.object import MeshObject
from ..geometry.part import CADPart
from .features import Feature

class HoleType(str, Enum):
    CLEARANCE: str
    BLIND: str
    COUNTERBORE: str
    COUNTERSINK: str
    TAPPED: str

class FastenerFit(str, Enum):
    CLOSE: str
    NORMAL: str
    LOOSE: str

METRIC_FASTENERS: Dict[str, Dict[str, Any]]

def create_hole_tool(
    size: str = ...,
    hole_type: Union[str, HoleType] = ...,
    depth: float = ...,
    position: Sequence[float] = ...,
    direction: Sequence[float] = ...,
    fit: Union[str, FastenerFit] = ...,
    diameter: Optional[float] = ...,
    cbore_dia: Optional[float] = ...,
    cbore_depth: Optional[float] = ...,
    csink_dia: Optional[float] = ...,
    csink_angle_deg: Optional[float] = ...,
    circular_segments: int = ...,
    name: str = ...,
) -> CADPart: ...

class HoleFeature(Feature):
    def __init__(
        self,
        name: str = ...,
        size: str = ...,
        hole_type: Union[str, HoleType] = ...,
        depth: float = ...,
        position: Sequence[float] = ...,
        direction: Sequence[float] = ...,
        fit: Union[str, FastenerFit] = ...,
        **kwargs: Any,
    ) -> None: ...
    def apply(self, current_body: Optional[MeshObject]) -> MeshObject: ...

def create_shell(
    body: MeshObject,
    thickness: float = ...,
    open_face_dir: Optional[Sequence[float]] = ...,
    name: Optional[str] = ...,
) -> CADPart: ...

class ShellFeature(Feature):
    def __init__(
        self,
        name: str = ...,
        thickness: float = ...,
        open_face_dir: Optional[Sequence[float]] = ...,
        **kwargs: Any,
    ) -> None: ...
    def apply(self, current_body: Optional[MeshObject]) -> MeshObject: ...

def create_metric_thread(
    nominal_dia: float = ...,
    pitch: float = ...,
    length: float = ...,
    internal: bool = ...,
    clearance: float = ...,
    sections_per_turn: int = ...,
    name: str = ...,
) -> CADPart: ...

__all__: Sequence[str]

