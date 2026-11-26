from __future__ import annotations
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Union
import manifold3d
from ..geometry.object import MeshObject
from ..geometry.part import CADPart
from .sketch import Sketch2D

def to_manifold(obj: MeshObject, parent_transform: Optional[Any] = None) -> manifold3d.Manifold: ...

def exact_mesh_merge(
    model: MeshObject,
    op: Union[str, Any] = ...,
    name: Optional[str] = ...,
) -> CADPart: ...

def mesh_boolean(
    op: str,
    a: MeshObject,
    b: MeshObject,
    blend_radius: float = ...,
    name: Optional[str] = ...,
) -> CADPart: ...

def remove_floating_slivers(
    model: MeshObject,
    min_volume: float = ...,
    min_ratio: float = ...,
    min_volume_ratio: Optional[float] = ...,
    name: Optional[str] = ...,
) -> CADPart: ...

def fuzzy_union(
    a: MeshObject,
    b: MeshObject,
    overlap: float = ...,
    tolerance: Optional[float] = ...,
    name: Optional[str] = ...,
) -> CADPart: ...

def extract_cavity(
    model: MeshObject,
    direction: Sequence[float] = ...,
    height: Optional[float] = ...,
    close_internal_holes: bool = ...,
    buffer_overlap: float = ...,
    min_sliver_volume: float = ...,
    name: Optional[str] = ...,
) -> CADPart: ...

def fill_cavity(
    model: MeshObject,
    direction: Sequence[float] = ...,
    height: Optional[float] = ...,
    close_internal_holes: bool = ...,
    buffer_overlap: float = ...,
    min_sliver_volume: float = ...,
    name: Optional[str] = ...,
) -> CADPart: ...

class Feature:
    id: str
    name: str
    feature_type: str
    parameters: Dict[str, Any]
    suppressed: bool
    def __init__(
        self,
        name: str,
        feature_type: str,
        parameters: Optional[Dict[str, Any]] = ...,
    ) -> None: ...
    def apply(self, current_body: Optional[MeshObject]) -> MeshObject: ...
    def to_dict(self) -> Dict[str, Any]: ...

class BaseBodyFeature(Feature):
    body: Optional[MeshObject]
    def __init__(self, name: str = ..., body: Optional[MeshObject] = ...) -> None: ...
    def apply(self, current_body: Optional[MeshObject]) -> MeshObject: ...

class ExtrudeFeature(Feature):
    sketch: Optional[Sketch2D]
    def __init__(
        self,
        name: str = ...,
        sketch: Optional[Sketch2D] = ...,
        height: float = ...,
        taper_angle: float = ...,
        both_directions: bool = ...,
        origin_mode: str = ...,
    ) -> None: ...
    def apply(self, current_body: Optional[MeshObject]) -> MeshObject: ...

class RevolveFeature(Feature):
    sketch: Optional[Sketch2D]
    def __init__(
        self,
        name: str = ...,
        sketch: Optional[Sketch2D] = ...,
        axis: str = ...,
        angle_deg: float = ...,
        sections: int = ...,
        origin_mode: str = ...,
    ) -> None: ...
    def apply(self, current_body: Optional[MeshObject]) -> MeshObject: ...

class CutFeature(Feature):
    tool: Optional[MeshObject]
    tool_factory: Optional[Callable[[], MeshObject]]
    def __init__(
        self,
        name: str = ...,
        tool: Optional[MeshObject] = ...,
        tool_mesh: Optional[MeshObject] = ...,
        tool_factory: Optional[Callable[[], MeshObject]] = ...,
        blend_radius: float = ...,
        **kwargs: Any,
    ) -> None: ...
    def apply(self, current_body: Optional[MeshObject]) -> MeshObject: ...

class AddFeature(Feature):
    tool: Optional[MeshObject]
    tool_factory: Optional[Callable[[], MeshObject]]
    def __init__(
        self,
        name: str = ...,
        tool: Optional[MeshObject] = ...,
        tool_mesh: Optional[MeshObject] = ...,
        tool_factory: Optional[Callable[[], MeshObject]] = ...,
        blend_radius: float = ...,
        **kwargs: Any,
    ) -> None: ...
    def apply(self, current_body: Optional[MeshObject]) -> MeshObject: ...

class FeatureTree:
    owner: Optional[CADPart]
    features: List[Feature]
    def __init__(self, owner: Optional[CADPart] = ...) -> None: ...
    def add(self, feature: Feature) -> FeatureTree: ...
    def get(self, name_or_id: str) -> Optional[Feature]: ...
    def set_param(self, feature_name: str, param_name: str, value: Any, rebuild: bool = ...) -> bool: ...
    def evaluate(self) -> Optional[MeshObject]: ...
    def to_dict(self) -> List[Dict[str, Any]]: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[Feature]: ...

