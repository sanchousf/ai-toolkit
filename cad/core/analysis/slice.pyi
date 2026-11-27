from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np
import trimesh

from ..geometry.object import MeshObject

@dataclass
class SliceCenterResult:
    found: bool
    query_point: List[float]
    normal: List[float]
    centroid: List[float]
    bounds_min_mm: List[float]
    bounds_max_mm: List[float]
    extents_mm: List[float]
    area_mm2: float
    radius_mm: float
    distance_from_query_mm: float
    signed_distance_mm: Optional[float] = ...
    is_inside: Optional[bool] = ...
    surface_clearance_mm: Optional[float] = ...
    loop_count: int = ...
    selected_loop_index: int = ...
    loops: List[Dict[str, Any]] = ...
    message: str = ...
    def to_dict(self) -> Dict[str, Any]: ...
    def summary_text(self) -> str: ...

def slice_center(
    mesh: Union[MeshObject, trimesh.Trimesh],
    point: Sequence[float],
    normal: Union[str, Sequence[float], np.ndarray] = ...,
    compute_signed_distance: bool = ...,
) -> SliceCenterResult: ...

__all__ = ["SliceCenterResult", "slice_center"]
