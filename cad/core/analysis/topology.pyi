from dataclasses import dataclass
from typing import List, Dict, Optional, Union, Any

@dataclass
class TopologyReport:
    part_name: str
    is_watertight: bool
    is_manifold: bool
    euler_number: int
    genus: int
    shells_count: int
    floating_debris_count: int
    floating_debris_volume: float
    non_manifold_edges_count: int
    open_boundary_edges_count: int
    self_intersections_count: int
    coplanar_seam_faces_count: int
    volume_mm3: float
    surface_area_mm2: float
    warnings: List[str]
    shell_count: Optional[int] = ...
    non_manifold_edges: Optional[int] = ...
    @property
    def is_clean(self) -> bool: ...
    def summary_text(self) -> str: ...
    def summary(self) -> str: ...
    def to_dict(self) -> Dict[str, Any]: ...

def analyze_topology(
    mesh_or_part: Any,
    min_debris_volume: float = ...,
    name: Optional[str] = ...,
) -> TopologyReport: ...
