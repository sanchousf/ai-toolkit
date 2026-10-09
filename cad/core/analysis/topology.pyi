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

@dataclass
class CavityInfo:
    index: int
    volume: float
    bounds: Tuple[Tuple[float, float, float], Tuple[float, float, float]]
    centroid: Tuple[float, float, float]
    mesh: Any
    is_watertight: bool = ...
    @property
    def volume_mm3(self) -> float: ...
    @property
    def part(self) -> Any: ...
    def to_dict(self) -> Dict[str, Any]: ...

def resolve_planar_solid_polygons(polygons_closed: Any) -> List[Any]: ...

def detect_hollow_spaces(
    model: Any,
    axis: Union[Vector3, Sequence[float], np.ndarray, str] = ...,
    step: float = ...,
    min_volume: float = ...,
    min_coord: Optional[float] = ...,
    max_coord: Optional[float] = ...,
    interpolation: str = ...,
    smooth: bool = ...,
    auto_cap: bool = ...,
) -> List[CavityInfo]: ...
