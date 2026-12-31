from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from ..math import GridScalarField, LocalShapeInfo
from .templates import RigTemplate

@dataclass
class MedialNode:
    node_id: int
    shell_idx: int
    dist_mm: float
    center: np.ndarray
    radius_mm: float
    voxel_count: int
    parent_id: Optional[int] = ...
    children: List[int] = ...
    max_descendant_dist: float = ...
    tip_node_id: int = ...

class GeodesicBranchTree:
    nodes: Dict[int, MedialNode]
    root_id: int
    pitch_mm: float
    occ: Optional[np.ndarray]
    origin: Optional[np.ndarray]
    edt: Optional[np.ndarray]
    def __init__(
        self,
        nodes: Dict[int, MedialNode],
        root_id: int,
        pitch_mm: float,
        *,
        occ: Optional[np.ndarray] = ...,
        origin: Optional[np.ndarray] = ...,
        edt: Optional[np.ndarray] = ...,
    ) -> None: ...
    @property
    def sdf_field(self) -> Optional[GridScalarField]: ...
    def center_point_on_sdf_ridge(
        self,
        point: np.ndarray,
        *,
        tangent: Optional[np.ndarray] = ...,
        max_travel_mm: Optional[float] = ...,
        sigma: float = ...,
        max_iters: int = ...,
    ) -> np.ndarray: ...
    def classify_point_shape(
        self,
        point: np.ndarray,
        *,
        sigmas: Sequence[float] = ...,
    ) -> LocalShapeInfo: ...
    def classify_node_shape(
        self,
        node_id: int,
        *,
        sigmas: Sequence[float] = ...,
    ) -> LocalShapeInfo: ...
    def path_shape_coherence(self, path: Sequence[int]) -> float: ...
    def estimate_branch_bend_normal(
        self,
        path: Sequence[int],
        *,
        ellipticity_threshold: float = ...,
    ) -> Optional[np.ndarray]: ...
    def is_inside(self, point: np.ndarray) -> bool: ...
    def distance_outside(self, point: np.ndarray) -> float: ...
    def clamp_point_inside(self, point: np.ndarray) -> np.ndarray: ...
    def nearest_node(self, point: np.ndarray) -> Optional[int]: ...
    def path_between(self, anc_id: int, desc_id: int) -> List[int]: ...
    def path_arc_points(self, node_ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]: ...
    def sample_path_at_fraction(
        self,
        node_ids: Sequence[int],
        frac: float,
    ) -> Tuple[np.ndarray, int]: ...

def build_geodesic_branch_tree(
    all_v: np.ndarray,
    all_f: np.ndarray,
    *,
    root_point: Optional[np.ndarray] = ...,
    resolution: int = ...,
    shell_step_voxels: float = ...,
    min_branch_voxels: int = ...,
    min_branch_length_mm: Optional[float] = ...,
) -> GeodesicBranchTree: ...

def match_template_to_branch_tree(
    tpl: RigTemplate,
    tree: GeodesicBranchTree,
    *,
    existing_landmarks: Optional[Dict[str, np.ndarray]] = ...,
    height_mm: float = ...,
    symmetry_axis: int = ...,
    symmetry_center: float = ...,
    branch_claims_out: Optional[Dict[int, str]] = ...,
    branch_shapes_out: Optional[Dict[str, Dict[str, Any]]] = ...,
) -> Dict[str, np.ndarray]: ...

__all__: Sequence[str]
