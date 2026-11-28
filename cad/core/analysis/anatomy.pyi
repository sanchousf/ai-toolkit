from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np
import trimesh

from ..geometry.bone import Bone
from ..geometry.object import MeshObject

@dataclass
class AnatomyScanReport:
    axis: str
    bounds_min_mm: List[float]
    bounds_max_mm: List[float]
    extents_mm: List[float]
    symmetry_x_mm: float
    slice_count: int
    slices: List[Dict[str, Any]] = ...
    transitions: List[Dict[str, Any]] = ...
    area_minima: List[Dict[str, Any]] = ...
    islands: List[Dict[str, Any]] = ...
    materials: List[Dict[str, Any]] = ...
    normal: List[float] = ...
    def to_dict(self) -> Dict[str, Any]: ...
    def summary_text(self) -> str: ...

def scan_sections(
    mesh: Union[MeshObject, trimesh.Trimesh],
    axis: Union[str, Sequence[float], np.ndarray] = ...,
    num_slices: int = ...,
    min_coord: Optional[float] = ...,
    max_coord: Optional[float] = ...,
    max_islands: int = ...,
    origin: Optional[Sequence[float]] = ...,
    radius_mm: Optional[float] = ...,
) -> AnatomyScanReport: ...

@dataclass
class RigVerificationReport:
    passed: bool
    bone_count: int
    mesh_count: int
    is_mesh_watertight: bool
    bones: List[Dict[str, Any]] = ...
    outside_bones: List[str] = ...
    symmetry_pairs: List[Dict[str, Any]] = ...
    symmetry_warnings: List[str] = ...
    hinge_checks: List[Dict[str, Any]] = ...
    hinge_warnings: List[str] = ...
    skinning_checks: List[Dict[str, Any]] = ...
    warnings: List[str] = ...
    def to_dict(self) -> Dict[str, Any]: ...
    def summary_text(self) -> str: ...

def verify_rig(
    mesh_or_group: Any,
    bones: Optional[Union[Bone, Sequence[Bone]]] = ...,
    *,
    symmetry_axis: int = ...,
    symmetry_center: Optional[float] = ...,
    symmetry_tolerance_mm: float = ...,
    surface_tolerance_mm: float = ...,
    max_chain_twist_deg: float = ...,
    finger_hinge_tolerance_deg: float = ...,
) -> RigVerificationReport: ...

@dataclass
class SkeletonGraphReport:
    vertex_count: int
    welded_vertex_count: int
    island_count: int
    bounds_min_mm: List[float]
    bounds_max_mm: List[float]
    symmetry_x_mm: float
    root_position: List[float]
    max_geodesic_mm: float
    extremities: List[Dict[str, Any]] = ...
    junctions: List[Dict[str, Any]] = ...
    bend_joints: List[Dict[str, Any]] = ...
    pinch_joints: List[Dict[str, Any]] = ...
    chains: List[Dict[str, Any]] = ...
    nodes: List[Dict[str, Any]] = ...
    edges: List[List[int]] = ...
    def to_dict(self) -> Dict[str, Any]: ...
    def summary_text(self) -> str: ...

def extract_skeleton_graph(
    mesh: Union[MeshObject, trimesh.Trimesh],
    num_bands: int = ...,
    min_branch_ratio: float = ...,
    max_extremities: int = ...,
    bend_angle_deg: float = ...,
    weld_decimals: int = ...,
) -> SkeletonGraphReport: ...

__all__ = [
    "AnatomyScanReport",
    "RigVerificationReport",
    "SkeletonGraphReport",
    "scan_sections",
    "verify_rig",
    "extract_skeleton_graph",
]
