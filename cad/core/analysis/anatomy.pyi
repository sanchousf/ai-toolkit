from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Union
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
    def to_dict(self) -> Dict[str, Any]: ...
    def summary_text(self) -> str: ...

def scan_sections(
    mesh: Union[MeshObject, trimesh.Trimesh],
    axis: str = ...,
    num_slices: int = ...,
    min_coord: Optional[float] = ...,
    max_coord: Optional[float] = ...,
    max_islands: int = ...,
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
) -> RigVerificationReport: ...

__all__ = [
    "AnatomyScanReport",
    "RigVerificationReport",
    "scan_sections",
    "verify_rig",
]
