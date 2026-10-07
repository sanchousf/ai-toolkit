from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

@dataclass
class GeometryHealth:
    vertices: int
    triangles: int
    is_watertight: bool
    is_manifold: bool
    dimensions_mm: List[float]
    bounding_box: Dict[str, List[float]]
    volume_mm3: float
    surface_area_mm2: float
    fits_bed: bool
    bed_name: str
    overhang_percentage: float
    euler_number: Optional[int] = ...
    genus: Optional[int] = ...
    warnings: List[str]

@dataclass
class SceneValidationResult:
    scene_name: str
    file_path: Optional[str]
    success: bool
    duration_ms: float
    errors: List[str]
    warnings: List[str]
    geometry: Optional[GeometryHealth] = ...
    def to_dict(self) -> Dict[str, Any]: ...

def validate_scene(
    scene_file: Union[str, Path],
    parameter_overrides: Optional[Dict[str, Any]] = ...,
    debug: bool = ...,
    printer_bed: Optional[str] = ...,
    timeout_sec: float = ...,
) -> SceneValidationResult: ...

def validate_all_scenes(
    scenes_dir: Optional[Union[str, Path]] = ...,
    config_dir: Optional[Union[str, Path]] = ...,
    config_file: Optional[Union[str, Path]] = ...,
    debug: bool = ...,
    printer_bed: Optional[str] = ...,
    timeout_sec: float = ...,
) -> List[SceneValidationResult]: ...

def main(argv: Optional[Sequence[str]] = ...) -> int: ...

__all__ = [
    "GeometryHealth",
    "SceneValidationResult",
    "validate_scene",
    "validate_all_scenes",
    "main",
]

