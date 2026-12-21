"""
Central CAD File Format Registry.
Single source of truth for all supported 3D, B-rep, 2D, and Scene file formats,
extensions, descriptions, UI colors, import/export flags, and optional capability checks.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from ..common.paths import CADPaths


@dataclass(frozen=True)
class CADFormatSpec:
    """Metadata specification for a single CAD file format."""
    id: str
    label: str
    description: str
    extensions: Tuple[str, ...]
    category: str  # "3d" | "brep" | "2d" | "scene"
    can_import: bool = True
    can_export: bool = True
    capability: Optional[str] = None  # None | "blender" | "brep"
    color: Tuple[int, int, int, int] = (180, 220, 255, 255)

    @property
    def primary_extension(self) -> str:
        return self.extensions[0]

    @property
    def dialog_label(self) -> str:
        exts = ", ".join(self.extensions)
        return f"[{self.label}] {self.description} ({exts})"


SUPPORTED_FORMATS: Tuple[CADFormatSpec, ...] = (
    CADFormatSpec(
        id="glb",
        label="GLB",
        description="GL Transmission Format Binary",
        extensions=(".glb",),
        category="3d",
        color=(80, 180, 255, 255),
    ),
    CADFormatSpec(
        id="stl",
        label="STL",
        description="Stereolithography",
        extensions=(".stl",),
        category="3d",
        color=(0, 255, 120, 255),
    ),
    CADFormatSpec(
        id="3mf",
        label="3MF",
        description="3D Manufacturing Format",
        extensions=(".3mf",),
        category="3d",
        color=(255, 140, 80, 255),
    ),
    CADFormatSpec(
        id="obj",
        label="OBJ",
        description="Wavefront OBJ",
        extensions=(".obj",),
        category="3d",
        color=(200, 120, 255, 255),
    ),
    CADFormatSpec(
        id="ply",
        label="PLY",
        description="Polygon File Format",
        extensions=(".ply",),
        category="3d",
        color=(80, 230, 220, 255),
    ),
    CADFormatSpec(
        id="fbx",
        label="FBX",
        description="Autodesk Filmbox",
        extensions=(".fbx",),
        category="3d",
        color=(180, 140, 255, 255),
    ),
    CADFormatSpec(
        id="blend",
        label="BLEND",
        description="Blender Scene",
        extensions=(".blend",),
        category="3d",
        capability="blender",
        color=(255, 160, 40, 255),
    ),
    CADFormatSpec(
        id="step",
        label="STEP",
        description="STEP B-rep CAD Solid",
        extensions=(".step", ".stp"),
        category="brep",
        capability="brep",
        color=(100, 240, 200, 255),
    ),
    CADFormatSpec(
        id="iges",
        label="IGES",
        description="IGES B-rep CAD Exchange",
        extensions=(".iges", ".igs"),
        category="brep",
        capability="brep",
        color=(120, 220, 180, 255),
    ),
    CADFormatSpec(
        id="brep",
        label="BREP",
        description="OpenCascade Native B-rep",
        extensions=(".brep", ".brp"),
        category="brep",
        capability="brep",
        color=(80, 210, 255, 255),
    ),
    CADFormatSpec(
        id="gltf",
        label="GLTF",
        description="GL Transmission Format JSON",
        extensions=(".gltf",),
        category="3d",
        color=(100, 200, 255, 255),
    ),
    CADFormatSpec(
        id="dxf",
        label="DXF",
        description="AutoCAD Drawing Exchange",
        extensions=(".dxf",),
        category="2d",
        can_import=False,
        color=(255, 220, 80, 255),
    ),
    CADFormatSpec(
        id="svg",
        label="SVG",
        description="Scalable Vector Graphics",
        extensions=(".svg",),
        category="2d",
        can_import=False,
        color=(255, 120, 180, 255),
    ),
    CADFormatSpec(
        id="py",
        label="PY",
        description="Parametric Python Scene",
        extensions=(CADPaths.PYTHON_EXT,),
        category="scene",
        can_import=True,
        can_export=False,
        color=(120, 255, 120, 255),
    ),
    CADFormatSpec(
        id="cadpkg",
        label="CADPKG",
        description="Packaged CAD Scene Bundle",
        extensions=(CADPaths.PACKAGE_EXT,),
        category="scene",
        can_import=True,
        can_export=False,
        color=(140, 230, 180, 255),
    ),
)


def is_format_available(spec: CADFormatSpec) -> bool:
    """Return True if the format's optional capability (if any) is installed."""
    if spec.capability is None:
        return True
    from ..common import capabilities as _caps

    if spec.capability == "blender":
        return bool(_caps.is_blender_installed())
    if spec.capability == "brep":
        return bool(_caps.is_brep_installed())
    return True


def get_supported_formats(
    available_only: bool = True,
    can_import: Optional[bool] = None,
    can_export: Optional[bool] = None,
    categories: Optional[Sequence[str]] = None,
) -> List[CADFormatSpec]:
    """Query the central CAD format registry with optional capability/direction/category filters."""
    cat_set = set(categories) if categories is not None else None
    result: List[CADFormatSpec] = []
    for spec in SUPPORTED_FORMATS:
        if available_only and not is_format_available(spec):
            continue
        if can_import is not None and spec.can_import != can_import:
            continue
        if can_export is not None and spec.can_export != can_export:
            continue
        if cat_set is not None and spec.category not in cat_set:
            continue
        result.append(spec)
    return result


def get_supported_extensions(
    available_only: bool = True,
    can_import: Optional[bool] = None,
    can_export: Optional[bool] = None,
    categories: Optional[Sequence[str]] = None,
    include_dot: bool = True,
) -> List[str]:
    """Return flat list of file extensions matching the filter criteria."""
    exts: List[str] = []
    for spec in get_supported_formats(
        available_only=available_only,
        can_import=can_import,
        can_export=can_export,
        categories=categories,
    ):
        for ext in spec.extensions:
            exts.append(ext if include_dot else ext.lstrip("."))
    return exts


def get_format_by_extension(ext: str) -> Optional[CADFormatSpec]:
    """Lookup a CADFormatSpec by extension or format id (with or without leading dot)."""
    clean = "." + str(ext).lower().strip().lstrip(".")
    for spec in SUPPORTED_FORMATS:
        if clean in spec.extensions or clean.lstrip(".") == spec.id:
            return spec
    return None


__all__ = [
    "CADFormatSpec",
    "SUPPORTED_FORMATS",
    "is_format_available",
    "get_supported_formats",
    "get_supported_extensions",
    "get_format_by_extension",
]
