"""
Core IO Subpackage.
Provides multi-format CAD model exporters and loaders (STL, OBJ, PLY, GLB, 3MF, FBX, BLEND, DXF).
"""

from .exporter import CADExporter
from .loader import CADLoader
from .manufacturing_format import (
    export_manufacturing_format,
    export_manufacturing_format_to_bytes,
    load_manufacturing_format,
    load_manufacturing_format_from_bytes,
    is_manufacturing_format_file,
    export_3mf,
    export_3mf_to_bytes,
    load_3mf,
    load_3mf_from_bytes,
    is_3mf_file,
)
from .fbx import (
    export_fbx,
    export_fbx_to_bytes,
    load_fbx,
    load_fbx_from_bytes,
    is_fbx_file,
    register_trimesh_fbx_handlers,
)
from .blender import (
    has_bpy,
    find_blender_executable,
    is_blender_available,
    get_blender_version,
    export_blend,
    export_blend_to_bytes,
    load_blend,
    load_blend_from_bytes,
)

__all__ = [
    "CADExporter",
    "CADLoader",
    "export_manufacturing_format",
    "export_manufacturing_format_to_bytes",
    "load_manufacturing_format",
    "load_manufacturing_format_from_bytes",
    "is_manufacturing_format_file",
    "export_3mf",
    "export_3mf_to_bytes",
    "load_3mf",
    "load_3mf_from_bytes",
    "is_3mf_file",
    "has_bpy",
    "find_blender_executable",
    "is_blender_available",
    "get_blender_version",
    "export_blend",
    "export_blend_to_bytes",
    "load_blend",
    "load_blend_from_bytes",
    "export_fbx",
    "export_fbx_to_bytes",
    "load_fbx",
    "load_fbx_from_bytes",
    "is_fbx_file",
    "register_trimesh_fbx_handlers",
]

