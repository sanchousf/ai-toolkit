"""
Core IO Subpackage.
Provides multi-format CAD model exporters and loaders (STL, OBJ, PLY, GLB, 3MF, FBX, BLEND, DXF).
"""

from .formats import (
    CADFormatSpec,
    SUPPORTED_FORMATS,
    is_format_available,
    get_supported_formats,
    get_supported_extensions,
    get_format_by_extension,
)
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
from .brep_io import (
    BREP_IO_FORMATS,
    export_step,
    export_step_to_bytes,
    load_step,
    load_step_from_bytes,
    export_iges,
    export_iges_to_bytes,
    load_iges,
    load_iges_from_bytes,
    export_brep,
    export_brep_to_bytes,
    load_brep,
    load_brep_from_bytes,
)

__all__ = [
    "CADFormatSpec",
    "SUPPORTED_FORMATS",
    "is_format_available",
    "get_supported_formats",
    "get_supported_extensions",
    "get_format_by_extension",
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
    "BREP_IO_FORMATS",
    "export_step",
    "export_step_to_bytes",
    "load_step",
    "load_step_from_bytes",
    "export_iges",
    "export_iges_to_bytes",
    "load_iges",
    "load_iges_from_bytes",
    "export_brep",
    "export_brep_to_bytes",
    "load_brep",
    "load_brep_from_bytes",
    "export_fbx",
    "export_fbx_to_bytes",
    "load_fbx",
    "load_fbx_from_bytes",
    "is_fbx_file",
    "register_trimesh_fbx_handlers",
]

