from __future__ import annotations
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from ..geometry.object import MeshObject
from ..geometry.object_group import ObjectGroup

def export_manufacturing_format_to_bytes(
    model: Any,
    unit: str = ...,
    title: Optional[str] = ...,
    designer: str = ...,
    bake_transforms: bool = ...,
    compress: bool = ...,
    **kwargs: Any,
) -> bytes: ...

def export_manufacturing_format(
    model: Any,
    file_path: Union[str, Path],
    unit: str = ...,
    title: Optional[str] = ...,
    designer: str = ...,
    bake_transforms: bool = ...,
    compress: bool = ...,
    **kwargs: Any,
) -> Path: ...

def load_manufacturing_format_from_bytes(
    data: bytes,
    name: str = ...,
    **kwargs: Any,
) -> Union[MeshObject, ObjectGroup]: ...

def load_manufacturing_format(
    file_path: Union[str, Path],
    **kwargs: Any,
) -> Union[MeshObject, ObjectGroup]: ...

def is_manufacturing_format_file(source: Union[str, Path, bytes, io.BytesIO]) -> bool: ...

def register_trimesh_manufacturing_format_handlers() -> None: ...

export_3mf = export_manufacturing_format
export_3mf_to_bytes = export_manufacturing_format_to_bytes
load_3mf = load_manufacturing_format
load_3mf_from_bytes = load_manufacturing_format_from_bytes
is_3mf_file = is_manufacturing_format_file
register_trimesh_3mf_handlers = register_trimesh_manufacturing_format_handlers

__all__ = [
    "export_manufacturing_format",
    "export_manufacturing_format_to_bytes",
    "load_manufacturing_format",
    "load_manufacturing_format_from_bytes",
    "is_manufacturing_format_file",
    "register_trimesh_manufacturing_format_handlers",
    "export_3mf",
    "export_3mf_to_bytes",
    "load_3mf",
    "load_3mf_from_bytes",
    "is_3mf_file",
    "register_trimesh_3mf_handlers",
]
