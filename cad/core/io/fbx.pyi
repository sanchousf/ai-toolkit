from __future__ import annotations
from datetime import datetime
import io
from pathlib import Path
from typing import Any, Optional, Union
from ..geometry.object import MeshObject
from ..geometry.object_group import ObjectGroup
from ..geometry.part import CADPart

def export_fbx_to_bytes(
    model: Union[MeshObject, CADPart, ObjectGroup, Any],
    unit: str = ...,
    ascii: bool = ...,
    compress: bool = ...,
    timestamp: Optional[datetime] = ...,
    **kwargs: Any,
) -> bytes: ...

def export_fbx(
    model: Union[MeshObject, CADPart, ObjectGroup, Any],
    file_path: Union[str, Path],
    unit: str = ...,
    ascii: bool = ...,
    compress: bool = ...,
    timestamp: Optional[datetime] = ...,
    **kwargs: Any,
) -> Path: ...

def load_fbx_from_bytes(
    data: bytes,
    name: str = ...,
    split_by_material: bool = ...,
    **kwargs: Any,
) -> Union[MeshObject, ObjectGroup]: ...

def load_fbx(
    file_path: Union[str, Path],
    split_by_material: bool = ...,
    **kwargs: Any,
) -> Union[MeshObject, ObjectGroup]: ...

def is_fbx_file(source: Union[str, Path, bytes, io.BytesIO]) -> bool: ...

def register_trimesh_fbx_handlers() -> None: ...

__all__ = [
    "export_fbx",
    "export_fbx_to_bytes",
    "load_fbx",
    "load_fbx_from_bytes",
    "is_fbx_file",
    "register_trimesh_fbx_handlers",
]
