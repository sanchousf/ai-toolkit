from pathlib import Path
from typing import Any, Optional, Tuple, Union
from ...geometry.object import MeshObject

def export_iges(
    model: MeshObject,
    file_path: Union[str, Path],
    sew: bool = ...,
    tolerance: float = ...,
    **kwargs: Any,
) -> Path: ...

def export_iges_to_bytes(
    model: MeshObject,
    sew: bool = ...,
    tolerance: float = ...,
    **kwargs: Any,
) -> bytes: ...

def load_iges(
    file_path: Union[str, Path],
    name: Optional[str] = ...,
    color: Tuple[int, int, int, int] = ...,
    mesh_resolution: Union[int, Tuple[int, int, int]] = ...,
    **kwargs: Any,
) -> MeshObject: ...

def load_iges_from_bytes(
    data: bytes,
    name: str = ...,
    color: Tuple[int, int, int, int] = ...,
    mesh_resolution: Union[int, Tuple[int, int, int]] = ...,
    **kwargs: Any,
) -> MeshObject: ...
