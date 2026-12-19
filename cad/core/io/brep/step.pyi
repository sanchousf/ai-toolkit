from pathlib import Path
from typing import Any, Optional, Tuple, Union
from ...geometry.object import MeshObject

def export_step(
    model: MeshObject,
    file_path: Union[str, Path],
    sew: bool = ...,
    tolerance: float = ...,
    **kwargs: Any,
) -> Path: ...

def export_step_to_bytes(
    model: MeshObject,
    sew: bool = ...,
    tolerance: float = ...,
    **kwargs: Any,
) -> bytes: ...

def load_step(
    file_path: Union[str, Path],
    name: Optional[str] = ...,
    color: Tuple[int, int, int, int] = ...,
    mesh_resolution: Union[int, Tuple[int, int, int]] = ...,
    **kwargs: Any,
) -> MeshObject: ...

def load_step_from_bytes(
    data: bytes,
    name: str = ...,
    color: Tuple[int, int, int, int] = ...,
    mesh_resolution: Union[int, Tuple[int, int, int]] = ...,
    **kwargs: Any,
) -> MeshObject: ...
