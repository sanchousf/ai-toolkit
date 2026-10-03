from __future__ import annotations
from pathlib import Path
from typing import Any, List, Optional, Sequence, Union
import trimesh
from ..geometry.object import MeshObject
from ..modeling.sketch import Sketch2D

class CADExporter:
    SUPPORTED_3D_FORMATS: List[str]
    SUPPORTED_2D_FORMATS: List[str]
    @classmethod
    def supported_formats(cls) -> List[str]: ...
    @classmethod
    def export(
        cls,
        model: Union[MeshObject, Sketch2D, trimesh.Trimesh, Any],
        file_path: Union[str, Path],
        file_format: Optional[str] = ...,
        **kwargs: Any,
    ) -> Path: ...
    @classmethod
    def export_bytes(
        cls,
        model: Union[MeshObject, Sketch2D, trimesh.Trimesh, Any],
        file_format: str = ...,
        **kwargs: Any,
    ) -> bytes: ...
    @classmethod
    def export_to_bytes(
        cls,
        model: Union[MeshObject, Sketch2D, trimesh.Trimesh, Any],
        file_format: str = ...,
        **kwargs: Any,
    ) -> bytes: ...

__all__ = ["CADExporter"]

