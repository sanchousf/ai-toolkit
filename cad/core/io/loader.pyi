from __future__ import annotations
from pathlib import Path
from typing import Any, List, Optional, Union
from ..geometry.object import MeshObject
from ..geometry.object_group import ObjectGroup

class CADLoader:
    SUPPORTED_FORMATS: List[str]
    @classmethod
    def supported_formats(cls) -> List[str]: ...
    @classmethod
    def load(
        cls,
        file_path: Union[str, Path],
        file_format: Optional[str] = ...,
        **kwargs: Any,
    ) -> Union[MeshObject, ObjectGroup]: ...
    @classmethod
    def load_blend(
        cls,
        file_path: Union[str, Path],
        **kwargs: Any,
    ) -> Union[MeshObject, ObjectGroup]: ...
    @classmethod
    def load_manufacturing_format(
        cls,
        file_path: Union[str, Path],
        **kwargs: Any,
    ) -> Union[MeshObject, ObjectGroup]: ...
    @classmethod
    def load_3mf(
        cls,
        file_path: Union[str, Path],
        **kwargs: Any,
    ) -> Union[MeshObject, ObjectGroup]: ...
    @classmethod
    def load_fbx(
        cls,
        file_path: Union[str, Path],
        **kwargs: Any,
    ) -> Union[MeshObject, ObjectGroup]: ...
    @classmethod
    def load_scene(
        cls,
        file_path: Union[str, Path],
        **kwargs: Any,
    ) -> Union[MeshObject, ObjectGroup]: ...
    @classmethod
    def load_mesh(
        cls,
        file_path: Union[str, Path],
        **kwargs: Any,
    ) -> Union[MeshObject, ObjectGroup]: ...
    @classmethod
    def load_from_bytes(
        cls,
        data: bytes,
        file_format: str,
        name: str = ...,
        **kwargs: Any,
    ) -> Union[MeshObject, ObjectGroup]: ...

__all__ = ["CADLoader"]
