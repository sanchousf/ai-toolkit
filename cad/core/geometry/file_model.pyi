from pathlib import Path
from typing import Tuple, Optional, List, Union, Sequence, Dict, Any
import numpy as np
from .object import MeshObject
from .object_group import ObjectGroup

class FileModel(MeshObject):
    file_path: Path
    def __init__(
        self,
        file_path: Union[str, Path],
        position: Optional[Union[Sequence[float], np.ndarray]] = None,
        rotation: Optional[Union[Sequence[float], np.ndarray]] = None,
        scale: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        color: Optional[Tuple[int, int, int, int]] = None,
        visible: bool = True,
        name: Optional[str] = None,
        user_data: Any = None,
        **kwargs: Any,
    ) -> None: ...

class FileGroupModel(ObjectGroup, FileModel):
    def __init__(
        self,
        file_path: Optional[Union[str, Path]] = None,
        objects: Optional[List[MeshObject]] = None,
        name: Optional[str] = None,
        position: Optional[Union[Sequence[float], np.ndarray]] = None,
        rotation: Optional[Union[Sequence[float], np.ndarray]] = None,
        scale: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        color: Optional[Tuple[int, int, int, int]] = None,
        visible: bool = True,
        user_data: Any = None,
        **kwargs: Any,
    ) -> None: ...

class MeshFileModel(FileModel):
    is_watertight: bool
    def __init__(
        self,
        file_path: Optional[Union[str, Path]] = None,
        vertices: Optional[np.ndarray] = None,
        faces: Optional[np.ndarray] = None,
        position: Optional[Union[Sequence[float], np.ndarray]] = None,
        rotation: Optional[Union[Sequence[float], np.ndarray]] = None,
        scale: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        color: Optional[Tuple[int, int, int, int]] = None,
        visible: bool = True,
        name: Optional[str] = None,
        user_data: Any = None,
        is_watertight: Optional[bool] = None,
        **kwargs: Any,
    ) -> None: ...

class SceneFileModel(FileGroupModel):
    scene_instance: Optional[Any]
    inner_model: Optional[Any]
    def __init__(
        self,
        file_path: Union[str, Path],
        position: Optional[Union[Sequence[float], np.ndarray]] = None,
        rotation: Optional[Union[Sequence[float], np.ndarray]] = None,
        scale: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        color: Optional[Tuple[int, int, int, int]] = None,
        visible: bool = True,
        name: Optional[str] = None,
        user_data: Any = None,
        scene_params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None: ...

FileObject = FileModel
MeshFileObject = MeshFileModel
SceneModel = SceneFileModel
SceneObject = SceneFileModel
FileGroup = FileGroupModel

__all__ = [
    "FileModel",
    "MeshFileModel",
    "SceneFileModel",
    "FileGroupModel",
    "FileObject",
    "MeshFileObject",
    "SceneModel",
    "SceneObject",
    "FileGroup",
]
