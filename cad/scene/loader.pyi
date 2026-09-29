from __future__ import annotations
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Type, Union
from .base import BaseScene

class SceneEntry:
    key: str
    display_name: str
    stem: str
    module_name: str
    file_path: Optional[Path]
    factory: Callable[[], BaseScene]
    scene_cls: Optional[Type[BaseScene]]
    code: Optional[str]
    last_mtime: float
    def __init__(
        self,
        key: str,
        display_name: str,
        stem: str,
        module_name: str,
        file_path: Optional[Path],
        factory: Callable[[], BaseScene],
        scene_cls: Optional[Type[BaseScene]] = ...,
        code: Optional[str] = ...,
    ) -> None: ...
    def instantiate(self) -> BaseScene: ...
    def check_and_reload(self) -> bool: ...
    def get_code(self) -> Optional[str]: ...
    def update_code(self, new_code: str) -> BaseScene: ...
    def reload(self) -> BaseScene: ...

def load_scene_from_file(file_path: Union[str, Path]) -> SceneEntry: ...
def load_scene_from_code(code: str, name: str = ..., module_name: Optional[str] = ...) -> SceneEntry: ...

def discover_scenes(
    directories: Optional[Sequence[Union[str, Path]]] = ...,
    explicit_files: Optional[Sequence[Union[str, Path]]] = ...,
) -> Dict[str, SceneEntry]: ...

def resolve_scene(
    scenes: Dict[str, SceneEntry],
    query: Optional[str] = ...,
    default_key: Optional[str] = ...,
) -> Tuple[str, SceneEntry]: ...

class SceneLoader:
    directories: List[Path]
    explicit_files: List[Path]
    scenes: Dict[str, SceneEntry]
    def __init__(
        self,
        directories: Optional[Sequence[Union[str, Path]]] = ...,
        explicit_files: Optional[Sequence[Union[str, Path]]] = ...,
    ) -> None: ...
    def discover(self) -> Dict[str, SceneEntry]: ...
    def load_file(self, file_path: Union[str, Path]) -> SceneEntry: ...
    def resolve(self, query: Optional[str] = ...) -> Tuple[str, SceneEntry]: ...
    load_from_file: Callable[[Union[str, Path]], SceneEntry]
    discover_scenes: Callable[..., Dict[str, SceneEntry]]
    resolve_scene: Callable[..., Tuple[str, SceneEntry]]

__all__: Sequence[str]

