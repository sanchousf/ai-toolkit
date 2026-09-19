from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from ..geometry.object import MeshObject
from ..geometry.enums import OriginMode

def get_system_font_directories() -> List[Path]: ...
def get_system_fonts_map() -> Dict[str, str]: ...
def get_available_fonts() -> List[str]: ...
def resolve_font_path(font_name_or_path: Optional[str] = ...) -> Optional[str]: ...

class TextObject(MeshObject):
    text: str
    font_size: float
    depth: float
    def __init__(
        self,
        text: str = ...,
        font_size: float = ...,
        depth: float = ...,
        font_path: Optional[str] = ...,
        origin_mode: Union[OriginMode, str] = ...,
        resolution: Union[int, Tuple[int, int, int]] = ...,
        simplify: bool = ...,
        color: Tuple[int, int, int, int] = ...,
        name: Optional[str] = ...,
        user_data: Any = ...,
    ) -> None: ...
    def construct_mesh(self) -> TextObject: ...
    def sample_sdf(self, points: Union[Sequence[float], np.ndarray]) -> Union[float, np.ndarray]: ...

TextModel = TextObject

__all__: Sequence[str]

