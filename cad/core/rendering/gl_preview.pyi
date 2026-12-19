from __future__ import annotations
from typing import Any, Optional, Sequence, Tuple
import numpy as np
from .camera import FlyingCamera

HAS_OPENGL: bool

class OpenGLOffscreenRenderer:
    width: int
    height: int
    def __init__(self, width: int = ..., height: int = ...) -> None: ...
    @property
    def is_available(self) -> bool: ...
    def resize(self, width: int, height: int) -> None: ...
    def upload_mesh(self, vertices: np.ndarray, faces: np.ndarray, color: Optional[Tuple[int, int, int, int]] = ...) -> None: ...
    def render(
        self,
        camera: FlyingCamera,
        render_mode: str = ...,
        background_color: Tuple[float, float, float, float] = ...,
        show_bbox: bool = ...,
        bbox: Optional[Tuple[np.ndarray, np.ndarray]] = ...,
        show_grid: bool = ...,
        grid_renderer: Optional[Any] = ...,
        show_axes: bool = ...,
    ) -> Optional[np.ndarray]: ...
    def cleanup(self) -> None: ...

__all__ = ["OpenGLOffscreenRenderer", "HAS_OPENGL"]

