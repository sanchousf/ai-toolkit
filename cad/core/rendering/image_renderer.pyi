from __future__ import annotations
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union
import numpy as np
from PIL import Image
from .camera import FlyingCamera
from ..geometry.object import MeshObject

def compute_camera_fit(
    bbox: Tuple[np.ndarray, np.ndarray, np.ndarray],
    fov_degrees: float,
    aspect: float,
    forward: np.ndarray,
    world_up: Optional[np.ndarray] = ...,
    margin: float = ...,
) -> Tuple[np.ndarray, np.ndarray, float]: ...

def parse_orientation(val: Union[str, Sequence[float]]) -> np.ndarray: ...

def setup_camera_for_scene(
    model: MeshObject,
    camera: FlyingCamera,
    camera_position: Optional[Sequence[float]] = ...,
    camera_orientation: Optional[Union[str, Sequence[float]]] = ...,
    camera_target: Optional[Sequence[float]] = ...,
    aspect: float = ...,
    fov_degrees: Optional[float] = ...,
) -> None: ...

def render_scene_to_file(
    model: MeshObject,
    output_path: Union[str, Path],
    width: int = ...,
    height: int = ...,
    camera_position: Optional[Sequence[float]] = ...,
    camera_orientation: Optional[Union[str, Sequence[float]]] = ...,
    camera_target: Optional[Sequence[float]] = ...,
    fov: float = ...,
    render_mode: str = ...,
    background: Union[str, Tuple[int, int, int, int]] = ...,
    show_bbox: bool = ...,
    supersample: int = ...,
    show_grid: bool = ...,
    show_axes: bool = ...,
) -> Path: ...

__all__: Sequence[str]

