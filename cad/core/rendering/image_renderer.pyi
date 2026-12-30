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

def render_scene_to_image(
    model: MeshObject,
    camera: Optional[FlyingCamera] = ...,
    width: int = ...,
    height: int = ...,
    render_mode: str = ...,
    bg_color: Optional[Tuple[int, int, int, int]] = ...,
    supersample: int = ...,
    light_dir: Optional[np.ndarray] = ...,
    ambient_intensity: float = ...,
    diffuse_intensity: float = ...,
    cull_backfaces: bool = ...,
    show_bbox: bool = ...,
    show_grid: bool = ...,
    show_axes: bool = ...,
    show_bones: bool = ...,
    xray_bones: bool = ...,
    bone_labels: bool = ...,
    bone_axes: bool = ...,
    rig_guides: Optional[Any] = ...,
    show_guides: bool = ...,
    xray_guides: bool = ...,
    guide_labels: bool = ...,
    show_rulers: bool = ...,
    ruler_step: Optional[float] = ...,
    ruler_bbox: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = ...,
    use_opengl: Optional[bool] = ...,
) -> Image.Image: ...

def render_scene_to_file(
    filepath: Union[str, Path],
    model: MeshObject,
    camera: Optional[FlyingCamera] = ...,
    width: int = ...,
    height: int = ...,
    **kwargs: Any,
) -> Path: ...

def render_multiview_to_image(
    model: MeshObject,
    views: Sequence[str] = ...,
    panel_width: int = ...,
    panel_height: int = ...,
    focus_target: Optional[MeshObject] = ...,
    fov_degrees: float = ...,
    **kwargs: Any,
) -> Image.Image: ...

def render_multiview_to_file(
    filepath: Union[str, Path],
    model: MeshObject,
    views: Sequence[str] = ...,
    panel_width: int = ...,
    panel_height: int = ...,
    focus_target: Optional[MeshObject] = ...,
    fov_degrees: float = ...,
    **kwargs: Any,
) -> Path: ...

__all__: Sequence[str]

