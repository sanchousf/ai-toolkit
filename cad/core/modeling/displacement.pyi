from __future__ import annotations
from typing import Any, Callable, Optional, Sequence, Tuple, Union
import numpy as np
from ..geometry.object import MeshObject
from ..noise_generator.base import NoiseGenerator

DisplacementSource = Union[NoiseGenerator, np.ndarray, Callable[..., Any]]

def displace_mesh(
    source: MeshObject,
    displacement: DisplacementSource,
    amplitude: float = ...,
    midlevel: float = ...,
    mapping: str = ...,
    uv_scale: Union[float, Tuple[float, float]] = ...,
    uv_offset: Tuple[float, float] = ...,
    tile: bool = ...,
    triplanar_sharpness: float = ...,
    direction: Optional[Sequence[float]] = ...,
    mask_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], Any]] = ...,
    keep_flat_bottom: bool = ...,
    flat_bottom_fade: float = ...,
    subdivide_iterations: int = ...,
    max_edge_length: Optional[float] = ...,
    subdivide_method: str = ...,
    copy_object: bool = ...,
    name: Optional[str] = ...,
) -> MeshObject: ...

__all__: Sequence[str]
