from __future__ import annotations
from typing import Any, Optional, Sequence, Tuple, Union
from ..geometry.enums import OriginMode
from ..noise_generator.base import NoiseGenerator
from ..primitives.heightfield import HeightCallable, HeightfieldModel

class TerrainModel(HeightfieldModel):
    def __init__(
        self,
        noise: Optional[Union[NoiseGenerator, HeightCallable]] = ...,
        mode: str = ...,
        radius: float = ...,
        inner_radius: float = ...,
        length: float = ...,
        width: float = ...,
        height: float = ...,
        noise_amplitude: float = ...,
        crater_depth: float = ...,
        crater_radius: float = ...,
        edge_falloff: float = ...,
        radial_segments: int = ...,
        angular_segments: int = ...,
        nx: int = ...,
        ny: int = ...,
        seed: int = ...,
        min_thickness: float = ...,
        extra_height_fn: Optional[HeightCallable] = ...,
        origin_mode: Union[OriginMode, str] = ...,
        color: Tuple[int, int, int, int] = ...,
        name: Optional[str] = ...,
        user_data: Any = ...,
    ) -> None: ...
    @property
    def noise(self) -> Union[NoiseGenerator, HeightCallable]: ...
    @noise.setter
    def noise(self, value: Union[NoiseGenerator, HeightCallable]) -> None: ...

__all__: Sequence[str]
