from __future__ import annotations
from typing import Optional, Sequence, Tuple
from .base import NoiseGenerator, NoiseOutput, NumericInput

class FBMNoise(NoiseGenerator):
    VALID_VARIANTS: Tuple[str, ...]
    base_noise: NoiseGenerator
    octaves: int
    lacunarity: float
    persistence: float
    variant: str
    normalize: bool
    def __init__(
        self,
        base_noise: Optional[NoiseGenerator] = ...,
        octaves: int = ...,
        lacunarity: float = ...,
        persistence: float = ...,
        variant: str = ...,
        normalize: bool = ...,
        seed: int = ...,
        frequency: float = ...,
        amplitude: float = ...,
        offset: float = ...,
        scale: Optional[float] = ...,
    ) -> None: ...
    def generate2d(self, x: NumericInput, y: NumericInput) -> NoiseOutput: ...
    def generate3d(self, x: NumericInput, y: NumericInput, z: NumericInput) -> NoiseOutput: ...

__all__: Sequence[str]
