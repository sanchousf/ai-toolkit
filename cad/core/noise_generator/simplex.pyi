from __future__ import annotations
from typing import Optional, Sequence
from .base import NoiseGenerator, NoiseOutput, NumericInput

class SimplexNoise(NoiseGenerator):
    def __init__(
        self,
        seed: int = ...,
        frequency: float = ...,
        amplitude: float = ...,
        offset: float = ...,
        scale: Optional[float] = ...,
    ) -> None: ...
    def generate2d(self, x: NumericInput, y: NumericInput) -> NoiseOutput: ...
    def generate3d(self, x: NumericInput, y: NumericInput, z: NumericInput) -> NoiseOutput: ...

__all__: Sequence[str]
