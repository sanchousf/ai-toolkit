from __future__ import annotations
from typing import Optional, Sequence, Tuple
from .base import NoiseGenerator, NoiseOutput, NumericInput

class VoronoiNoise(NoiseGenerator):
    VALID_MODES: Tuple[str, ...]
    VALID_METRICS: Tuple[str, ...]
    mode: str
    metric: str
    jitter: float
    crack_width: float
    physical_units: bool
    def __init__(
        self,
        seed: int = ...,
        frequency: float = ...,
        amplitude: float = ...,
        offset: float = ...,
        scale: Optional[float] = ...,
        mode: str = ...,
        metric: str = ...,
        jitter: float = ...,
        crack_width: float = ...,
        physical_units: bool = ...,
    ) -> None: ...
    def generate2d(self, x: NumericInput, y: NumericInput) -> NoiseOutput: ...
    def generate3d(self, x: NumericInput, y: NumericInput, z: NumericInput) -> NoiseOutput: ...

__all__: Sequence[str]
