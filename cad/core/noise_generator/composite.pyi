from __future__ import annotations
from typing import Any, Callable, List, Optional, Sequence, Union
from .base import NoiseGenerator, NoiseOutput, NumericInput

class CompositeNoise(NoiseGenerator):
    generators: List[NoiseGenerator]
    combiner: Optional[Callable[..., Any]]
    weights: Optional[List[float]]
    pass_coords: bool
    def __init__(
        self,
        generators: Union[NoiseGenerator, Sequence[NoiseGenerator]],
        combiner: Optional[Callable[..., Any]] = ...,
        weights: Optional[Sequence[float]] = ...,
        pass_coords: bool = ...,
        frequency: float = ...,
        amplitude: float = ...,
        offset: float = ...,
        scale: Optional[float] = ...,
    ) -> None: ...
    def generate2d(self, x: NumericInput, y: NumericInput) -> NoiseOutput: ...
    def generate3d(self, x: NumericInput, y: NumericInput, z: NumericInput) -> NoiseOutput: ...

__all__: Sequence[str]
