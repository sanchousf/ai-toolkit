from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Callable, Optional, Sequence, Union
import numpy as np

NumericInput = Union[float, int, np.ndarray]
NoiseOutput = Union[float, np.ndarray]

class NoiseGenerator(ABC):
    seed: int
    frequency: float
    amplitude: float
    offset: float
    def __init__(
        self,
        seed: int = ...,
        frequency: float = ...,
        amplitude: float = ...,
        offset: float = ...,
        scale: Optional[float] = ...,
    ) -> None: ...
    @abstractmethod
    def generate2d(self, x: NumericInput, y: NumericInput) -> NoiseOutput: ...
    @abstractmethod
    def generate3d(self, x: NumericInput, y: NumericInput, z: NumericInput) -> NoiseOutput: ...
    def generate2D(self, x: NumericInput, y: NumericInput) -> NoiseOutput: ...
    def generate3D(self, x: NumericInput, y: NumericInput, z: NumericInput) -> NoiseOutput: ...
    def generate(
        self,
        x: NumericInput,
        y: NumericInput,
        z: Optional[NumericInput] = ...,
    ) -> NoiseOutput: ...
    def __call__(
        self,
        x: NumericInput,
        y: NumericInput,
        z: Optional[NumericInput] = ...,
    ) -> NoiseOutput: ...
    def map(self, fn: Callable[[Any], Any]) -> NoiseGenerator: ...
    def __add__(self, other: Union[NoiseGenerator, float, int]) -> NoiseGenerator: ...
    def __radd__(self, other: Union[float, int]) -> NoiseGenerator: ...
    def __sub__(self, other: Union[NoiseGenerator, float, int]) -> NoiseGenerator: ...
    def __mul__(self, other: Union[NoiseGenerator, float, int]) -> NoiseGenerator: ...
    def __rmul__(self, other: Union[float, int]) -> NoiseGenerator: ...

__all__: Sequence[str]
