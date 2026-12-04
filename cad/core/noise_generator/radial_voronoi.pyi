from __future__ import annotations
from typing import Optional, Sequence, Tuple
import numpy as np
from .base import NoiseGenerator, NoiseOutput, NumericInput

class RadialVoronoiNoise(NoiseGenerator):
    VALID_MODES: Tuple[str, ...]
    mode: str
    physical_units: bool
    max_radius: float
    ring_spacing: float
    arc_spacing: float
    include_hub: bool
    hub_jitter: float
    radial_jitter: float
    angular_jitter: float
    center: Tuple[float, float]
    crack_width: float
    z_spacing: Optional[float]
    z_bounds: Tuple[float, float]
    def __init__(
        self,
        max_radius: float = ...,
        ring_spacing: float = ...,
        arc_spacing: Optional[float] = ...,
        ring_radii: Optional[Sequence[float]] = ...,
        ring_counts: Optional[Sequence[int]] = ...,
        include_hub: bool = ...,
        hub_jitter: float = ...,
        radial_jitter: float = ...,
        angular_jitter: float = ...,
        center: Sequence[float] = ...,
        mode: str = ...,
        crack_width: float = ...,
        physical_units: bool = ...,
        z_spacing: Optional[float] = ...,
        z_bounds: Tuple[float, float] = ...,
        seed: int = ...,
        frequency: float = ...,
        amplitude: float = ...,
        offset: float = ...,
        scale: Optional[float] = ...,
    ) -> None: ...
    @property
    def sites(self) -> np.ndarray: ...
    def generate2d(self, x: NumericInput, y: NumericInput) -> NoiseOutput: ...
    def generate3d(self, x: NumericInput, y: NumericInput, z: NumericInput) -> NoiseOutput: ...

__all__: Sequence[str]
