"""
Fractal Brownian Motion (FBM), Ridged Multifractal, and Billow Noise Generator (2D & 3D).

Stacks multiple octaves of any underlying NoiseGenerator (defaulting to PerlinNoise)
with configurable lacunarity, persistence, and normalization.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base import NoiseGenerator, NoiseOutput, NumericInput
from .perlin import PerlinNoise


class FBMNoise(NoiseGenerator):
    """
    Multi-octave Fractal Brownian Motion noise in 2D and 3D.

    Supported `variant` values:
        - "fbm": Standard fractal sum across octaves (natural terrain / clouds).
        - "ridged": Ridged multifractal (`1 - |n|`) producing sharp mountain/stone ridges.
        - "billow": Rounded billowy noise (`|n|`) producing puffy / boulder-like shapes.
    """

    VALID_VARIANTS = ("fbm", "ridged", "billow")

    def __init__(
        self,
        base_noise: Optional[NoiseGenerator] = None,
        octaves: int = 4,
        lacunarity: float = 2.0,
        persistence: float = 0.5,
        variant: str = "fbm",
        normalize: bool = True,
        seed: int = 42,
        frequency: float = 1.0,
        amplitude: float = 1.0,
        offset: float = 0.0,
        scale: Optional[float] = None,
    ):
        super().__init__(
            seed=seed,
            frequency=frequency,
            amplitude=amplitude,
            offset=offset,
            scale=scale,
        )
        v = str(variant).lower().strip()
        if v not in self.VALID_VARIANTS:
            raise ValueError(f"FBMNoise variant must be one of {self.VALID_VARIANTS}, got '{variant}'.")
        self.base_noise: NoiseGenerator = base_noise if base_noise is not None else PerlinNoise(seed=self.seed)
        self.octaves: int = int(max(1, octaves))
        self.lacunarity: float = float(lacunarity)
        self.persistence: float = float(persistence)
        self.variant: str = v
        self.normalize: bool = bool(normalize)

    def _shape_octave(self, val: np.ndarray) -> np.ndarray:
        if self.variant == "ridged":
            r = 1.0 - np.abs(val)
            return r * r
        if self.variant == "billow":
            return np.abs(val)
        return val

    def generate2d(self, x: NumericInput, y: NumericInput) -> NoiseOutput:
        x_arr, y_arr, is_scalar = self._prepare_2d(x, y)
        total = np.zeros_like(x_arr, dtype=np.float64)
        freq = self.frequency
        amp = 1.0
        amp_sum = 0.0

        for _ in range(self.octaves):
            sample = np.asarray(self.base_noise.generate2d(x_arr * freq, y_arr * freq), dtype=np.float64)
            total += amp * self._shape_octave(sample)
            amp_sum += amp
            freq *= self.lacunarity
            amp *= self.persistence

        if self.normalize and amp_sum > 0.0:
            total /= amp_sum
        return self._finalize(total, is_scalar)

    def generate3d(self, x: NumericInput, y: NumericInput, z: NumericInput) -> NoiseOutput:
        x_arr, y_arr, z_arr, is_scalar = self._prepare_3d(x, y, z)
        total = np.zeros_like(x_arr, dtype=np.float64)
        freq = self.frequency
        amp = 1.0
        amp_sum = 0.0

        for _ in range(self.octaves):
            sample = np.asarray(
                self.base_noise.generate3d(x_arr * freq, y_arr * freq, z_arr * freq),
                dtype=np.float64,
            )
            total += amp * self._shape_octave(sample)
            amp_sum += amp
            freq *= self.lacunarity
            amp *= self.persistence

        if self.normalize and amp_sum > 0.0:
            total /= amp_sum
        return self._finalize(total, is_scalar)


__all__ = ["FBMNoise"]
