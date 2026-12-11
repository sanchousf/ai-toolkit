"""
Deterministic Spatial White Noise Generator (2D & 3D).

Evaluates a fast, repeatable integer spatial hash on quantized coordinates,
useful for micro-grit, surface grain, and stochastic dithering.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base import NoiseGenerator, NoiseOutput, NumericInput


def _hash_u32(n: np.ndarray) -> np.ndarray:
    """Fast deterministic uint32 avalanche hash (Murmur3 finalizer)."""
    with np.errstate(over="ignore"):
        h = np.asarray(n, dtype=np.uint32)
        h = h ^ (h >> np.uint32(16))
        h = (h * np.uint32(0x85EBCA6B)) & np.uint32(0xFFFFFFFF)
        h = h ^ (h >> np.uint32(13))
        h = (h * np.uint32(0xC2B2AE35)) & np.uint32(0xFFFFFFFF)
        h = h ^ (h >> np.uint32(16))
        return h


class WhiteNoise(NoiseGenerator):
    """
    Deterministic spatial white noise in 2D and 3D.

    Raw output lies in [-1.0, 1.0] (or [0.0, 1.0] when `signed=False`) before
    `amplitude` and `offset`.
    """

    def __init__(
        self,
        seed: int = 42,
        frequency: float = 1.0,
        amplitude: float = 1.0,
        offset: float = 0.0,
        scale: Optional[float] = None,
        signed: bool = True,
        quantize: float = 1e-4,
    ):
        super().__init__(
            seed=seed,
            frequency=frequency,
            amplitude=amplitude,
            offset=offset,
            scale=scale,
        )
        self.signed: bool = bool(signed)
        self.quantize: float = float(max(1e-9, quantize))

    def _to_range(self, h: np.ndarray) -> np.ndarray:
        v01 = h.astype(np.float64) / 4294967295.0
        return (2.0 * v01 - 1.0) if self.signed else v01

    def generate2d(self, x: NumericInput, y: NumericInput) -> NoiseOutput:
        x_arr, y_arr, is_scalar = self._prepare_2d(x, y)
        qx = np.round((x_arr * self.frequency) / self.quantize).astype(np.int64).astype(np.uint32)
        qy = np.round((y_arr * self.frequency) / self.quantize).astype(np.int64).astype(np.uint32)
        seed_u = np.uint32(self.seed & 0xFFFFFFFF)
        with np.errstate(over="ignore"):
            h = _hash_u32(qx * np.uint32(374761393) + qy * np.uint32(668265263) + seed_u * np.uint32(2246822519))
        return self._finalize(self._to_range(h), is_scalar)

    def generate3d(self, x: NumericInput, y: NumericInput, z: NumericInput) -> NoiseOutput:
        x_arr, y_arr, z_arr, is_scalar = self._prepare_3d(x, y, z)
        qx = np.round((x_arr * self.frequency) / self.quantize).astype(np.int64).astype(np.uint32)
        qy = np.round((y_arr * self.frequency) / self.quantize).astype(np.int64).astype(np.uint32)
        qz = np.round((z_arr * self.frequency) / self.quantize).astype(np.int64).astype(np.uint32)
        seed_u = np.uint32(self.seed & 0xFFFFFFFF)
        with np.errstate(over="ignore"):
            h = _hash_u32(
                qx * np.uint32(374761393)
                + qy * np.uint32(668265263)
                + qz * np.uint32(2147483647)
                + seed_u * np.uint32(2246822519)
            )
        return self._finalize(self._to_range(h), is_scalar)


__all__ = ["WhiteNoise"]
