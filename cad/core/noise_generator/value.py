"""
Smooth Lattice Value Noise Generator (2D & 3D).

Assigns deterministic pseudo-random scalar values to integer lattice corners and
smoothly interpolates between them using quintic fade curves.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base import NoiseGenerator, NoiseOutput, NumericInput, _fade, _lerp, _make_perm_table


class ValueNoise(NoiseGenerator):
    """
    Smooth lattice value noise in 2D and 3D.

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
    ):
        super().__init__(
            seed=seed,
            frequency=frequency,
            amplitude=amplitude,
            offset=offset,
            scale=scale,
        )
        self.signed: bool = bool(signed)
        self._perm: np.ndarray = _make_perm_table(self.seed)
        rng = np.random.default_rng(self.seed ^ 0x5A5A5A5A)
        self._values: np.ndarray = rng.uniform(0.0, 1.0, size=256).astype(np.float64)

    def _to_range(self, v01: np.ndarray) -> np.ndarray:
        return (2.0 * v01 - 1.0) if self.signed else v01

    def generate2d(self, x: NumericInput, y: NumericInput) -> NoiseOutput:
        x_arr, y_arr, is_scalar = self._prepare_2d(x, y)
        xs = x_arr * self.frequency
        ys = y_arr * self.frequency

        xi = np.floor(xs).astype(np.int32)
        yi = np.floor(ys).astype(np.int32)
        xf = xs - xi
        yf = ys - yi

        X = xi & 255
        Y = yi & 255

        u = _fade(xf)
        v = _fade(yf)

        p = self._perm
        vals = self._values
        v00 = vals[p[p[X] + Y]]
        v10 = vals[p[p[X + 1] + Y]]
        v01 = vals[p[p[X] + Y + 1]]
        v11 = vals[p[p[X + 1] + Y + 1]]

        nx0 = _lerp(v00, v10, u)
        nx1 = _lerp(v01, v11, u)
        raw = self._to_range(_lerp(nx0, nx1, v))
        return self._finalize(raw, is_scalar)

    def generate3d(self, x: NumericInput, y: NumericInput, z: NumericInput) -> NoiseOutput:
        x_arr, y_arr, z_arr, is_scalar = self._prepare_3d(x, y, z)
        xs = x_arr * self.frequency
        ys = y_arr * self.frequency
        zs = z_arr * self.frequency

        xi = np.floor(xs).astype(np.int32)
        yi = np.floor(ys).astype(np.int32)
        zi = np.floor(zs).astype(np.int32)
        xf = xs - xi
        yf = ys - yi
        zf = zs - zi

        X = xi & 255
        Y = yi & 255
        Z = zi & 255

        u = _fade(xf)
        v = _fade(yf)
        w = _fade(zf)

        p = self._perm
        vals = self._values
        a = p[X] + Y
        aa = p[a] + Z
        ab = p[a + 1] + Z
        b = p[X + 1] + Y
        ba = p[b] + Z
        bb = p[b + 1] + Z

        v000 = vals[p[aa]]
        v100 = vals[p[ba]]
        v010 = vals[p[ab]]
        v110 = vals[p[bb]]
        v001 = vals[p[aa + 1]]
        v101 = vals[p[ba + 1]]
        v011 = vals[p[ab + 1]]
        v111 = vals[p[bb + 1]]

        nx00 = _lerp(v000, v100, u)
        nx10 = _lerp(v010, v110, u)
        nx01 = _lerp(v001, v101, u)
        nx11 = _lerp(v011, v111, u)

        nxy0 = _lerp(nx00, nx10, v)
        nxy1 = _lerp(nx01, nx11, v)
        raw = self._to_range(_lerp(nxy0, nxy1, w))
        return self._finalize(raw, is_scalar)


__all__ = ["ValueNoise"]
