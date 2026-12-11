"""
Improved Perlin Gradient Noise Generator (2D & 3D).

Vectorized pure-NumPy implementation of Ken Perlin's improved gradient noise
with quintic fade interpolation and deterministic permutation tables.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base import NoiseGenerator, NoiseOutput, NumericInput, _fade, _lerp, _make_perm_table

# 8 unit-length 2D gradients
_GRAD2 = np.array(
    [
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
        [0.70710678, 0.70710678],
        [-0.70710678, 0.70710678],
        [0.70710678, -0.70710678],
        [-0.70710678, -0.70710678],
    ],
    dtype=np.float64,
)

# 12 canonical 3D Perlin edge gradients (padded to 16 for fast bitwise & 15)
_GRAD3 = np.array(
    [
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0],
        [-1.0, 0.0, -1.0],
        [0.0, 1.0, 1.0],
        [0.0, -1.0, 1.0],
        [0.0, 1.0, -1.0],
        [0.0, -1.0, -1.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [0.0, -1.0, 1.0],
        [0.0, -1.0, -1.0],
    ],
    dtype=np.float64,
)


class PerlinNoise(NoiseGenerator):
    """
    Ken Perlin improved gradient noise in 2D and 3D.

    Raw output values lie in approximately [-1.0, 1.0] before applying
    `amplitude` and `offset`.
    """

    def __init__(
        self,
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
        self._perm: np.ndarray = _make_perm_table(self.seed)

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
        aa = p[p[X] + Y] & 7
        ab = p[p[X] + Y + 1] & 7
        ba = p[p[X + 1] + Y] & 7
        bb = p[p[X + 1] + Y + 1] & 7

        g_aa = _GRAD2[aa]
        g_ba = _GRAD2[ba]
        g_ab = _GRAD2[ab]
        g_bb = _GRAD2[bb]

        n00 = g_aa[..., 0] * xf + g_aa[..., 1] * yf
        n10 = g_ba[..., 0] * (xf - 1.0) + g_ba[..., 1] * yf
        n01 = g_ab[..., 0] * xf + g_ab[..., 1] * (yf - 1.0)
        n11 = g_bb[..., 0] * (xf - 1.0) + g_bb[..., 1] * (yf - 1.0)

        nx0 = _lerp(n00, n10, u)
        nx1 = _lerp(n01, n11, u)
        # Scale by sqrt(2) so peak amplitude approaches [-1, 1]
        raw = _lerp(nx0, nx1, v) * 1.4142135623730951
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
        a = p[X] + Y
        aa = p[a] + Z
        ab = p[a + 1] + Z
        b = p[X + 1] + Y
        ba = p[b] + Z
        bb = p[b + 1] + Z

        def _dot(h: np.ndarray, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray) -> np.ndarray:
            g = _GRAD3[h & 15]
            return g[..., 0] * dx + g[..., 1] * dy + g[..., 2] * dz

        n000 = _dot(p[aa], xf, yf, zf)
        n100 = _dot(p[ba], xf - 1.0, yf, zf)
        n010 = _dot(p[ab], xf, yf - 1.0, zf)
        n110 = _dot(p[bb], xf - 1.0, yf - 1.0, zf)
        n001 = _dot(p[aa + 1], xf, yf, zf - 1.0)
        n101 = _dot(p[ba + 1], xf - 1.0, yf, zf - 1.0)
        n011 = _dot(p[ab + 1], xf, yf - 1.0, zf - 1.0)
        n111 = _dot(p[bb + 1], xf - 1.0, yf - 1.0, zf - 1.0)

        nx00 = _lerp(n000, n100, u)
        nx10 = _lerp(n010, n110, u)
        nx01 = _lerp(n001, n101, u)
        nx11 = _lerp(n011, n111, u)

        nxy0 = _lerp(nx00, nx10, v)
        nxy1 = _lerp(nx01, nx11, v)
        raw = _lerp(nxy0, nxy1, w)
        return self._finalize(raw, is_scalar)


__all__ = ["PerlinNoise"]
