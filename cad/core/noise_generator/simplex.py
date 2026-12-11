"""
Simplex Gradient Noise Generator (2D & 3D).

Vectorized pure-NumPy implementation of 2D triangular-lattice and 3D tetrahedral-lattice
Simplex noise with isotropic falloff and minimal directional grid artifacts.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .base import NoiseGenerator, NoiseOutput, NumericInput, _make_perm_table

_F2 = 0.5 * (math.sqrt(3.0) - 1.0)
_G2 = (3.0 - math.sqrt(3.0)) / 6.0
_F3 = 1.0 / 3.0
_G3 = 1.0 / 6.0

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
    ],
    dtype=np.float64,
)


class SimplexNoise(NoiseGenerator):
    """
    2D & 3D Simplex gradient noise.

    Produces smoother, more isotropic organic patterns than grid-aligned Perlin noise.
    Raw output lies in approximately [-1.0, 1.0] before `amplitude` and `offset`.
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
        self._perm_mod12: np.ndarray = self._perm % 12

    def generate2d(self, x: NumericInput, y: NumericInput) -> NoiseOutput:
        x_arr, y_arr, is_scalar = self._prepare_2d(x, y)
        xin = x_arr * self.frequency
        yin = y_arr * self.frequency

        s = (xin + yin) * _F2
        i = np.floor(xin + s).astype(np.int32)
        j = np.floor(yin + s).astype(np.int32)
        t = (i + j) * _G2
        x0 = xin - (i - t)
        y0 = yin - (j - t)

        i1 = (x0 > y0).astype(np.int32)
        j1 = 1 - i1

        x1 = x0 - i1 + _G2
        y1 = y0 - j1 + _G2
        x2 = x0 - 1.0 + 2.0 * _G2
        y2 = y0 - 1.0 + 2.0 * _G2

        ii = i & 255
        jj = j & 255
        p = self._perm
        pm12 = self._perm_mod12

        gi0 = pm12[ii + p[jj]]
        gi1 = pm12[ii + i1 + p[jj + j1]]
        gi2 = pm12[ii + 1 + p[jj + 1]]

        t0 = 0.5 - x0 * x0 - y0 * y0
        n0 = np.where(
            t0 > 0.0,
            (t0 ** 4) * (_GRAD3[gi0, 0] * x0 + _GRAD3[gi0, 1] * y0),
            0.0,
        )

        t1 = 0.5 - x1 * x1 - y1 * y1
        n1 = np.where(
            t1 > 0.0,
            (t1 ** 4) * (_GRAD3[gi1, 0] * x1 + _GRAD3[gi1, 1] * y1),
            0.0,
        )

        t2 = 0.5 - x2 * x2 - y2 * y2
        n2 = np.where(
            t2 > 0.0,
            (t2 ** 4) * (_GRAD3[gi2, 0] * x2 + _GRAD3[gi2, 1] * y2),
            0.0,
        )

        raw = 70.0 * (n0 + n1 + n2)
        return self._finalize(raw, is_scalar)

    def generate3d(self, x: NumericInput, y: NumericInput, z: NumericInput) -> NoiseOutput:
        x_arr, y_arr, z_arr, is_scalar = self._prepare_3d(x, y, z)
        xin = x_arr * self.frequency
        yin = y_arr * self.frequency
        zin = z_arr * self.frequency

        s = (xin + yin + zin) * _F3
        i = np.floor(xin + s).astype(np.int32)
        j = np.floor(yin + s).astype(np.int32)
        k = np.floor(zin + s).astype(np.int32)
        t = (i + j + k) * _G3
        x0 = xin - (i - t)
        y0 = yin - (j - t)
        z0 = zin - (k - t)

        # Determine which of the 6 tetrahedra contains (x0, y0, z0)
        c_xy = x0 >= y0
        c_yz = y0 >= z0
        c_xz = x0 >= z0

        i1 = (c_xy & c_xz).astype(np.int32)
        j1 = ((~c_xy) & c_yz).astype(np.int32)
        k1 = ((~c_xz) & (~c_yz)).astype(np.int32)

        i2 = (c_xy | c_xz).astype(np.int32)
        j2 = ((~c_xy) | c_yz).astype(np.int32)
        k2 = ((~c_xz) | (~c_yz)).astype(np.int32)

        x1 = x0 - i1 + _G3
        y1 = y0 - j1 + _G3
        z1 = z0 - k1 + _G3

        x2 = x0 - i2 + 2.0 * _G3
        y2 = y0 - j2 + 2.0 * _G3
        z2 = z0 - k2 + 2.0 * _G3

        x3 = x0 - 1.0 + 3.0 * _G3
        y3 = y0 - 1.0 + 3.0 * _G3
        z3 = z0 - 1.0 + 3.0 * _G3

        ii = i & 255
        jj = j & 255
        kk = k & 255
        p = self._perm
        pm12 = self._perm_mod12

        gi0 = pm12[ii + p[jj + p[kk]]]
        gi1 = pm12[ii + i1 + p[jj + j1 + p[kk + k1]]]
        gi2 = pm12[ii + i2 + p[jj + j2 + p[kk + k2]]]
        gi3 = pm12[ii + 1 + p[jj + 1 + p[kk + 1]]]

        def _contrib(gi: np.ndarray, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray) -> np.ndarray:
            tc = 0.6 - dx * dx - dy * dy - dz * dz
            dot = _GRAD3[gi, 0] * dx + _GRAD3[gi, 1] * dy + _GRAD3[gi, 2] * dz
            return np.where(tc > 0.0, (tc ** 4) * dot, 0.0)

        n0 = _contrib(gi0, x0, y0, z0)
        n1 = _contrib(gi1, x1, y1, z1)
        n2 = _contrib(gi2, x2, y2, z2)
        n3 = _contrib(gi3, x3, y3, z3)

        raw = 32.0 * (n0 + n1 + n2 + n3)
        return self._finalize(raw, is_scalar)


__all__ = ["SimplexNoise"]
