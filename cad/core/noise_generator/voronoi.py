"""
Voronoi / Worley Cellular Noise Generator (2D & 3D).

Infinite-domain vectorized cellular noise using deterministic per-cell spatial hashing
over the 3x3 (2D) or 3x3x3 (3D) integer cell neighborhood. Supports F1, F2,
F2 - F1 (fracture edges), cell_id (flat per-cell value), and smooth crack masks.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

from .base import NoiseGenerator, NoiseOutput, NumericInput
from .white import _hash_u32

_INV_U32 = 1.0 / 4294967295.0


def _cell_hash_2d(cx: np.ndarray, cy: np.ndarray, seed: int, channel: int) -> np.ndarray:
    ux = cx.astype(np.int64).astype(np.uint32)
    uy = cy.astype(np.int64).astype(np.uint32)
    us = np.uint32((seed + channel * 1013904223) & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        h = _hash_u32(ux * np.uint32(374761393) + uy * np.uint32(668265263) + us * np.uint32(2246822519))
    return h.astype(np.float64) * _INV_U32


def _cell_hash_3d(cx: np.ndarray, cy: np.ndarray, cz: np.ndarray, seed: int, channel: int) -> np.ndarray:
    ux = cx.astype(np.int64).astype(np.uint32)
    uy = cy.astype(np.int64).astype(np.uint32)
    uz = cz.astype(np.int64).astype(np.uint32)
    us = np.uint32((seed + channel * 1013904223) & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        h = _hash_u32(
            ux * np.uint32(374761393)
            + uy * np.uint32(668265263)
            + uz * np.uint32(2147483647)
            + us * np.uint32(2246822519)
        )
    return h.astype(np.float64) * _INV_U32


class VoronoiNoise(NoiseGenerator):
    """
    Infinite-domain 2D & 3D Voronoi / Worley cellular noise.

    Supported `mode` values:
        - "f1": Distance to nearest cellular feature point.
        - "f2": Distance to second-nearest cellular feature point.
        - "f2_minus_f1": Distance difference (F2 - F1); zero along cell edges (ideal for stone cracks).
        - "cell_id": Constant deterministic value in [0, 1] per Voronoi cell (ideal for stepped plates).
        - "crack": Smooth crack mask in [0, 1] (1.0 at cell borders, 0.0 inside cells) controlled by `crack_width`.

    Supported `metric` values: "euclidean", "manhattan", "chebyshev".
    """

    VALID_MODES = ("f1", "f2", "f2_minus_f1", "cell_id", "crack", "gaussian")
    VALID_METRICS = ("euclidean", "manhattan", "chebyshev")

    DEFAULT_SHARPNESS_RANGE: Tuple[float, float] = (0.10, 1.80)
    DEFAULT_SHARPNESS_POWER: float = 1.6
    DEFAULT_MASK_OFFSET: float = 0.35
    DEFAULT_MASK_SCALE: float = 1.15
    DEFAULT_MASK_POWER: float = 1.2

    def __init__(
        self,
        seed: int = 42,
        frequency: float = 1.0,
        amplitude: float = 1.0,
        offset: float = 0.0,
        scale: Optional[float] = None,
        mode: str = "f1",
        metric: str = "euclidean",
        jitter: float = 1.0,
        crack_width: float = 0.12,
        physical_units: bool = False,
        sharpness: float = 120.0,
        mask: Optional[NoiseGenerator] = None,
        sharpness_mod: Optional[NoiseGenerator] = None,
        variation: float = 1.0,
        sharpness_range: Tuple[float, float] = DEFAULT_SHARPNESS_RANGE,
        sharpness_power: float = DEFAULT_SHARPNESS_POWER,
        mask_offset: float = DEFAULT_MASK_OFFSET,
        mask_scale: float = DEFAULT_MASK_SCALE,
        mask_power: float = DEFAULT_MASK_POWER,
    ):
        super().__init__(
            seed=seed,
            frequency=frequency,
            amplitude=amplitude,
            offset=offset,
            scale=scale,
        )
        m = str(mode).lower().strip()
        if m not in self.VALID_MODES:
            raise ValueError(f"VoronoiNoise mode must be one of {self.VALID_MODES}, got '{mode}'.")
        mt = str(metric).lower().strip()
        if mt not in self.VALID_METRICS:
            raise ValueError(f"VoronoiNoise metric must be one of {self.VALID_METRICS}, got '{metric}'.")
        self.mode: str = m
        self.metric: str = mt
        self.jitter: float = float(np.clip(jitter, 0.0, 1.0))
        self.crack_width: float = float(max(1e-6, crack_width))
        self.physical_units: bool = bool(physical_units)
        self.sharpness: float = float(max(1e-3, sharpness))
        self.mask: Optional[NoiseGenerator] = mask
        self.sharpness_mod: Optional[NoiseGenerator] = sharpness_mod
        self.variation: float = float(np.clip(variation, 0.0, 1.0))
        self.sharpness_range: Tuple[float, float] = (float(sharpness_range[0]), float(sharpness_range[1]))
        self.sharpness_power: float = float(max(1e-3, sharpness_power))
        self.mask_offset: float = float(mask_offset)
        self.mask_scale: float = float(max(1e-6, mask_scale))
        self.mask_power: float = float(max(1e-3, mask_power))

    def _distance_2d(self, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        if self.metric == "manhattan":
            return np.abs(dx) + np.abs(dy)
        if self.metric == "chebyshev":
            return np.maximum(np.abs(dx), np.abs(dy))
        return np.hypot(dx, dy)

    def _distance_3d(self, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray) -> np.ndarray:
        if self.metric == "manhattan":
            return np.abs(dx) + np.abs(dy) + np.abs(dz)
        if self.metric == "chebyshev":
            return np.maximum(np.maximum(np.abs(dx), np.abs(dy)), np.abs(dz))
        return np.sqrt(dx * dx + dy * dy + dz * dz)

    def _select_output(
        self,
        f1: np.ndarray,
        f2: np.ndarray,
        best_id: np.ndarray,
        k_scale: Union[float, np.ndarray] = 1.0,
    ) -> np.ndarray:
        unit_scale = (1.0 / abs(self.frequency)) if (self.physical_units and abs(self.frequency) > 1e-12) else 1.0
        if self.mode == "f1":
            return f1 * unit_scale
        if self.mode == "f2":
            return f2 * unit_scale
        if self.mode == "f2_minus_f1":
            return (f2 - f1) * unit_scale
        if self.mode == "cell_id":
            return best_id
        if self.mode == "gaussian":
            d = (f2 - f1) * unit_scale
            return np.exp(-(self.sharpness * k_scale) * d * d)
        # "crack": smoothstep mask in [0, 1], 1.0 on fracture bisectors
        edge_dist = 0.5 * (f2 - f1) * unit_scale
        half_w = 0.5 * self.crack_width if self.physical_units else self.crack_width
        t = np.clip(1.0 - edge_dist / max(1e-6, half_w), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    def _finalize_modulated(
        self,
        f1: np.ndarray,
        f2: np.ndarray,
        best_id: np.ndarray,
        coords: tuple,
        is_scalar: bool,
    ) -> NoiseOutput:
        k_scale: Union[float, np.ndarray] = 1.0
        if self.sharpness_mod is not None and self.mode == "gaussian":
            gen = self.sharpness_mod.generate2d if len(coords) == 2 else self.sharpness_mod.generate3d
            mod_k = np.asarray(gen(*coords), dtype=np.float64)
            s = np.clip(0.5 * mod_k + 0.5, 0.0, 1.0)
            k_min, k_max = self.sharpness_range
            k_scale = (1.0 - self.variation) + self.variation * (
                k_min + (k_max - k_min) * np.power(s, self.sharpness_power)
            )

        raw = self._select_output(f1, f2, best_id, k_scale=k_scale)
        if self.mask is not None:
            gen_m = self.mask.generate2d if len(coords) == 2 else self.mask.generate3d
            m_raw = np.asarray(gen_m(*coords), dtype=np.float64)
            m = np.clip((m_raw + self.mask_offset) / self.mask_scale, 0.0, 1.0)
            raw = raw * ((1.0 - self.variation) + self.variation * np.power(m, self.mask_power))
        return self._finalize(raw, is_scalar)

    def generate2d(self, x: NumericInput, y: NumericInput) -> NoiseOutput:
        x_arr, y_arr, is_scalar = self._prepare_2d(x, y)
        xs = x_arr * self.frequency
        ys = y_arr * self.frequency

        ix = np.floor(xs).astype(np.int64)
        iy = np.floor(ys).astype(np.int64)

        f1 = np.full(xs.shape, np.inf, dtype=np.float64)
        f2 = np.full(xs.shape, np.inf, dtype=np.float64)
        best_id = np.zeros(xs.shape, dtype=np.float64)

        center_bias = 0.5 * (1.0 - self.jitter)

        for ox in (-1, 0, 1):
            cx = ix + ox
            for oy in (-1, 0, 1):
                cy = iy + oy
                px = cx + center_bias + self.jitter * _cell_hash_2d(cx, cy, self.seed, 1)
                py = cy + center_bias + self.jitter * _cell_hash_2d(cx, cy, self.seed, 2)
                d = self._distance_2d(px - xs, py - ys)

                closer_f1 = d < f1
                closer_f2 = (~closer_f1) & (d < f2)

                f2 = np.where(closer_f1, f1, np.where(closer_f2, d, f2))
                if self.mode == "cell_id":
                    cid = _cell_hash_2d(cx, cy, self.seed, 3)
                    best_id = np.where(closer_f1, cid, best_id)
                f1 = np.where(closer_f1, d, f1)

        return self._finalize_modulated(f1, f2, best_id, (x_arr, y_arr), is_scalar)

    def generate3d(self, x: NumericInput, y: NumericInput, z: NumericInput) -> NoiseOutput:
        x_arr, y_arr, z_arr, is_scalar = self._prepare_3d(x, y, z)
        xs = x_arr * self.frequency
        ys = y_arr * self.frequency
        zs = z_arr * self.frequency

        ix = np.floor(xs).astype(np.int64)
        iy = np.floor(ys).astype(np.int64)
        iz = np.floor(zs).astype(np.int64)

        f1 = np.full(xs.shape, np.inf, dtype=np.float64)
        f2 = np.full(xs.shape, np.inf, dtype=np.float64)
        best_id = np.zeros(xs.shape, dtype=np.float64)

        center_bias = 0.5 * (1.0 - self.jitter)

        for ox in (-1, 0, 1):
            cx = ix + ox
            for oy in (-1, 0, 1):
                cy = iy + oy
                for oz in (-1, 0, 1):
                    cz = iz + oz
                    px = cx + center_bias + self.jitter * _cell_hash_3d(cx, cy, cz, self.seed, 1)
                    py = cy + center_bias + self.jitter * _cell_hash_3d(cx, cy, cz, self.seed, 2)
                    pz = cz + center_bias + self.jitter * _cell_hash_3d(cx, cy, cz, self.seed, 3)
                    d = self._distance_3d(px - xs, py - ys, pz - zs)

                    closer_f1 = d < f1
                    closer_f2 = (~closer_f1) & (d < f2)

                    f2 = np.where(closer_f1, f1, np.where(closer_f2, d, f2))
                    if self.mode == "cell_id":
                        cid = _cell_hash_3d(cx, cy, cz, self.seed, 4)
                        best_id = np.where(closer_f1, cid, best_id)
                    f1 = np.where(closer_f1, d, f1)

        return self._finalize_modulated(f1, f2, best_id, (x_arr, y_arr, z_arr), is_scalar)


__all__ = ["VoronoiNoise"]
