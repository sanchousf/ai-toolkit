"""
Noise-Driven Terrain Preset.

Provides TerrainModel: a closed polar/Cartesian terrain solid driven by any NoiseGenerator
(Perlin, Simplex, Voronoi, FBM, CompositeNoise, etc.).
"""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple, Union

import numpy as np

from ..common.constants import MIN_DIMENSION
from ..geometry.enums import OriginMode
from ..noise_generator.base import NoiseGenerator
from ..noise_generator.fbm import FBMNoise
from ..noise_generator.perlin import PerlinNoise
from ..primitives.heightfield import HeightCallable, HeightfieldModel, _eval_height_fn


class TerrainModel(HeightfieldModel):
    """
    Closed, watertight 2-manifold terrain / diorama slab driven by any NoiseGenerator.

    Accepts any `NoiseGenerator` (e.g. `PerlinNoise`, `SimplexNoise`, `VoronoiNoise`,
    `FBMNoise`, or a multi-frequency `CompositeNoise`) and evaluates it over either a
    circular/annular `"polar"` deck or a rectangular `"cartesian"` tile.
    """

    def __init__(
        self,
        noise: Optional[Union[NoiseGenerator, HeightCallable]] = None,
        mode: str = "polar",
        radius: float = 60.0,
        inner_radius: float = 0.0,
        length: float = 100.0,
        width: float = 100.0,
        height: float = 14.0,
        noise_amplitude: float = 1.0,
        crater_depth: float = 0.0,
        crater_radius: float = 0.0,
        edge_falloff: float = 0.0,
        radial_segments: int = 36,
        angular_segments: int = 96,
        nx: int = 64,
        ny: int = 64,
        seed: int = 42,
        min_thickness: float = 1.0,
        extra_height_fn: Optional[HeightCallable] = None,
        origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
        color: Tuple[int, int, int, int] = (140, 136, 130, 255),
        name: Optional[str] = None,
        user_data: Any = None,
    ):
        self._terrain_height: float = float(max(MIN_DIMENSION, height))
        self._noise_amplitude: float = float(noise_amplitude)
        self._crater_depth: float = float(crater_depth)
        self._crater_radius: float = float(max(0.0, crater_radius))
        self._edge_falloff: float = float(max(0.0, edge_falloff))
        self._seed: int = int(seed)
        self._extra_height_fn: Optional[HeightCallable] = extra_height_fn

        if noise is None:
            self._noise: Union[NoiseGenerator, HeightCallable] = FBMNoise(
                base_noise=PerlinNoise(seed=self._seed),
                octaves=4,
                lacunarity=2.0,
                persistence=0.5,
                frequency=0.05,
                amplitude=3.0,
            )
        else:
            self._noise = noise

        super().__init__(
            height_fn=self._terrain_height_fn,
            mode=mode,
            length=length,
            width=width,
            nx=nx,
            ny=ny,
            radius=radius,
            inner_radius=inner_radius,
            radial_segments=radial_segments,
            angular_segments=angular_segments,
            base_height=self._terrain_height,
            z_bottom=0.0,
            min_thickness=min_thickness,
            origin_mode=origin_mode,
            color=color,
            name=name or "Terrain",
            user_data=user_data,
        )

    @property
    def noise(self) -> Union[NoiseGenerator, HeightCallable]:
        return self._noise

    @noise.setter
    def noise(self, value: Union[NoiseGenerator, HeightCallable]) -> None:
        self._noise = value
        if getattr(self, "_init_done", False):
            self.construct_mesh()

    def _terrain_height_fn(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)

        if isinstance(self._noise, NoiseGenerator):
            n_val = np.asarray(self._noise.generate2d(x_arr, y_arr), dtype=np.float64)
        else:
            n_val = _eval_height_fn(self._noise, x_arr, y_arr)

        if self._edge_falloff > 1e-6:
            if self._mode == "polar":
                dist_from_edge = np.maximum(0.0, self._radius - np.hypot(x_arr, y_arr))
            else:
                dx_edge = np.maximum(0.0, self._length * 0.5 - np.abs(x_arr))
                dy_edge = np.maximum(0.0, self._width * 0.5 - np.abs(y_arr))
                dist_from_edge = np.minimum(dx_edge, dy_edge)
            t = np.clip(dist_from_edge / self._edge_falloff, 0.0, 1.0)
            falloff_mask = t * t * (3.0 - 2.0 * t)
            n_val = n_val * falloff_mask

        z = self._terrain_height + self._noise_amplitude * n_val

        if abs(self._crater_depth) > 1e-6 and self._crater_radius > 1e-6:
            r = np.hypot(x_arr, y_arr)
            u = np.clip(r / self._crater_radius, 0.0, 1.0)
            bowl = 0.5 * (1.0 + np.cos(math.pi * u))
            z = z - self._crater_depth * bowl

        if self._extra_height_fn is not None:
            z = z + _eval_height_fn(self._extra_height_fn, x_arr, y_arr)

        return z


__all__ = ["TerrainModel"]
