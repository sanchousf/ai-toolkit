"""
Composite / Custom-Lambda Noise Generator (2D & 3D).

Combines a list of NoiseGenerator instances using a user-provided lambda/callable
(or weighted sum), or applies a custom transformation function over a single noise.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Sequence, Union

import numpy as np

from .base import NoiseGenerator, NoiseOutput, NumericInput


class CompositeNoise(NoiseGenerator):
    """
    Combines one or more NoiseGenerator instances via a custom lambda/callable
    (or optional weights).

    Examples:
        # Combine two noises with a lambda:
        terrain = CompositeNoise(
            generators=[FBMNoise(frequency=0.05), VoronoiNoise(frequency=0.08, mode="crack")],
            combiner=lambda height, crack: height * 4.0 - crack * 2.5,
        )

        # Apply a custom shaping function over a single noise:
        terraced = CompositeNoise(
            generators=PerlinNoise(frequency=0.05),
            combiner=lambda n: np.floor(n * 4.0) / 4.0,
        )

        # Coordinate-aware combiner (pass_coords=True):
        radial_masked = CompositeNoise(
            generators=[PerlinNoise(frequency=0.05)],
            combiner=lambda n, x, y: n * np.exp(-0.0005 * (x * x + y * y)),
            pass_coords=True,
        )
    """

    def __init__(
        self,
        generators: Union[NoiseGenerator, Sequence[NoiseGenerator]],
        combiner: Optional[Callable[..., Any]] = None,
        weights: Optional[Sequence[float]] = None,
        pass_coords: bool = False,
        frequency: float = 1.0,
        amplitude: float = 1.0,
        offset: float = 0.0,
        scale: Optional[float] = None,
    ):
        super().__init__(
            seed=0,
            frequency=frequency,
            amplitude=amplitude,
            offset=offset,
            scale=scale,
        )
        if isinstance(generators, NoiseGenerator):
            gen_list: List[NoiseGenerator] = [generators]
        else:
            gen_list = list(generators)

        if len(gen_list) == 0:
            raise ValueError("CompositeNoise requires at least one NoiseGenerator.")
        for g in gen_list:
            if not isinstance(g, NoiseGenerator):
                raise TypeError(f"Expected NoiseGenerator instance, got {type(g).__name__}.")

        self.generators: List[NoiseGenerator] = gen_list
        self.combiner: Optional[Callable[..., Any]] = combiner
        self.pass_coords: bool = bool(pass_coords)

        if weights is not None:
            w_list = [float(w) for w in weights]
            if len(w_list) != len(gen_list):
                raise ValueError(
                    f"Length of 'weights' ({len(w_list)}) must match length of 'generators' ({len(gen_list)})."
                )
            self.weights: Optional[List[float]] = w_list
        else:
            self.weights = None

    def _combine(
        self,
        values: List[np.ndarray],
        coords: tuple[np.ndarray, ...],
        target_shape: tuple[int, ...],
    ) -> np.ndarray:
        if self.combiner is not None:
            raw = self.combiner(*values, *coords) if self.pass_coords else self.combiner(*values)
            arr = np.asarray(raw, dtype=np.float64)
            if arr.shape != target_shape:
                arr = np.broadcast_to(arr, target_shape).copy()
            return arr

        total = np.zeros(target_shape, dtype=np.float64)
        if self.weights is not None:
            for w, v in zip(self.weights, values):
                total += w * v
        else:
            for v in values:
                total += v
        return total

    def generate2d(self, x: NumericInput, y: NumericInput) -> NoiseOutput:
        x_arr, y_arr, is_scalar = self._prepare_2d(x, y)
        xs = x_arr * self.frequency
        ys = y_arr * self.frequency

        values = [np.asarray(g.generate2d(xs, ys), dtype=np.float64) for g in self.generators]
        combined = self._combine(values, (xs, ys), xs.shape)
        return self._finalize(combined, is_scalar)

    def generate3d(self, x: NumericInput, y: NumericInput, z: NumericInput) -> NoiseOutput:
        x_arr, y_arr, z_arr, is_scalar = self._prepare_3d(x, y, z)
        xs = x_arr * self.frequency
        ys = y_arr * self.frequency
        zs = z_arr * self.frequency

        values = [np.asarray(g.generate3d(xs, ys, zs), dtype=np.float64) for g in self.generators]
        combined = self._combine(values, (xs, ys, zs), xs.shape)
        return self._finalize(combined, is_scalar)


__all__ = ["CompositeNoise"]
