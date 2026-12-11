"""
Abstract Base Class for Procedural 2D & 3D Noise Generators.

All noise generators inherit from NoiseGenerator and override `generate2d(x, y)`
and `generate3d(x, y, z)`. The base class provides:
- Unified `generate(x, y, z=None)` dispatcher
- CamelCase aliases `generate2D` and `generate3D`
- Direct callable support `noise(x, y)` / `noise(x, y, z)` (directly compatible with HeightfieldModel `height_fn`)
- Common `seed`, `frequency` (or `scale`), `amplitude`, and `offset` controls
- Vectorized numpy array and scalar float input handling
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Optional, Tuple, Union

import numpy as np

NumericInput = Union[float, int, np.ndarray]
NoiseOutput = Union[float, np.ndarray]


def _fade(t: np.ndarray) -> np.ndarray:
    """Ken Perlin's quintic smoothstep curve: 6t^5 - 15t^4 + 10t^3."""
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Linear interpolation between a and b by t."""
    return a + t * (b - a)


def _make_perm_table(seed: int) -> np.ndarray:
    """Generate a deterministic 512-entry doubled permutation table for lattice hashing."""
    rng = np.random.default_rng(int(seed))
    p = np.arange(256, dtype=np.int32)
    rng.shuffle(p)
    return np.concatenate([p, p])


class NoiseGenerator(ABC):
    """
    Abstract base class for deterministic 2D and 3D procedural noise generators.

    Subclasses implement `_sample2d(x, y)` and `_sample3d(x, y, z)` on scaled float64
    numpy arrays, or override `generate2d` / `generate3d` directly.
    """

    def __init__(
        self,
        seed: int = 42,
        frequency: float = 1.0,
        amplitude: float = 1.0,
        offset: float = 0.0,
        scale: Optional[float] = None,
    ):
        """
        Args:
            seed: Deterministic integer random seed.
            frequency: Spatial frequency multiplier applied to input coordinates (default: 1.0).
            amplitude: Output value multiplier (default: 1.0).
            offset: Constant value added to output after amplitude scaling (default: 0.0).
            scale: Optional spatial wavelength (if given, overrides frequency as 1.0 / scale).
        """
        self.seed: int = int(seed)
        if scale is not None:
            s = float(scale)
            if abs(s) < 1e-12:
                raise ValueError("NoiseGenerator 'scale' must be non-zero.")
            self.frequency: float = 1.0 / s
        else:
            self.frequency = float(frequency)
        self.amplitude: float = float(amplitude)
        self.offset: float = float(offset)

    @staticmethod
    def _prepare_2d(x: NumericInput, y: NumericInput) -> Tuple[np.ndarray, np.ndarray, bool]:
        is_scalar = np.ndim(x) == 0 and np.ndim(y) == 0
        x_arr, y_arr = np.broadcast_arrays(
            np.asarray(x, dtype=np.float64),
            np.asarray(y, dtype=np.float64),
        )
        return x_arr, y_arr, is_scalar

    @staticmethod
    def _prepare_3d(
        x: NumericInput,
        y: NumericInput,
        z: NumericInput,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        is_scalar = np.ndim(x) == 0 and np.ndim(y) == 0 and np.ndim(z) == 0
        x_arr, y_arr, z_arr = np.broadcast_arrays(
            np.asarray(x, dtype=np.float64),
            np.asarray(y, dtype=np.float64),
            np.asarray(z, dtype=np.float64),
        )
        return x_arr, y_arr, z_arr, is_scalar

    def _finalize(self, values: np.ndarray, is_scalar: bool) -> NoiseOutput:
        out = self.offset + self.amplitude * np.asarray(values, dtype=np.float64)
        if is_scalar:
            return float(out.reshape(-1)[0])
        return out

    @abstractmethod
    def generate2d(self, x: NumericInput, y: NumericInput) -> NoiseOutput:
        """Evaluate 2D noise at coordinates (x, y)."""

    @abstractmethod
    def generate3d(self, x: NumericInput, y: NumericInput, z: NumericInput) -> NoiseOutput:
        """Evaluate 3D noise at coordinates (x, y, z)."""

    # CamelCase aliases matching generate2D / generate3D convention
    def generate2D(self, x: NumericInput, y: NumericInput) -> NoiseOutput:
        """Alias for generate2d(x, y)."""
        return self.generate2d(x, y)

    def generate3D(self, x: NumericInput, y: NumericInput, z: NumericInput) -> NoiseOutput:
        """Alias for generate3d(x, y, z)."""
        return self.generate3d(x, y, z)

    def generate(
        self,
        x: NumericInput,
        y: NumericInput,
        z: Optional[NumericInput] = None,
    ) -> NoiseOutput:
        """Unified dispatcher: evaluates 2D noise when z is None, or 3D noise when z is provided."""
        if z is None:
            return self.generate2d(x, y)
        return self.generate3d(x, y, z)

    def __call__(
        self,
        x: NumericInput,
        y: NumericInput,
        z: Optional[NumericInput] = None,
    ) -> NoiseOutput:
        """Allow any NoiseGenerator to be called directly as height_fn(x, y) or noise(x, y, z)."""
        return self.generate(x, y, z)

    def map(self, fn: Callable[[Any], Any]) -> "NoiseGenerator":
        """Return a CompositeNoise that applies a custom function `fn` over this noise generator."""
        from .composite import CompositeNoise
        return CompositeNoise(generators=[self], combiner=fn)

    def __add__(self, other: Union["NoiseGenerator", float, int]) -> "NoiseGenerator":
        from .composite import CompositeNoise
        if isinstance(other, NoiseGenerator):
            return CompositeNoise(generators=[self, other], combiner=lambda a, b: a + b)
        val = float(other)
        return CompositeNoise(generators=[self], combiner=lambda a: a + val)

    def __radd__(self, other: Union[float, int]) -> "NoiseGenerator":
        return self.__add__(other)

    def __sub__(self, other: Union["NoiseGenerator", float, int]) -> "NoiseGenerator":
        from .composite import CompositeNoise
        if isinstance(other, NoiseGenerator):
            return CompositeNoise(generators=[self, other], combiner=lambda a, b: a - b)
        val = float(other)
        return CompositeNoise(generators=[self], combiner=lambda a: a - val)

    def __mul__(self, other: Union["NoiseGenerator", float, int]) -> "NoiseGenerator":
        from .composite import CompositeNoise
        if isinstance(other, NoiseGenerator):
            return CompositeNoise(generators=[self, other], combiner=lambda a, b: a * b)
        val = float(other)
        return CompositeNoise(generators=[self], combiner=lambda a: a * val)

    def __rmul__(self, other: Union[float, int]) -> "NoiseGenerator":
        return self.__mul__(other)


__all__ = [
    "NumericInput",
    "NoiseOutput",
    "NoiseGenerator",
]
