"""
3D Vector and Coordinate Axis Utilities.
Provides Vector3 representation, unit axis constants (Axis.X, Axis.Y, Axis.Z, UP, DOWN, etc.),
and versatile coercion from tuples, arrays, and string aliases.
"""

from __future__ import annotations
import math
import os
import sys
from typing import Tuple, Sequence, Union, Optional, Any
import numpy as np


class Vector3(tuple):
    """
    Immutable, high-performance 3D Euclidean Vector.
    Inherits from tuple for zero-overhead unpacking and hashing,
    while providing vector math, numpy interop, and unit axis constants.
    """
    __slots__ = ()

    # Unit axis class attributes (assigned below class definition)
    ZERO: Vector3
    ONE: Vector3
    X: Vector3
    Y: Vector3
    Z: Vector3
    UP: Vector3
    DOWN: Vector3
    RIGHT: Vector3
    LEFT: Vector3
    FORWARD: Vector3
    BACK: Vector3

    def __new__(cls, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Vector3:
        return super().__new__(cls, (float(x), float(y), float(z)))

    def __reduce__(self):
        return (Vector3, (self[0], self[1], self[2]))

    @property
    def x(self) -> float:
        return self[0]

    @property
    def y(self) -> float:
        return self[1]

    @property
    def z(self) -> float:
        return self[2]

    def __repr__(self) -> str:
        return f"Vector3({self[0]:g}, {self[1]:g}, {self[2]:g})"

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        return np.array([self[0], self[1], self[2]], dtype=dtype or np.float32)

    def to_np_array(self, dtype=np.float32) -> np.ndarray:
        """Convert Vector3 to a 1D NumPy array."""
        return np.array([self[0], self[1], self[2]], dtype=dtype)

    def to_numpy(self, dtype=np.float32) -> np.ndarray:
        """Alias for to_np_array."""
        return self.to_np_array(dtype=dtype)

    def to_array(self, dtype=np.float32) -> np.ndarray:
        """Alias for to_np_array."""
        return self.to_np_array(dtype=dtype)

    def as_array(self, dtype=np.float32) -> np.ndarray:
        """Alias for to_np_array."""
        return self.to_np_array(dtype=dtype)

    def as_numpy(self, dtype=np.float32) -> np.ndarray:
        """Alias for to_np_array."""
        return self.to_np_array(dtype=dtype)

    @property
    def numpy(self) -> np.ndarray:
        """NumPy array representation (float32)."""
        return self.to_np_array()

    @property
    def array(self) -> np.ndarray:
        """NumPy array representation (float32)."""
        return self.to_np_array()

    def to_tuple(self) -> Tuple[float, float, float]:
        return (self[0], self[1], self[2])

    def __add__(self, other: Union[Vector3, Sequence[float]]) -> Vector3:
        if isinstance(other, (tuple, list, np.ndarray, Vector3)) and len(other) == 3:
            return Vector3(self[0] + other[0], self[1] + other[1], self[2] + other[2])
        return NotImplemented

    def __radd__(self, other: Sequence[float]) -> Vector3:
        return self.__add__(other)

    def __sub__(self, other: Union[Vector3, Sequence[float]]) -> Vector3:
        if isinstance(other, (tuple, list, np.ndarray, Vector3)) and len(other) == 3:
            return Vector3(self[0] - other[0], self[1] - other[1], self[2] - other[2])
        return NotImplemented

    def __rsub__(self, other: Sequence[float]) -> Vector3:
        if isinstance(other, (tuple, list, np.ndarray, Vector3)) and len(other) == 3:
            return Vector3(other[0] - self[0], other[1] - self[1], other[2] - self[2])
        return NotImplemented

    def __neg__(self) -> Vector3:
        return Vector3(-self[0], -self[1], -self[2])

    def __mul__(self, scalar: Union[int, float]) -> Vector3:
        if isinstance(scalar, (int, float)):
            return Vector3(self[0] * scalar, self[1] * scalar, self[2] * scalar)
        return NotImplemented

    def __rmul__(self, scalar: Union[int, float]) -> Vector3:
        return self.__mul__(scalar)

    def __truediv__(self, scalar: Union[int, float]) -> Vector3:
        if isinstance(scalar, (int, float)):
            if scalar == 0:
                raise ZeroDivisionError("Cannot divide Vector3 by zero")
            inv = 1.0 / scalar
            return Vector3(self[0] * inv, self[1] * inv, self[2] * inv)
        return NotImplemented

    def length(self) -> float:
        return math.sqrt(self[0] * self[0] + self[1] * self[1] + self[2] * self[2])

    @property
    def magnitude(self) -> float:
        return self.length()

    def length_squared(self) -> float:
        return self[0] * self[0] + self[1] * self[1] + self[2] * self[2]

    def normalized(self) -> Vector3:
        l = self.length()
        if l < 1e-12:
            return Vector3(0.0, 0.0, 0.0)
        inv = 1.0 / l
        return Vector3(self[0] * inv, self[1] * inv, self[2] * inv)

    def dot(self, other: Union[Vector3, Sequence[float]]) -> float:
        return self[0] * other[0] + self[1] * other[1] + self[2] * other[2]

    def cross(self, other: Union[Vector3, Sequence[float]]) -> Vector3:
        return Vector3(
            self[1] * other[2] - self[2] * other[1],
            self[2] * other[0] - self[0] * other[2],
            self[0] * other[1] - self[1] * other[0],
        )

    @classmethod
    def from_any(cls, v: Any) -> Vector3:
        return Axis.to_vector(v)


# Static Unit Vector Constants
Vector3.ZERO = Vector3(0.0, 0.0, 0.0)
Vector3.ONE = Vector3(1.0, 1.0, 1.0)
Vector3.X = Vector3(1.0, 0.0, 0.0)
Vector3.Y = Vector3(0.0, 1.0, 0.0)
Vector3.Z = Vector3(0.0, 0.0, 1.0)
Vector3.UP = Vector3.Z
Vector3.DOWN = Vector3(0.0, 0.0, -1.0)
Vector3.RIGHT = Vector3.X
Vector3.LEFT = Vector3(-1.0, 0.0, 0.0)
Vector3.FORWARD = Vector3.Y
Vector3.BACK = Vector3(0.0, -1.0, 0.0)


class Axis:
    """
    Standard Cartesian Coordinate Axes and Unit Direction Vector Aliases.
    Provides standard base unit vectors (X, Y, Z, UP, DOWN, etc.) and
    conversion helpers from strings, tuples, or arrays.
    """
    X: Vector3 = Vector3.X
    Y: Vector3 = Vector3.Y
    Z: Vector3 = Vector3.Z

    POS_X: Vector3 = Vector3.X
    NEG_X: Vector3 = Vector3.LEFT
    POS_Y: Vector3 = Vector3.Y
    NEG_Y: Vector3 = Vector3.BACK
    POS_Z: Vector3 = Vector3.Z
    NEG_Z: Vector3 = Vector3.DOWN

    UP: Vector3 = Vector3.UP
    DOWN: Vector3 = Vector3.DOWN
    RIGHT: Vector3 = Vector3.RIGHT
    LEFT: Vector3 = Vector3.LEFT
    FORWARD: Vector3 = Vector3.FORWARD
    BACK: Vector3 = Vector3.BACK

    @classmethod
    def to_vector(cls, v: Union[str, Sequence[float], np.ndarray, Vector3, None]) -> Vector3:
        """
        Coerces any axis representation (string, tuple, list, ndarray, Vector3)
        to a normalized unit Vector3. Defaults to Axis.Z if None.
        """
        if v is None:
            return cls.Z
        if isinstance(v, Vector3):
            return v.normalized()
        if isinstance(v, str):
            s = v.strip().upper()
            if s in ("Z", "+Z", "POS_Z", "UP"):
                return cls.Z
            elif s in ("-Z", "NEG_Z", "DOWN"):
                return cls.DOWN
            elif s in ("X", "+X", "POS_X", "RIGHT"):
                return cls.X
            elif s in ("-X", "NEG_X", "LEFT"):
                return cls.LEFT
            elif s in ("Y", "+Y", "POS_Y", "FORWARD", "FRONT"):
                return cls.Y
            elif s in ("-Y", "NEG_Y", "BACK", "REAR"):
                return cls.BACK
            # Handle comma/space-separated string e.g. "0,0,1" or "0 0 1"
            parts = [float(x) for x in s.replace(",", " ").split() if x]
            if len(parts) == 3:
                return Vector3(parts[0], parts[1], parts[2]).normalized()
            raise ValueError(f"Unknown axis identifier or format: '{v}'")
        if isinstance(v, (tuple, list, np.ndarray)):
            arr = np.asarray(v, dtype=np.float32).ravel()
            if len(arr) == 3:
                return Vector3(float(arr[0]), float(arr[1]), float(arr[2])).normalized()
        raise TypeError(f"Cannot convert {type(v).__name__} ({v!r}) to 3D axis Vector3.")

    @classmethod
    def to_np_array(cls, v: Union[str, Sequence[float], np.ndarray, Vector3, None], dtype=np.float32) -> np.ndarray:
        """Coerces any axis representation to a normalized unit NumPy ndarray."""
        return cls.to_vector(v).to_np_array(dtype=dtype)

    @classmethod
    def to_numpy(cls, v: Union[str, Sequence[float], np.ndarray, Vector3, None], dtype=np.float32) -> np.ndarray:
        """Alias for Axis.to_np_array."""
        return cls.to_np_array(v, dtype=dtype)


DEBUG_MATH: bool = (
    os.environ.get("CAD_DEBUG_MATH", "").strip().lower() in ("1", "true", "yes", "on")
    or "pytest" in sys.modules
)

_HOMOGENEOUS_W_TOL: float = 1e-5


def vec3_to_pos4(v: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    """
    Convert a 3D position vector into a homogeneous 4D ``float64`` position ``[x, y, z, 1.0]``.

    Args:
        v: 3-element position vector (sequence, ``Vector3``, or NumPy array).
    """
    return np.array([v[0], v[1], v[2], 1.0], dtype=np.float64)


def vec3_to_vec4(v: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    """
    Convert a 3D direction vector into a homogeneous 4D ``float64`` vector ``[x, y, z, 0.0]``.

    Args:
        v: 3-element direction vector (sequence, ``Vector3``, or NumPy array).
    """
    return np.array([v[0], v[1], v[2], 0.0], dtype=np.float64)


def _pos4_normalize_debug(v: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    w = float(v[3])
    assert abs(w) > 1e-12, f"pos4_normalize expected non-zero w, got {w}"
    return np.array([v[0] / w, v[1] / w, v[2] / w, 1.0], dtype=np.float64)


def _pos4_normalize_fast(v: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    w = float(v[3])
    return np.array([v[0] / w, v[1] / w, v[2] / w, 1.0], dtype=np.float64)


def _pos4_to_vec3_debug(v: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    w = float(v[3])
    assert abs(w - 1.0) <= _HOMOGENEOUS_W_TOL, (
        f"pos4_to_vec3 expected homogeneous position with w≈1.0, got w={w}. "
        "Use pos4_normalize() first for projective coordinates or vec4_to_vec3() for direction vectors."
    )
    return np.asarray(v[:3], dtype=np.float32)


def _pos4_to_vec3_fast(v: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    return np.asarray(v[:3], dtype=np.float32)


def _vec4_to_vec3_debug(v: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    w = float(v[3])
    assert abs(w) <= _HOMOGENEOUS_W_TOL, (
        f"vec4_to_vec3 expected homogeneous direction vector with w≈0.0, got w={w}. "
        "Use pos4_to_vec3() for homogeneous positions."
    )
    return np.asarray(v[:3], dtype=np.float32)


def _vec4_to_vec3_fast(v: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    return np.asarray(v[:3], dtype=np.float32)


pos4_normalize = _pos4_normalize_debug if DEBUG_MATH else _pos4_normalize_fast
pos4_normalize.__name__ = "pos4_normalize"
pos4_normalize.__doc__ = """Perspective-divide a homogeneous 4D position ``[x, y, z, w]`` by ``w`` so ``w == 1.0``.

Args:
    v: 4-element homogeneous position vector with non-zero ``w``.
"""

pos4_to_vec3 = _pos4_to_vec3_debug if DEBUG_MATH else _pos4_to_vec3_fast
pos4_to_vec3.__name__ = "pos4_to_vec3"
pos4_to_vec3.__doc__ = """Extract the 3D ``float32`` position ``[x, y, z]`` from a homogeneous 4D position (``w == 1``).

Asserts ``|w - 1.0| <= 1e-5`` when ``DEBUG_MATH`` is enabled (``pytest`` or ``CAD_DEBUG_MATH=1``);
zero-overhead unchecked path in normal release runs.

Args:
    v: 4-element homogeneous position vector.
"""

vec4_to_vec3 = _vec4_to_vec3_debug if DEBUG_MATH else _vec4_to_vec3_fast
vec4_to_vec3.__name__ = "vec4_to_vec3"
vec4_to_vec3.__doc__ = """Extract the 3D ``float32`` direction vector ``[x, y, z]`` from a homogeneous 4D vector (``w == 0``).

Asserts ``|w| <= 1e-5`` when ``DEBUG_MATH`` is enabled (``pytest`` or ``CAD_DEBUG_MATH=1``);
zero-overhead unchecked path in normal release runs.

Args:
    v: 4-element homogeneous direction vector.
"""
