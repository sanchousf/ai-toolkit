"""
Color processing utilities for CAD modeling, material extraction, and 3D rendering.
Provides centralized normalization, parsing, and conversion to standard RGBA (0..255) integer tuples.
"""

from __future__ import annotations
from typing import Any, Optional, Tuple
import numpy as np

try:
    from .constants import DEFAULT_CAD_COLOR
except ImportError:
    from core.common.constants import DEFAULT_CAD_COLOR


def normalize_color(
    c: Optional[Any],
    default: Optional[Tuple[int, int, int, int]] = DEFAULT_CAD_COLOR,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Safely convert and normalize any color representation into an integer (R, G, B, A) 0..255 tuple.

    Supports:
      - None or empty sequence -> returns default
      - 1 channel (grayscale): [lum] -> (lum, lum, lum, 255)
      - 2 channels (grayscale + alpha): [lum, a] -> (lum, lum, lum, a)
      - 3 channels (RGB): [r, g, b] -> (r, g, b, 255)
      - 4+ channels (RGBA): [r, g, b, a, ...] -> (r, g, b, a)
      - Float ranges [0.0, 1.0] are automatically scaled to [0, 255]
      - Integer ranges [0, 255] are clipped to [0, 255]
      - Graceful fallback to default on invalid inputs or exceptions

    Args:
        c: Color input (tuple, list, numpy array of floats or ints, or None).
        default: Fallback color tuple if input is invalid or None.

    Returns:
        Standard (R, G, B, A) tuple with values in range [0, 255], or default.
    """
    if c is None:
        return default
    try:
        vals = [float(x) for x in c]
        if not vals:
            return default

        is_float_norm = max(vals) <= 1.0 and any(x > 0.0 for x in vals)
        alpha = 1.0 if is_float_norm else 255.0

        match vals:
            case [l]:
                vals = [l, l, l, alpha]
            case [l, a]:
                vals = [l, l, l, a]
            case [r, g, b]:
                vals = [r, g, b, alpha]
            case [r, g, b, a, *_]:
                vals = [r, g, b, a]
            case _:
                return default

        if is_float_norm:
            vals = [x * 255.0 for x in vals]

        return tuple(int(np.clip(x, 0, 255)) for x in vals)
    except Exception:
        return default


__all__ = [
    "normalize_color",
]

