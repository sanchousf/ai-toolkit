"""
Color processing utilities for CAD modeling, material extraction, and 3D rendering.
Provides centralized normalization, parsing, and conversion to standard RGBA (0..255) integer tuples.
"""

from __future__ import annotations
from typing import Any, Optional, Tuple, TYPE_CHECKING
import numpy as np

from .constants import DEFAULT_CAD_COLOR

if TYPE_CHECKING:
    from OCP.Quantity import Quantity_Color

try:
    from OCP.Quantity import Quantity_Color as _OCPQuantityColor, Quantity_TOC_sRGB as _OCPQuantityTOCsRGB
    _HAS_OCP_COLOR = True
except ImportError:
    _OCPQuantityColor = None
    _OCPQuantityTOCsRGB = None
    _HAS_OCP_COLOR = False


def normalize_color(
    c: Optional[Any],
    default: Optional[Tuple[int, int, int, int]] = DEFAULT_CAD_COLOR,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Safely convert and normalize any color representation into an integer (R, G, B, A) 0..255 tuple.

    Supports:
      - None or empty sequence -> returns default
      - OpenCascade Quantity_Color -> converted from linear RGB to sRGB (R, G, B, 255)
      - 1 channel (grayscale): [lum] -> (lum, lum, lum, 255)
      - 2 channels (grayscale + alpha): [lum, a] -> (lum, lum, lum, a)
      - 3 channels (RGB): [r, g, b] -> (r, g, b, 255)
      - 4+ channels (RGBA): [r, g, b, a, ...] -> (r, g, b, a)
      - Float ranges [0.0, 1.0] are automatically scaled to [0, 255]
      - Integer ranges [0, 255] are clipped to [0, 255]
      - Graceful fallback to default on invalid inputs or exceptions

    Args:
        c: Color input (tuple, list, numpy array of floats or ints, Quantity_Color, or None).
        default: Fallback color tuple if input is invalid or None.

    Returns:
        Standard (R, G, B, A) tuple with values in range [0, 255], or default.
    """
    if c is None:
        return default
    if _HAS_OCP_COLOR and isinstance(c, _OCPQuantityColor):
        return quantity_color_to_rgba(c, default=default)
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

        return tuple(int(np.clip(round(x), 0, 255)) for x in vals)
    except Exception:
        return default


def rgba_to_quantity_color(color: Optional[Any]) -> Optional["Quantity_Color"]:
    """
    Convert any supported CAD color representation into an OpenCascade Quantity_Color
    using sRGB color space (matching STEP/IGES COLOUR_RGB and UI sRGB values).

    Returns None if color is None/invalid or if OCP is not installed.
    """
    if not _HAS_OCP_COLOR or color is None:
        return None
    rgba = normalize_color(color, default=None)
    if rgba is None:
        return None
    r, g, b, _ = rgba
    return _OCPQuantityColor(r / 255.0, g / 255.0, b / 255.0, _OCPQuantityTOCsRGB)


def quantity_color_to_rgba(
    qcol: Optional["Quantity_Color"],
    default: Optional[Tuple[int, int, int, int]] = DEFAULT_CAD_COLOR,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Convert an OpenCascade Quantity_Color (stored internally in linear RGB in OCCT 7.5+/8)
    into a standard sRGB (R, G, B, 255) 0..255 integer tuple.
    """
    if not _HAS_OCP_COLOR or qcol is None:
        return default
    try:
        r = _OCPQuantityColor.Convert_LinearRGB_To_sRGB_s(qcol.Red())
        g = _OCPQuantityColor.Convert_LinearRGB_To_sRGB_s(qcol.Green())
        b = _OCPQuantityColor.Convert_LinearRGB_To_sRGB_s(qcol.Blue())
        return normalize_color((r, g, b, 1.0), default=default)
    except Exception:
        return default


__all__ = [
    "normalize_color",
    "rgba_to_quantity_color",
    "quantity_color_to_rgba",
]

