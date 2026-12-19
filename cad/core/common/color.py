"""
Color processing utilities for CAD modeling, material extraction, and 3D rendering.
Provides centralized normalization, parsing, and conversion to standard RGBA (0..255) integer tuples.
"""

from __future__ import annotations
import logging
from typing import Any, Optional, Tuple, TYPE_CHECKING
import numpy as np

from .constants import DEFAULT_CAD_COLOR

logger = logging.getLogger(__name__)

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
      - Hex strings: "#RGB", "#RGBA", "#RRGGBB", "#RRGGBBAA" (with or without leading "#")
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
    if isinstance(c, str):
        return hex_to_rgba(c, default=default)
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


def color_to_hex(
    color: Optional[Any],
    default: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    include_alpha: bool = True,
) -> str:
    """
    Convert any supported CAD color representation into an uppercase hex string:
    '#RRGGBBAA' (default) or '#RRGGBB' when include_alpha is False.
    """
    norm = normalize_color(color, default=default)
    if norm is None:
        norm = default
    r, g, b, a = norm
    if include_alpha:
        return f"#{int(r):02X}{int(g):02X}{int(b):02X}{int(a):02X}"
    return f"#{int(r):02X}{int(g):02X}{int(b):02X}"


def hex_to_rgba(
    hex_str: Optional[str],
    default: Optional[Tuple[int, int, int, int]] = DEFAULT_CAD_COLOR,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Parse a '#RGB', '#RGBA', '#RRGGBB', or '#RRGGBBAA' hex string (with or without leading '#')
    into an RGBA integer tuple (0..255). Returns default on invalid input.
    """
    if not isinstance(hex_str, str):
        return default
    clean = hex_str.strip().lstrip("#")
    if not clean:
        return default
    try:
        match len(clean):
            case 3:
                return (
                    int(clean[0] * 2, 16),
                    int(clean[1] * 2, 16),
                    int(clean[2] * 2, 16),
                    255,
                )
            case 4:
                return (
                    int(clean[0] * 2, 16),
                    int(clean[1] * 2, 16),
                    int(clean[2] * 2, 16),
                    int(clean[3] * 2, 16),
                )
            case 6:
                return (
                    int(clean[0:2], 16),
                    int(clean[2:4], 16),
                    int(clean[4:6], 16),
                    255,
                )
            case 8:
                return (
                    int(clean[0:2], 16),
                    int(clean[2:4], 16),
                    int(clean[4:6], 16),
                    int(clean[6:8], 16),
                )
            case _:
                logger.warning(
                    "Invalid hex color string %r (expected '#RGB', '#RGBA', '#RRGGBB', or '#RRGGBBAA' hex string, with or without leading '#'); using default.",
                    hex_str,
                )
                return default
    except ValueError:
        logger.warning("Invalid hex color string %r; using default.", hex_str)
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
    "color_to_hex",
    "hex_to_rgba",
    "rgba_to_quantity_color",
    "quantity_color_to_rgba",
]

