"""
Core Scratchpad Subpackage.
Provides 3D interactive polyline drawing, surface raycasting, and stroke representations.
"""

from .scratchpad import (
    DrawStroke,
    SceneScratchpad,
    DEFAULT_STROKE_PALETTE,
    parse_stroke_color,
    color_to_name,
)

__all__ = [
    "DrawStroke",
    "SceneScratchpad",
    "DEFAULT_STROKE_PALETTE",
    "parse_stroke_color",
    "color_to_name",
]

