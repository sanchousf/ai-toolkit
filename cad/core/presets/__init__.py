"""
Core Presets Subpackage.
Provides higher-level procedural and organic 3D model presets (diorama decks, cleaved rocks, etc.)
built on top of core CAD primitives.
"""

from .terrain import (
    VoronoiSlabModel,
    RockModel,
)

__all__ = [
    "VoronoiSlabModel",
    "RockModel",
]
