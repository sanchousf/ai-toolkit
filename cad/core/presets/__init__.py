"""
Core Presets Subpackage.
Provides higher-level procedural and organic 3D model presets (noise-driven terrains, cleaved rocks, etc.)
built on top of core CAD primitives and noise generators.
"""

from .rock import RockModel
from .terrain import TerrainModel

__all__ = [
    "TerrainModel",
    "RockModel",
]
