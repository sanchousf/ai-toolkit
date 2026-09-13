"""
Core IO Subpackage.
Provides multi-format CAD model and 2D drawing exporters (STL, OBJ, PLY, GLB, DXF).
"""

from .exporter import CADExporter

__all__ = [
    "CADExporter",
]

