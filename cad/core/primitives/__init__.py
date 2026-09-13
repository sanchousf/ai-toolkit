"""
Core Primitives Subpackage.
Provides parametric 3D solids, polylines, and 3D text models.
"""

from .polyline import PolylineModel, PolylineObject
from .text import (
    TextModel,
    TextObject,
    get_available_fonts,
    resolve_font_path,
    get_system_fonts_map,
    get_system_font_directories,
)
from .primitives import (
    BoxModel,
    SphereModel,
    CylinderModel,
    CapsuleModel,
    ConeModel,
    TorusModel,
    WedgeModel,
    RegularPrismModel,
)

__all__ = [
    "BoxModel",
    "SphereModel",
    "CylinderModel",
    "CapsuleModel",
    "ConeModel",
    "TorusModel",
    "WedgeModel",
    "RegularPrismModel",
    "PolylineModel",
    "PolylineObject",
    "TextModel",
    "TextObject",
    "get_available_fonts",
    "resolve_font_path",
    "get_system_fonts_map",
    "get_system_font_directories",
]

