"""
Type stub for cad.remesh root forwarder.
"""

from __future__ import annotations
from typing import List
from core.modeling.remesh import (
    MeshSimplifier,
    CustomMeshSimplifier,
    MeshRemesher,
    RemeshHelper,
    PlanarPolygon,
    simplify_mesh,
)
from core.geometry.enums import (
    SimplifierBackend,
    DecimateMethod,
)

__all__: List[str]

