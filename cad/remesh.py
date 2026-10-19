"""
Mesh Simplification and Remeshing Module.
Root forwarder exposing MeshSimplifier and planar decimation utilities.
"""

from __future__ import annotations
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from cad.core.modeling.remesh import (
    MeshSimplifier,
    CustomMeshSimplifier,
    MeshRemesher,
    RemeshHelper,
    PlanarPolygon,
    simplify_mesh,
)
from cad.core.geometry.enums import (
    SimplifierBackend,
    DecimateMethod,
)

__all__ = [
    "MeshSimplifier",
    "CustomMeshSimplifier",
    "MeshRemesher",
    "RemeshHelper",
    "PlanarPolygon",
    "simplify_mesh",
    "SimplifierBackend",
    "DecimateMethod",
]

