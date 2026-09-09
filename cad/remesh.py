"""
Mesh Simplification and Remeshing Module.
Root forwarder exposing MeshSimplifier and planar decimation utilities.
"""

from __future__ import annotations
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from utils.remesh import (
    MeshSimplifier,
    CustomMeshSimplifier,
    MeshRemesher,
    RemeshHelper,
    PlanarPolygon,
    simplify_mesh,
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

