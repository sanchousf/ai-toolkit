"""
Core B-rep Subpackage.
Provides OpenCascade (OCP) Boundary Representation entities (BRepObject, BRepPoint, BRepEdge, BRepPlane),
curvature-adaptive triangulation, precise/approximate SDF evaluation, and mesh/primitive converters.
"""

from .entities import (
    HAS_OCP,
    require_ocp,
    BRepPoint,
    BRepEdge,
    BRepPlane,
)
from .brep_object import BRepObject
from .converters import (
    mesh_to_brep,
    box_to_brep,
    sphere_to_brep,
    cylinder_to_brep,
    cone_to_brep,
    torus_to_brep,
    capsule_to_brep,
    wedge_to_brep,
    regular_prism_to_brep,
    rounded_box_to_brep,
    extrude_sketch_to_brep,
    revolve_sketch_to_brep,
    sweep_sketch_to_brep,
    loft_sketches_to_brep,
)

__all__ = [
    "HAS_OCP",
    "require_ocp",
    "BRepObject",
    "BRepPoint",
    "BRepEdge",
    "BRepPlane",
    "mesh_to_brep",
    "box_to_brep",
    "sphere_to_brep",
    "cylinder_to_brep",
    "cone_to_brep",
    "torus_to_brep",
    "capsule_to_brep",
    "wedge_to_brep",
    "regular_prism_to_brep",
    "rounded_box_to_brep",
    "extrude_sketch_to_brep",
    "revolve_sketch_to_brep",
    "sweep_sketch_to_brep",
    "loft_sketches_to_brep",
]
