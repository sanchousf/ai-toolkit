from __future__ import annotations
from typing import Sequence

from .remesh_custom import (
    CustomMeshSimplifier as CustomMeshSimplifier,
    PlanarPolygon as PlanarPolygon,
    point_in_polygon_2d as point_in_polygon_2d,
)
from .remesh import (
    MeshSimplifier as MeshSimplifier,
    MeshRemesher as MeshRemesher,
    RemeshHelper as RemeshHelper,
    simplify_mesh as simplify_mesh,
)
from .sketch import (
    WorkPlane as WorkPlane,
    Sketch2D as Sketch2D,
)
from .operations import (
    ExtrusionModel as ExtrusionModel,
    RevolveModel as RevolveModel,
    SweepModel as SweepModel,
    LoftModel as LoftModel,
)
from .modifiers import (
    linear_pattern as linear_pattern,
    circular_pattern as circular_pattern,
    mirror_object as mirror_object,
    align_objects as align_objects,
)
from .features import (
    mesh_boolean as mesh_boolean,
    to_manifold as to_manifold,
    exact_mesh_merge as exact_mesh_merge,
    remove_floating_slivers as remove_floating_slivers,
    fuzzy_union as fuzzy_union,
    extract_cavity as extract_cavity,
    fill_cavity as fill_cavity,
    Feature as Feature,
    BaseBodyFeature as BaseBodyFeature,
    ExtrudeFeature as ExtrudeFeature,
    RevolveFeature as RevolveFeature,
    CutFeature as CutFeature,
    AddFeature as AddFeature,
    FeatureTree as FeatureTree,
)
from .engineering import (
    HoleType as HoleType,
    FastenerFit as FastenerFit,
    METRIC_FASTENERS as METRIC_FASTENERS,
    create_hole_tool as create_hole_tool,
    HoleFeature as HoleFeature,
    create_shell as create_shell,
    ShellFeature as ShellFeature,
    create_metric_thread as create_metric_thread,
)
from .assembly import (
    AssemblyMate as AssemblyMate,
    CoincidentMate as CoincidentMate,
    ConcentricMate as ConcentricMate,
    ParallelMate as ParallelMate,
    DistanceMate as DistanceMate,
    Assembly as Assembly,
    CADAssembly as CADAssembly,
)

__all__: Sequence[str]

