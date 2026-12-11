"""
Core Modeling Subpackage.
Provides 2D sketching (Shapely), procedural 3D operations (extrude, revolve, sweep, loft),
transform modifiers (linear & circular patterns, mirror, align), exact 3D booleans (Manifold3D),
parametric FeatureTree, and mesh decimation/simplification.
"""

from .remesh_custom import (
    CustomMeshSimplifier,
    PlanarPolygon,
    point_in_polygon_2d,
)
from .remesh import (
    MeshSimplifier,
    MeshRemesher,
    RemeshHelper,
    simplify_mesh,
)
from .sketch import (
    WorkPlane,
    Sketch2D,
)
from .operations import (
    ExtrusionModel,
    RevolveModel,
    SweepModel,
    LoftModel,
)
from .modifiers import (
    linear_pattern,
    circular_pattern,
    mirror_object,
    align_objects,
    radial_frame_matrix,
    radial_tilt,
    radial_pattern,
    relax_sdf_tangential,
    snuggle_radial_layer,
    subdivide_mesh,
    tessellate_mesh,
    displace_mesh,
)
from .features import (
    mesh_boolean,
    to_manifold,
    exact_mesh_merge,
    remove_floating_slivers,
    unpinch_duplicate_vertices,
    unpinch_mesh,
    cleanup_mesh,
    fuzzy_union,
    extract_cavity,
    fill_cavity,
    Feature,
    BaseBodyFeature,
    ExtrudeFeature,
    RevolveFeature,
    CutFeature,
    AddFeature,
    FeatureTree,
)
from .engineering import (
    HoleType,
    FastenerFit,
    METRIC_FASTENERS,
    create_hole_tool,
    HoleFeature,
    create_shell,
    ShellFeature,
    create_metric_thread,
)
from .assembly import (
    AssemblyMate,
    CoincidentMate,
    ConcentricMate,
    ParallelMate,
    DistanceMate,
    Assembly,
    CADAssembly,
)

__all__ = [
    # Remeshing & decimation
    "CustomMeshSimplifier",
    "PlanarPolygon",
    "point_in_polygon_2d",
    "MeshSimplifier",
    "MeshRemesher",
    "RemeshHelper",
    "simplify_mesh",
    # 2D Sketching
    "WorkPlane",
    "Sketch2D",
    # 3D Operations
    "ExtrusionModel",
    "RevolveModel",
    "SweepModel",
    "LoftModel",
    # Modifiers & Patterns
    "linear_pattern",
    "circular_pattern",
    "mirror_object",
    "align_objects",
    "radial_frame_matrix",
    "radial_tilt",
    "radial_pattern",
    "relax_sdf_tangential",
    "snuggle_radial_layer",
    "subdivide_mesh",
    "tessellate_mesh",
    "displace_mesh",
    # Feature Tree & Booleans
    "mesh_boolean",
    "to_manifold",
    "exact_mesh_merge",
    "remove_floating_slivers",
    "unpinch_duplicate_vertices",
    "unpinch_mesh",
    "cleanup_mesh",
    "fuzzy_union",
    "extract_cavity",
    "fill_cavity",
    "Feature",
    "BaseBodyFeature",
    "ExtrudeFeature",
    "RevolveFeature",
    "CutFeature",
    "AddFeature",
    "FeatureTree",
    # Engineering & Fasteners
    "HoleType",
    "FastenerFit",
    "METRIC_FASTENERS",
    "create_hole_tool",
    "HoleFeature",
    "create_shell",
    "ShellFeature",
    "create_metric_thread",
    # Multi-Part Assembly & Mates
    "AssemblyMate",
    "CoincidentMate",
    "ConcentricMate",
    "ParallelMate",
    "DistanceMate",
    "Assembly",
    "CADAssembly",
]
