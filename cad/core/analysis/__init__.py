"""
Core Analysis Subpackage.
Provides 3D printability evaluation (overhangs, support estimation, bed envelopes)
and automated build-plate orientation optimization.
"""

from .printability import (
    PrinterBedSpec,
    PRINTER_PRESETS,
    PrintabilityReport,
    analyze_printability,
    find_optimal_print_orientation,
)
from .anatomy import (
    AnatomyScanReport,
    RigVerificationReport,
    scan_sections,
    verify_rig,
)
from .slice import (
    SliceCenterResult,
    slice_center,
)
from .topology import (
    TopologyReport,
    analyze_topology,
    safe_trimesh_volume,
    CavityInfo,
    CavityAlgorithm,
    resolve_planar_solid_polygons,
    detect_hollow_spaces,
    detect_hollow_spaces_manifold,
    detect_hollow_spaces_linear_slice,
    detect_hollow_spaces_step_slice,
    detect_cavities,
    detect_cavities_manifold,
    detect_cavities_linear_slice,
    detect_cavities_step_slice,
)

__all__ = [
    "PrinterBedSpec",
    "PRINTER_PRESETS",
    "PrintabilityReport",
    "analyze_printability",
    "find_optimal_print_orientation",
    "SliceCenterResult",
    "slice_center",
    "AnatomyScanReport",
    "RigVerificationReport",
    "scan_sections",
    "verify_rig",
    "TopologyReport",
    "analyze_topology",
    "safe_trimesh_volume",
    "CavityInfo",
    "CavityAlgorithm",
    "resolve_planar_solid_polygons",
    "detect_hollow_spaces",
    "detect_hollow_spaces_manifold",
    "detect_hollow_spaces_linear_slice",
    "detect_hollow_spaces_step_slice",
    "detect_cavities",
    "detect_cavities_manifold",
    "detect_cavities_linear_slice",
    "detect_cavities_step_slice",
]

