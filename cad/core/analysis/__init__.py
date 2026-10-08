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
from .topology import (
    TopologyReport,
    analyze_topology,
    CavityInfo,
    resolve_planar_solid_polygons,
    detect_hollow_spaces,
)

__all__ = [
    "PrinterBedSpec",
    "PRINTER_PRESETS",
    "PrintabilityReport",
    "analyze_printability",
    "find_optimal_print_orientation",
    "TopologyReport",
    "analyze_topology",
    "CavityInfo",
    "resolve_planar_solid_polygons",
    "detect_hollow_spaces",
]

