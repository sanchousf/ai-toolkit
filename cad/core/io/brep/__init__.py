"""
OpenCascade B-rep CAD File I/O Subpackage.
Supports exact export and import of STEP (.step/.stp), IGES (.iges/.igs),
and native OpenCascade BREP (.brep/.brp) files via cadquery-ocp (OCP).
"""

from .common import BREP_IO_FORMATS
from .step import export_step, export_step_to_bytes, load_step, load_step_from_bytes
from .iges import export_iges, export_iges_to_bytes, load_iges, load_iges_from_bytes
from .brep import export_brep, export_brep_to_bytes, load_brep, load_brep_from_bytes

__all__ = [
    "BREP_IO_FORMATS",
    "export_step",
    "export_step_to_bytes",
    "load_step",
    "load_step_from_bytes",
    "export_iges",
    "export_iges_to_bytes",
    "load_iges",
    "load_iges_from_bytes",
    "export_brep",
    "export_brep_to_bytes",
    "load_brep",
    "load_brep_from_bytes",
]
