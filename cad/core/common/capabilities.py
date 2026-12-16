"""
System & Optional Capabilities Discovery Engine.
Detects installed optional packages and integrations (e.g. Blender, PyVista remesher)
and exposes query helpers so UI, CLI, and formats only display capabilities if installed.
"""

from __future__ import annotations
import sys
from typing import Dict, Any, List, Optional


def is_blender_installed() -> bool:
    """Return True if native Blender support is available (via in-process bpy or CLI)."""
    try:
        from ..io.blender import is_blender_available
        return bool(is_blender_available())
    except Exception:
        return False


def get_blender_info() -> Dict[str, Any]:
    """Return status dictionary for Blender integration."""
    installed = is_blender_installed()
    if not installed:
        return {
            "installed": False,
            "backend": None,
            "version": None,
            "executable": None,
            "description": "Native .blend file import & export",
        }

    try:
        from ..io.blender import has_bpy, find_blender_executable, get_blender_version
    except Exception:
        return {"installed": False, "backend": None, "version": None, "executable": None, "description": "Native .blend file import & export"}

    in_proc = has_bpy()
    exe = find_blender_executable()
    backend = "bpy (in-process)" if in_proc else ("cli" if exe is not None else None)
    version = get_blender_version()

    return {
        "installed": True,
        "backend": backend,
        "version": version,
        "executable": str(exe) if exe else None,
        "description": "Native .blend file import & export",
    }


def is_remesh_installed() -> bool:
    """Return True if PyVista / VTK C++ remeshing & decimation backend is installed."""
    try:
        from ..modeling.remesh import HAS_PYVISTA
        return bool(HAS_PYVISTA)
    except Exception:
        return False


def get_remesh_info() -> Dict[str, Any]:
    """Return status dictionary for high-performance remeshing backend."""
    installed = is_remesh_installed()
    version = None
    if installed:
        try:
            import pyvista
            version = getattr(pyvista, "__version__", None)
        except Exception:
            pass

    return {
        "installed": installed,
        "backend": "PyVista / VTK C++" if installed else None,
        "version": version,
        "description": "High-performance mesh decimation and surface polygon remeshing",
    }


def is_brep_installed() -> bool:
    """Return True if OpenCascade B-rep support (cadquery-ocp) is installed."""
    try:
        from ..brep import HAS_OCP
        return bool(HAS_OCP)
    except Exception:
        return False


def get_brep_info() -> Dict[str, Any]:
    """Return status dictionary for OpenCascade B-rep backend."""
    installed = is_brep_installed()
    version = None
    if installed:
        try:
            import OCP
            version = getattr(OCP, "__version__", None)
            if not version:
                from importlib.metadata import version as _pkg_version
                version = _pkg_version("cadquery-ocp")
        except Exception:
            pass

    return {
        "installed": installed,
        "backend": "OpenCascade (cadquery-ocp)" if installed else None,
        "version": version,
        "description": "Exact B-rep geometry, curvature-adaptive meshing, and B-rep booleans",
    }


def get_installed_capabilities() -> Dict[str, Dict[str, Any]]:
    """
    Return a dictionary of optional capabilities that are ACTUALLY installed.
    Capabilities not installed on the current environment are excluded.
    """
    caps: Dict[str, Dict[str, Any]] = {}

    blender_info = get_blender_info()
    if blender_info["installed"]:
        caps["blender"] = blender_info

    remesh_info = get_remesh_info()
    if remesh_info["installed"]:
        caps["remesh"] = remesh_info

    brep_info = get_brep_info()
    if brep_info["installed"]:
        caps["brep"] = brep_info

    return caps


def get_all_capabilities() -> Dict[str, Dict[str, Any]]:
    """Return status for all known optional capabilities regardless of installation state."""
    return {
        "blender": get_blender_info(),
        "remesh": get_remesh_info(),
        "brep": get_brep_info(),
    }


def get_available_formats(include_auto: bool = True) -> List[str]:
    """
    Return list of CAD file format strings available on this system.
    Only includes 'BLEND' if Blender (bpy or CLI) is installed.
    """
    formats: List[str] = []
    if include_auto:
        formats.append("AUTO")

    # Standard formats always available
    formats.extend(["GLB", "STL", "3MF", "OBJ", "PLY", "FBX"])

    # Optional Blender format
    if is_blender_installed():
        formats.append("BLEND")

    # Standard 2D and other 3D formats
    formats.extend(["GLTF", "DXF", "SVG"])
    return formats


__all__ = [
    "is_blender_installed",
    "get_blender_info",
    "is_remesh_installed",
    "get_remesh_info",
    "is_brep_installed",
    "get_brep_info",
    "get_installed_capabilities",
    "get_all_capabilities",
    "get_available_formats",
]
