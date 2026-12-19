"""
Native OpenCascade BREP (.brep / .brp) Export & Import.
"""

from __future__ import annotations
import tempfile
from pathlib import Path
from typing import Any, Optional, Tuple, Union

from ...geometry.object import MeshObject
from ...brep.entities import HAS_OCP, require_ocp
from ...common.constants import DEFAULT_CAD_COLOR
from .common import decompose_ocp_shape, model_to_ocp_shape

if HAS_OCP:
    from OCP.TopoDS import TopoDS_Shape
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.Message import Message_ProgressRange


def export_brep(
    model: MeshObject,
    file_path: Union[str, Path],
    sew: bool = True,
    tolerance: float = 1e-4,
    **kwargs: Any,
) -> Path:
    """Export a CAD model or assembly to native OpenCascade .brep format."""
    require_ocp()
    path = Path(file_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    shape = model_to_ocp_shape(model, sew=sew, tolerance=tolerance)
    ok = BRepTools.Write_s(shape, str(path), Message_ProgressRange())
    if not ok:
        raise RuntimeError(f"Failed to write BREP file: {path}")
    return path


def export_brep_to_bytes(
    model: MeshObject,
    sew: bool = True,
    tolerance: float = 1e-4,
    **kwargs: Any,
) -> bytes:
    """Export a CAD model or assembly to in-memory .brep bytes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / "export.brep"
        export_brep(model, tmp_path, sew=sew, tolerance=tolerance, **kwargs)
        return tmp_path.read_bytes()


def load_brep(
    file_path: Union[str, Path],
    name: Optional[str] = None,
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
    **kwargs: Any,
) -> MeshObject:
    """Load a native OpenCascade .brep file into a BRepObject or hierarchical ObjectGroup."""
    require_ocp()
    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"BREP file not found: {path}")

    shape = TopoDS_Shape()
    builder = BRep_Builder()
    ok = BRepTools.Read_s(shape, str(path), builder, Message_ProgressRange())
    if not ok or shape.IsNull():
        raise RuntimeError(f"Failed to read BREP file: {path}")
    return decompose_ocp_shape(
        shape,
        name=name or path.stem,
        color=color,
        mesh_resolution=mesh_resolution,
    )


def load_brep_from_bytes(
    data: bytes,
    name: str = "imported_brep",
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
    **kwargs: Any,
) -> MeshObject:
    """Load a native OpenCascade .brep model or assembly from in-memory bytes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / f"{name}.brep"
        tmp_path.write_bytes(data)
        return load_brep(tmp_path, name=name, color=color, mesh_resolution=mesh_resolution, **kwargs)


__all__ = [
    "export_brep",
    "export_brep_to_bytes",
    "load_brep",
    "load_brep_from_bytes",
]
