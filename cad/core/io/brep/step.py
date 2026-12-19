"""
STEP (.step / .stp) Export & Import via OpenCascade XCAF (Assembly Hierarchy + Names + Colors).
"""

from __future__ import annotations
import tempfile
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

from ...geometry.object import MeshObject
from ...geometry.object_group import ObjectGroup
from ...brep.entities import HAS_OCP, require_ocp
from ...brep.brep_object import BRepObject
from ...common.constants import DEFAULT_CAD_COLOR
from .common import add_model_to_xcaf, model_to_ocp_shape, read_xcaf_label

if HAS_OCP:
    from OCP.STEPControl import STEPControl_Writer, STEPControl_Reader, STEPControl_AsIs
    from OCP.STEPCAFControl import STEPCAFControl_Writer, STEPCAFControl_Reader
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.TDocStd import TDocStd_Document
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.XCAFDoc import XCAFDoc_DocumentTool
    try:
        from OCP.TDF import TDF_LabelSequence
    except ImportError:
        from OCP.collections import Sequence_TDF_Label as TDF_LabelSequence


def export_step(
    model: MeshObject,
    file_path: Union[str, Path],
    sew: bool = True,
    tolerance: float = 1e-4,
    **kwargs: Any,
) -> Path:
    """Export a CAD model or assembly to STEP (.step/.stp) preserving hierarchy, names, and colors via XCAF."""
    require_ocp()
    path = Path(file_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())

    root_lbl = add_model_to_xcaf(
        model,
        shape_tool=shape_tool,
        color_tool=color_tool,
        parent_label=None,
        sew=sew,
        tolerance=tolerance,
    )
    if root_lbl is None:
        shape = model_to_ocp_shape(model, sew=sew, tolerance=tolerance)
        writer = STEPControl_Writer()
        writer.Transfer(shape, STEPControl_AsIs)
        status = writer.Write(str(path))
        if status != IFSelect_RetDone:
            raise RuntimeError(f"Failed to write STEP file: {path}")
        return path

    shape_tool.UpdateAssemblies()
    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    writer.SetColorMode(True)
    writer.Transfer(doc, STEPControl_AsIs)
    status = writer.Write(str(path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to write STEP file: {path}")
    return path


def export_step_to_bytes(
    model: MeshObject,
    sew: bool = True,
    tolerance: float = 1e-4,
    **kwargs: Any,
) -> bytes:
    """Export a CAD model or assembly to in-memory STEP bytes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / "export.step"
        export_step(model, tmp_path, sew=sew, tolerance=tolerance, **kwargs)
        return tmp_path.read_bytes()


def load_step(
    file_path: Union[str, Path],
    name: Optional[str] = None,
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
    **kwargs: Any,
) -> MeshObject:
    """Load a STEP (.step/.stp) file into a BRepObject or hierarchical ObjectGroup via XCAF."""
    require_ocp()
    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"STEP file not found: {path}")

    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(True)
    status = reader.ReadFile(str(path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read STEP file: {path}")
    reader.Transfer(doc)

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    roots = TDF_LabelSequence()
    shape_tool.GetFreeShapes(roots)

    loaded_roots: List[MeshObject] = []
    for i in range(1, roots.Length() + 1):
        obj = read_xcaf_label(
            roots.Value(i),
            shape_tool=shape_tool,
            color_tool=color_tool,
            default_color=color,
            mesh_resolution=mesh_resolution,
            fallback_name=name or path.stem,
            decompose_compounds=False,
        )
        if obj is not None:
            loaded_roots.append(obj)

    if len(loaded_roots) == 1:
        res = loaded_roots[0]
        if name:
            res.name = name
        return res
    if len(loaded_roots) > 1:
        return ObjectGroup(name=name or path.stem, objects=loaded_roots)

    # Fallback to plain STEPControl_Reader if XCAF yielded no free shapes
    plain_reader = STEPControl_Reader()
    if plain_reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read STEP file: {path}")
    plain_reader.TransferRoots()
    return BRepObject(
        plain_reader.OneShape(),
        name=name or path.stem,
        color=color,
        mesh_resolution=mesh_resolution,
    )


def load_step_from_bytes(
    data: bytes,
    name: str = "imported_step",
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
    **kwargs: Any,
) -> MeshObject:
    """Load a STEP model or assembly from in-memory bytes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / f"{name}.step"
        tmp_path.write_bytes(data)
        return load_step(tmp_path, name=name, color=color, mesh_resolution=mesh_resolution, **kwargs)


__all__ = [
    "export_step",
    "export_step_to_bytes",
    "load_step",
    "load_step_from_bytes",
]
