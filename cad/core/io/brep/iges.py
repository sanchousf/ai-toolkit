"""
IGES (.iges / .igs) Export & Import via OpenCascade XCAF + IGES Type 186 MSBO.
"""

from __future__ import annotations
import tempfile
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

from ...geometry.object import MeshObject
from ...geometry.object_group import ObjectGroup
from ...brep.entities import HAS_OCP, require_ocp
from ...common.constants import DEFAULT_CAD_COLOR
from .common import add_model_to_xcaf, decompose_ocp_shape, model_to_ocp_shape, read_xcaf_label

if HAS_OCP:
    from OCP.TopoDS import TopoDS_Shape
    from OCP.IGESControl import IGESControl_Writer, IGESControl_Reader, IGESControl_Controller
    from OCP.IGESCAFControl import IGESCAFControl_Writer, IGESCAFControl_Reader
    from OCP.IGESData import IGESData_IGESEntity
    from OCP.Interface import Interface_Static
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.TDocStd import TDocStd_Document
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.XCAFDoc import XCAFDoc_DocumentTool
    try:
        from OCP.TDF import TDF_LabelSequence
    except ImportError:
        from OCP.collections import Sequence_TDF_Label as TDF_LabelSequence


def export_iges(
    model: MeshObject,
    file_path: Union[str, Path],
    sew: bool = True,
    tolerance: float = 1e-4,
    **kwargs: Any,
) -> Path:
    """Export a CAD model or assembly to IGES (.iges/.igs) preserving part names and colors via XCAF."""
    require_ocp()
    path = Path(file_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    IGESControl_Controller.Init_s()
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
        expand_compounds=True,
    )
    if root_lbl is None:
        shape = model_to_ocp_shape(model, sew=sew, tolerance=tolerance)
        writer = IGESControl_Writer("MM", 1)
        writer.AddShape(shape)
        writer.ComputeModel()
        if not writer.Write(str(path)):
            raise RuntimeError(f"Failed to write IGES file: {path}")
        return path

    shape_tool.UpdateAssemblies()
    prev_brep_mode = Interface_Static.IVal_s("write.iges.brep.mode")
    try:
        # Use IGES Type 186 (Manifold Solid B-Rep) so closed solids remain solids on round-trip
        Interface_Static.SetIVal_s("write.iges.brep.mode", 1)
        writer = IGESCAFControl_Writer()
        writer.SetNameMode(True)
        writer.SetColorMode(True)
        writer.Transfer(doc)
        if not writer.Write(str(path)):
            raise RuntimeError(f"Failed to write IGES file: {path}")
    finally:
        Interface_Static.SetIVal_s("write.iges.brep.mode", prev_brep_mode)
    return path


def export_iges_to_bytes(
    model: MeshObject,
    sew: bool = True,
    tolerance: float = 1e-4,
    **kwargs: Any,
) -> bytes:
    """Export a CAD model or assembly to in-memory IGES bytes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / "export.iges"
        export_iges(model, tmp_path, sew=sew, tolerance=tolerance, **kwargs)
        return tmp_path.read_bytes()


def load_iges(
    file_path: Union[str, Path],
    name: Optional[str] = None,
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
    **kwargs: Any,
) -> MeshObject:
    """Load an IGES (.iges/.igs) file into a BRepObject or ObjectGroup via XCAF."""
    require_ocp()
    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"IGES file not found: {path}")

    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    reader = IGESCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(True)
    status = reader.ReadFile(str(path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read IGES file: {path}")
    reader.Transfer(doc)

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    roots = TDF_LabelSequence()
    shape_tool.GetFreeShapes(roots)

    tr_reader = reader.WS().TransferReader()

    def _resolve_iges_name(sub_shape: "TopoDS_Shape") -> Optional[str]:
        ent = tr_reader.EntityFromShapeResult(sub_shape, 1)
        if isinstance(ent, IGESData_IGESEntity):
            if ent.HasName():
                nm = ent.NameValue().ToCString().strip()
                if nm:
                    return nm
            if ent.HasShortLabel():
                nm = ent.ShortLabel().ToCString().strip()
                if nm:
                    return nm
        return None

    loaded_roots: List[MeshObject] = []
    for i in range(1, roots.Length() + 1):
        obj = read_xcaf_label(
            roots.Value(i),
            shape_tool=shape_tool,
            color_tool=color_tool,
            default_color=color,
            mesh_resolution=mesh_resolution,
            fallback_name=name or path.stem,
            decompose_compounds=True,
            name_resolver=_resolve_iges_name,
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

    # Fallback to plain IGESControl_Reader with compound decomposition
    plain_reader = IGESControl_Reader()
    if plain_reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read IGES file: {path}")
    plain_reader.TransferRoots()
    return decompose_ocp_shape(
        plain_reader.OneShape(),
        name=name or path.stem,
        color=color,
        mesh_resolution=mesh_resolution,
    )


def load_iges_from_bytes(
    data: bytes,
    name: str = "imported_iges",
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
    **kwargs: Any,
) -> MeshObject:
    """Load an IGES model or assembly from in-memory bytes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / f"{name}.iges"
        tmp_path.write_bytes(data)
        return load_iges(tmp_path, name=name, color=color, mesh_resolution=mesh_resolution, **kwargs)


__all__ = [
    "export_iges",
    "export_iges_to_bytes",
    "load_iges",
    "load_iges_from_bytes",
]
