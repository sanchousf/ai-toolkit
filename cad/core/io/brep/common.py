"""
Shared OpenCascade B-rep / XCAF I/O helpers used across STEP, IGES, and native BREP modules.
"""

from __future__ import annotations
from typing import Any, Callable, List, Optional, Tuple, Union
import numpy as np

from ...geometry.object import MeshObject
from ...geometry.object_group import ObjectGroup
from ...geometry.transform import combine_transforms
from ...sdf.sdf_group import SDFGroup
from ...brep.entities import HAS_OCP, require_ocp
from ...brep.brep_object import BRepObject
from ...common.color import rgba_to_quantity_color, quantity_color_to_rgba

if HAS_OCP:
    from OCP.gp import gp_Trsf
    from OCP.TopoDS import TopoDS_Shape, TopoDS_Compound, TopoDS_Iterator
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_COMPOUND, TopAbs_FACE
    from OCP.TopLoc import TopLoc_Location
    from OCP.BRep import BRep_Builder
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDF import TDF_Label
    from OCP.TDataStd import TDataStd_Name
    from OCP.XCAFDoc import (
        XCAFDoc_ColorGen,
        XCAFDoc_ColorSurf,
        XCAFDoc_ColorCurv,
    )
    from OCP.Quantity import Quantity_Color
    try:
        from OCP.TDF import TDF_LabelSequence
    except ImportError:
        from OCP.collections import Sequence_TDF_Label as TDF_LabelSequence


BREP_IO_FORMATS = ("step", "stp", "iges", "igs", "brep", "brp")


def model_to_ocp_shape(
    model: MeshObject,
    parent_transform: Optional[np.ndarray] = None,
    sew: bool = True,
    tolerance: float = 1e-4,
) -> "TopoDS_Shape":
    """
    Recursively convert a MeshObject, BRepObject, SDFGroup, or ObjectGroup hierarchy
    into a single world-transformed OCP TopoDS_Shape (or TopoDS_Compound).
    """
    require_ocp()

    # SDFGroup (which inherits ObjectGroup) produces a single combined solid rather than raw children
    if isinstance(model, ObjectGroup) and not isinstance(model, SDFGroup):
        M = combine_transforms(parent_transform, model.transform_matrix)
        shapes: List[TopoDS_Shape] = []
        for child in model.children:
            if not getattr(child, "visible", True):
                continue
            child_shape = model_to_ocp_shape(child, parent_transform=M, sew=sew, tolerance=tolerance)
            if child_shape is not None and not child_shape.IsNull():
                shapes.append(child_shape)
        if not shapes:
            comp = TopoDS_Compound()
            BRep_Builder().MakeCompound(comp)
            return comp
        if len(shapes) == 1:
            return shapes[0]
        comp = TopoDS_Compound()
        builder = BRep_Builder()
        builder.MakeCompound(comp)
        for s in shapes:
            builder.Add(comp, s)
        return comp

    brep_obj = model.to_brep(sew=sew, tolerance=tolerance)
    return brep_obj.transformed_shape(parent_transform=parent_transform)


def transform_to_rigid_trsf(transform: Any) -> Optional["gp_Trsf"]:
    """Convert a Transform to gp_Trsf if it has unit scale (pure rotation + translation)."""
    if not np.allclose(transform.scale, 1.0, atol=1e-5):
        return None
    mat = transform.matrix
    trsf = gp_Trsf()
    trsf.SetValues(
        float(mat[0, 0]), float(mat[0, 1]), float(mat[0, 2]), float(mat[0, 3]),
        float(mat[1, 0]), float(mat[1, 1]), float(mat[1, 2]), float(mat[1, 3]),
        float(mat[2, 0]), float(mat[2, 1]), float(mat[2, 2]), float(mat[2, 3]),
    )
    return trsf


def trsf_to_matrix(trsf: "gp_Trsf") -> np.ndarray:
    """Convert an OCP gp_Trsf to a 4x4 float32 numpy transform matrix."""
    mat = np.eye(4, dtype=np.float32)
    for r in range(3):
        for c in range(4):
            mat[r, c] = float(trsf.Value(r + 1, c + 1))
    return mat


def add_model_to_xcaf(
    model: MeshObject,
    shape_tool: Any,
    color_tool: Any,
    parent_label: Optional["TDF_Label"] = None,
    sew: bool = True,
    tolerance: float = 1e-4,
    expand_compounds: bool = False,
) -> Optional["TDF_Label"]:
    """Recursively populate an XCAF document preserving ObjectGroup hierarchy, names, transforms, and colors."""
    node_name = getattr(model, "name", None) or type(model).__name__
    rigid_trsf = transform_to_rigid_trsf(model.transform)

    if isinstance(model, ObjectGroup) and not isinstance(model, SDFGroup):
        asm_label = shape_tool.NewShape()
        TDataStd_Name.Set_s(asm_label, TCollection_ExtendedString(str(node_name)))
        has_children = False
        for child in model.children:
            if not getattr(child, "visible", True):
                continue
            child_lbl = add_model_to_xcaf(
                child,
                shape_tool=shape_tool,
                color_tool=color_tool,
                parent_label=asm_label,
                sew=sew,
                tolerance=tolerance,
                expand_compounds=expand_compounds,
            )
            if child_lbl is not None:
                has_children = True
        if not has_children:
            return None
        if parent_label is not None:
            loc = TopLoc_Location(rigid_trsf) if rigid_trsf is not None else TopLoc_Location()
            shape_tool.AddComponent(parent_label, asm_label, loc)
        return asm_label

    brep_obj = model.to_brep(sew=sew, tolerance=tolerance)
    if rigid_trsf is not None and parent_label is not None:
        shape = brep_obj.shape
        loc = TopLoc_Location(rigid_trsf)
    else:
        shape = brep_obj.transformed_shape()
        loc = TopLoc_Location()

    if shape is None or shape.IsNull():
        return None

    qcol = rgba_to_quantity_color(getattr(model, "color", None))

    # IGESCAFControl_Writer drops names on leaf TopoDS_Compounds; expanding multi-solid
    # compounds into named XCAF sub-components preserves part names on IGES export.
    if expand_compounds and shape.ShapeType() == TopAbs_COMPOUND:
        sub_shapes: List[TopoDS_Shape] = []
        it = TopoDS_Iterator(shape)
        while it.More():
            sub_shapes.append(it.Value())
            it.Next()
        if len(sub_shapes) > 1:
            sub_asm = shape_tool.NewShape()
            TDataStd_Name.Set_s(sub_asm, TCollection_ExtendedString(str(node_name)))
            for idx, sub in enumerate(sub_shapes, start=1):
                sub_name = f"{node_name}_{idx}"
                sub_lbl = shape_tool.NewShape()
                shape_tool.SetShape(sub_lbl, sub)
                TDataStd_Name.Set_s(sub_lbl, TCollection_ExtendedString(sub_name))
                if qcol is not None:
                    color_tool.SetColor(sub_lbl, qcol, XCAFDoc_ColorGen)
                sub_comp = shape_tool.AddComponent(sub_asm, sub_lbl, TopLoc_Location())
                TDataStd_Name.Set_s(sub_comp, TCollection_ExtendedString(sub_name))
            if parent_label is not None:
                comp_label = shape_tool.AddComponent(parent_label, sub_asm, loc)
                TDataStd_Name.Set_s(comp_label, TCollection_ExtendedString(str(node_name)))
                return comp_label
            return sub_asm

    part_label = shape_tool.NewShape()
    shape_tool.SetShape(part_label, shape)
    TDataStd_Name.Set_s(part_label, TCollection_ExtendedString(str(node_name)))

    if qcol is not None:
        color_tool.SetColor(part_label, qcol, XCAFDoc_ColorGen)

    if parent_label is not None:
        comp_label = shape_tool.AddComponent(parent_label, part_label, loc)
        TDataStd_Name.Set_s(comp_label, TCollection_ExtendedString(str(node_name)))
        return comp_label
    return part_label


def get_label_name(label: "TDF_Label") -> Optional[str]:
    if not label.IsAttribute(TDataStd_Name.GetID_s()):
        return None
    name_attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), name_attr):
        s = name_attr.Get().ToExtString().strip()
        if s:
            return s
    return None


def resolve_shape_color(
    shape: "TopoDS_Shape",
    color_tool: Any,
    default_color: Tuple[int, int, int, int],
) -> Tuple[int, int, int, int]:
    if color_tool is None:
        return default_color
    qcol = Quantity_Color()
    for ctype in (XCAFDoc_ColorGen, XCAFDoc_ColorSurf, XCAFDoc_ColorCurv):
        if color_tool.GetColor(shape, ctype, qcol):
            return quantity_color_to_rgba(qcol, default=default_color) or default_color
    # In STEP, STYLED_ITEM attaches colors to individual child solids/faces rather than
    # the parent TopoDS_Compound, so inspect sub-shapes and faces as fallback.
    if shape.ShapeType() == TopAbs_COMPOUND:
        it = TopoDS_Iterator(shape)
        while it.More():
            sub = it.Value()
            for ctype in (XCAFDoc_ColorGen, XCAFDoc_ColorSurf, XCAFDoc_ColorCurv):
                if color_tool.GetColor(sub, ctype, qcol):
                    return quantity_color_to_rgba(qcol, default=default_color) or default_color
            it.Next()
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    if exp.More():
        face = exp.Current()
        for ctype in (XCAFDoc_ColorGen, XCAFDoc_ColorSurf, XCAFDoc_ColorCurv):
            if color_tool.GetColor(face, ctype, qcol):
                return quantity_color_to_rgba(qcol, default=default_color) or default_color
    return default_color


def get_label_color(
    label: "TDF_Label",
    ref_label: "TDF_Label",
    shape: "TopoDS_Shape",
    color_tool: Any,
    default_color: Tuple[int, int, int, int],
) -> Tuple[int, int, int, int]:
    qcol = Quantity_Color()
    for lbl in (label, ref_label):
        for ctype in (XCAFDoc_ColorGen, XCAFDoc_ColorSurf, XCAFDoc_ColorCurv):
            if color_tool.GetColor_s(lbl, ctype, qcol):
                return quantity_color_to_rgba(qcol, default=default_color) or default_color
    return resolve_shape_color(shape, color_tool, default_color)


def decompose_ocp_shape(
    shape: "TopoDS_Shape",
    name: str,
    color: Tuple[int, int, int, int],
    mesh_resolution: Union[int, Tuple[int, int, int]],
    name_resolver: Optional[Callable[["TopoDS_Shape"], Optional[str]]] = None,
    color_tool: Any = None,
) -> MeshObject:
    """
    Recursively decompose nested TopoDS_Compounds into an ObjectGroup of BRepObjects.
    Compounds consisting solely of individual faces (e.g. IGES surface-based solids)
    are kept together as a single BRepObject.
    """
    if shape is None or shape.IsNull():
        raise RuntimeError(f"Empty or invalid B-rep shape for '{name}'")
    if shape.ShapeType() == TopAbs_COMPOUND:
        sub_shapes: List[TopoDS_Shape] = []
        it = TopoDS_Iterator(shape)
        while it.More():
            sub_shapes.append(it.Value())
            it.Next()
        if len(sub_shapes) > 1 and not all(s.ShapeType() == TopAbs_FACE for s in sub_shapes):
            children: List[MeshObject] = []
            for idx, sub in enumerate(sub_shapes, start=1):
                sub_name = (name_resolver(sub) if name_resolver is not None else None) or f"{name}_{idx}"
                sub_color = resolve_shape_color(sub, color_tool, color)
                children.append(
                    decompose_ocp_shape(
                        sub,
                        name=sub_name,
                        color=sub_color,
                        mesh_resolution=mesh_resolution,
                        name_resolver=name_resolver,
                        color_tool=color_tool,
                    )
                )
            return ObjectGroup(name=name, objects=children)
        if len(sub_shapes) == 1:
            sub = sub_shapes[0]
            sub_name = (name_resolver(sub) if name_resolver is not None else None) or name
            sub_color = resolve_shape_color(sub, color_tool, color)
            return decompose_ocp_shape(
                sub,
                name=sub_name,
                color=sub_color,
                mesh_resolution=mesh_resolution,
                name_resolver=name_resolver,
                color_tool=color_tool,
            )

    leaf_color = resolve_shape_color(shape, color_tool, color)
    return BRepObject(shape, name=name, color=leaf_color, mesh_resolution=mesh_resolution)


def read_xcaf_label(
    label: "TDF_Label",
    shape_tool: Any,
    color_tool: Any,
    default_color: Tuple[int, int, int, int],
    mesh_resolution: Union[int, Tuple[int, int, int]],
    fallback_name: str,
    decompose_compounds: bool = False,
    name_resolver: Optional[Callable[["TopoDS_Shape"], Optional[str]]] = None,
) -> Optional[MeshObject]:
    """Recursively reconstruct an ObjectGroup / BRepObject hierarchy from an XCAF label."""
    ref_label = TDF_Label()
    is_ref = shape_tool.GetReferredShape_s(label, ref_label)
    target_label = ref_label if is_ref else label
    loc = shape_tool.GetLocation_s(label) if is_ref else TopLoc_Location()

    name = get_label_name(label) or get_label_name(target_label) or fallback_name

    if shape_tool.IsAssembly_s(target_label):
        comps = TDF_LabelSequence()
        shape_tool.GetComponents_s(target_label, comps)
        children: List[MeshObject] = []
        for idx in range(1, comps.Length() + 1):
            child_obj = read_xcaf_label(
                comps.Value(idx),
                shape_tool=shape_tool,
                color_tool=color_tool,
                default_color=default_color,
                mesh_resolution=mesh_resolution,
                fallback_name=f"{name}_Part_{idx}",
                decompose_compounds=decompose_compounds,
                name_resolver=name_resolver,
            )
            if child_obj is not None:
                children.append(child_obj)
        grp = ObjectGroup(name=name, objects=children)
        if not loc.IsIdentity():
            grp.transform_matrix = trsf_to_matrix(loc.Transformation())
        return grp

    shape = shape_tool.GetShape_s(target_label)
    if shape is None or shape.IsNull():
        return None

    col = get_label_color(label, target_label, shape, color_tool, default_color)
    if decompose_compounds and shape.ShapeType() == TopAbs_COMPOUND:
        obj = decompose_ocp_shape(
            shape,
            name=name,
            color=col,
            mesh_resolution=mesh_resolution,
            name_resolver=name_resolver,
            color_tool=color_tool,
        )
    else:
        obj = BRepObject(shape, name=name, color=col, mesh_resolution=mesh_resolution)
    if not loc.IsIdentity():
        obj.transform_matrix = trsf_to_matrix(loc.Transformation())
    return obj


__all__ = [
    "BREP_IO_FORMATS",
    "model_to_ocp_shape",
    "transform_to_rigid_trsf",
    "trsf_to_matrix",
    "add_model_to_xcaf",
    "get_label_name",
    "resolve_shape_color",
    "get_label_color",
    "decompose_ocp_shape",
    "read_xcaf_label",
]
