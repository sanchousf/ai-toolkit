"""
B-rep Conversion & Primitive Factory Module.
Converts triangle meshes to faceted B-rep solids/shells and constructs exact
analytic B-rep solids for parametric primitives.
"""

from __future__ import annotations
from typing import Optional, Tuple, Union, Any
import numpy as np

from ..geometry.enums import OriginMode
from ..common.constants import DEFAULT_CAD_COLOR
from .entities import HAS_OCP, require_ocp
from .brep_object import BRepObject

if HAS_OCP:
    from OCP.gp import gp_Pnt, gp_Dir, gp_Ax2
    from OCP.TopoDS import TopoDS, TopoDS_Shell, TopoDS_Compound
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakePolygon,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_Sewing,
        BRepBuilderAPI_MakeSolid,
    )
    from OCP.BRepPrimAPI import (
        BRepPrimAPI_MakeBox,
        BRepPrimAPI_MakeSphere,
        BRepPrimAPI_MakeCylinder,
        BRepPrimAPI_MakeCone,
        BRepPrimAPI_MakeTorus,
    )
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.ShapeFix import ShapeFix_Solid


def mesh_to_brep(
    vertices: np.ndarray,
    faces: np.ndarray,
    name: str = "MeshBRep",
    sew: bool = True,
    tolerance: float = 1e-4,
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
) -> BRepObject:
    """
    Convert a triangle mesh (vertices, faces) into a faceted BRepObject.
    Builds planar TopoDS_Face elements for each triangle, sews shared edges,
    and promotes closed shells to a TopoDS_Solid when possible.
    """
    require_ocp()
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int32)
    if len(verts) == 0 or len(tris) == 0:
        compound = TopoDS_Compound()
        BRep_Builder().MakeCompound(compound)
        return BRepObject(compound, name=name, color=color, mesh_resolution=mesh_resolution)

    sewer = BRepBuilderAPI_Sewing(float(tolerance)) if sew else None
    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)

    face_count = 0
    for i0, i1, i2 in tris:
        p0, p1, p2 = verts[i0], verts[i1], verts[i2]
        # Skip degenerate triangles
        if np.linalg.norm(np.cross(p1 - p0, p2 - p0)) < 1e-10:
            continue
        poly = BRepBuilderAPI_MakePolygon(
            gp_Pnt(float(p0[0]), float(p0[1]), float(p0[2])),
            gp_Pnt(float(p1[0]), float(p1[1]), float(p1[2])),
            gp_Pnt(float(p2[0]), float(p2[1]), float(p2[2])),
            True,
        )
        if not poly.IsDone():
            continue
        face_maker = BRepBuilderAPI_MakeFace(poly.Wire(), True)
        if not face_maker.IsDone():
            continue
        face = face_maker.Face()
        if sewer is not None:
            sewer.Add(face)
        else:
            builder.Add(compound, face)
        face_count += 1

    if face_count == 0:
        return BRepObject(compound, name=name, color=color, mesh_resolution=mesh_resolution)

    if sewer is None:
        return BRepObject(compound, name=name, color=color, mesh_resolution=mesh_resolution)

    sewer.Perform()
    sewed = sewer.SewedShape()

    # Promote closed shell(s) to Solid when possible
    shell_exp = TopExp_Explorer(sewed, TopAbs_SHELL)
    solids = []
    while shell_exp.More():
        shell = TopoDS.Shell(shell_exp.Current())
        if shell.Closed():
            solid_maker = BRepBuilderAPI_MakeSolid(shell)
            if solid_maker.IsDone():
                solid = solid_maker.Solid()
                fixer = ShapeFix_Solid(solid)
                fixer.Perform()
                solids.append(fixer.Solid())
        shell_exp.Next()

    if len(solids) == 1:
        shape = solids[0]
    elif len(solids) > 1:
        comp = TopoDS_Compound()
        b = BRep_Builder()
        b.MakeCompound(comp)
        for s in solids:
            b.Add(comp, s)
        shape = comp
    else:
        shape = sewed

    return BRepObject(shape, name=name, color=color, mesh_resolution=mesh_resolution)


def box_to_brep(
    length: float,
    width: float,
    height: float,
    origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
    name: str = "Box",
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 16,
) -> BRepObject:
    """Create an exact analytic BRepObject for a 3D Box."""
    require_ocp()
    mode = OriginMode.from_value(origin_mode)
    z0 = 0.0 if mode == OriginMode.GROUND else -float(height) * 0.5
    p_min = gp_Pnt(-float(length) * 0.5, -float(width) * 0.5, z0)
    shape = BRepPrimAPI_MakeBox(p_min, float(length), float(width), float(height)).Shape()
    return BRepObject(shape, name=name, color=color, mesh_resolution=mesh_resolution)


def sphere_to_brep(
    radius: float,
    origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
    name: str = "Sphere",
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
) -> BRepObject:
    """Create an exact analytic BRepObject for a 3D Sphere."""
    require_ocp()
    mode = OriginMode.from_value(origin_mode)
    cz = float(radius) if mode == OriginMode.GROUND else 0.0
    shape = BRepPrimAPI_MakeSphere(gp_Pnt(0.0, 0.0, cz), float(radius)).Shape()
    return BRepObject(shape, name=name, color=color, mesh_resolution=mesh_resolution)


def cylinder_to_brep(
    radius: float,
    height: float,
    origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
    name: str = "Cylinder",
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
) -> BRepObject:
    """Create an exact analytic BRepObject for a 3D Cylinder."""
    require_ocp()
    mode = OriginMode.from_value(origin_mode)
    z0 = 0.0 if mode == OriginMode.GROUND else -float(height) * 0.5
    ax2 = gp_Ax2(gp_Pnt(0.0, 0.0, z0), gp_Dir(0.0, 0.0, 1.0))
    shape = BRepPrimAPI_MakeCylinder(ax2, float(radius), float(height)).Shape()
    return BRepObject(shape, name=name, color=color, mesh_resolution=mesh_resolution)


def cone_to_brep(
    base_radius: float,
    top_radius: float,
    height: float,
    origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
    name: str = "Cone",
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
) -> BRepObject:
    """Create an exact analytic BRepObject for a 3D Cone / Frustum."""
    require_ocp()
    mode = OriginMode.from_value(origin_mode)
    z0 = 0.0 if mode == OriginMode.GROUND else -float(height) * 0.5
    ax2 = gp_Ax2(gp_Pnt(0.0, 0.0, z0), gp_Dir(0.0, 0.0, 1.0))
    r1 = max(0.0, float(base_radius))
    r2 = max(0.0, float(top_radius))
    shape = BRepPrimAPI_MakeCone(ax2, r1, r2, float(height)).Shape()
    return BRepObject(shape, name=name, color=color, mesh_resolution=mesh_resolution)


def torus_to_brep(
    major_radius: float,
    tube_radius: float,
    origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
    name: str = "Torus",
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
) -> BRepObject:
    """Create an exact analytic BRepObject for a 3D Torus."""
    require_ocp()
    mode = OriginMode.from_value(origin_mode)
    cz = float(tube_radius) if mode == OriginMode.GROUND else 0.0
    ax2 = gp_Ax2(gp_Pnt(0.0, 0.0, cz), gp_Dir(0.0, 0.0, 1.0))
    shape = BRepPrimAPI_MakeTorus(ax2, float(major_radius), float(tube_radius)).Shape()
    return BRepObject(shape, name=name, color=color, mesh_resolution=mesh_resolution)


def capsule_to_brep(
    radius: float,
    height: float,
    origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
    name: str = "Capsule",
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
) -> BRepObject:
    """Create an exact analytic BRepObject for a 3D Capsule (cylinder + 2 hemispherical caps)."""
    require_ocp()
    mode = OriginMode.from_value(origin_mode)
    r = float(radius)
    h = float(height)
    total_h = h + 2.0 * r
    z_base = 0.0 if mode == OriginMode.GROUND else -total_h * 0.5
    z_a = z_base + r
    z_b = z_base + r + h

    s1 = BRepPrimAPI_MakeSphere(gp_Pnt(0.0, 0.0, z_a), r).Shape()
    s2 = BRepPrimAPI_MakeSphere(gp_Pnt(0.0, 0.0, z_b), r).Shape()
    if h > 1e-6:
        ax2 = gp_Ax2(gp_Pnt(0.0, 0.0, z_a), gp_Dir(0.0, 0.0, 1.0))
        cyl = BRepPrimAPI_MakeCylinder(ax2, r, h).Shape()
        f1 = BRepAlgoAPI_Fuse(cyl, s1)
        f1.Build()
        f2 = BRepAlgoAPI_Fuse(f1.Shape(), s2)
        f2.Build()
        shape = f2.Shape()
    else:
        shape = s1
    return BRepObject(shape, name=name, color=color, mesh_resolution=mesh_resolution)
