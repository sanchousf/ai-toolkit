"""
B-rep Conversion & Primitive Factory Module.
Converts triangle meshes to faceted B-rep solids/shells and constructs exact
analytic B-rep solids for parametric primitives.
"""

from __future__ import annotations
from typing import Optional, Tuple, Union, Any, Sequence, List
import math
import numpy as np

from ..geometry.enums import OriginMode
from ..common.constants import DEFAULT_CAD_COLOR
from .entities import HAS_OCP, require_ocp
from .brep_object import BRepObject

if HAS_OCP:
    from OCP.gp import gp_Pnt, gp_Dir, gp_Vec, gp_Ax1, gp_Ax2, gp_Trsf
    from OCP.TopoDS import TopoDS, TopoDS_Shell, TopoDS_Compound, TopoDS_Wire, TopoDS_Face
    from OCP.TopAbs import TopAbs_SHELL, TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer, TopExp
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakePolygon,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_Sewing,
        BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_Transform,
    )
    from OCP.BRepPrimAPI import (
        BRepPrimAPI_MakeBox,
        BRepPrimAPI_MakeSphere,
        BRepPrimAPI_MakeCylinder,
        BRepPrimAPI_MakeCone,
        BRepPrimAPI_MakeTorus,
        BRepPrimAPI_MakePrism,
        BRepPrimAPI_MakeRevol,
    )
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipe, BRepOffsetAPI_ThruSections
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.ShapeFix import ShapeFix_Solid, ShapeFix_Face


def _split_mesh_components(faces: np.ndarray) -> List[np.ndarray]:
    """Partition triangle indices into edge-connected components so touching shells sew cleanly."""
    n_faces = len(faces)
    if n_faces == 0:
        return []
    edge_to_faces: dict[Tuple[int, int], List[int]] = {}
    for fi, (a, b, c) in enumerate(faces):
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            key = (u, v) if u < v else (v, u)
            edge_to_faces.setdefault(key, []).append(fi)

    visited = [False] * n_faces
    components: List[np.ndarray] = []
    for start in range(n_faces):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: List[int] = []
        while stack:
            fi = stack.pop()
            comp.append(fi)
            a, b, c = faces[fi]
            for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                key = (u, v) if u < v else (v, u)
                nbrs = edge_to_faces.get(key, ())
                # Only traverse manifold shared edges (2 incident faces) to keep touching shells separate
                if len(nbrs) == 2:
                    for nf in nbrs:
                        if not visited[nf]:
                            visited[nf] = True
                            stack.append(nf)
        components.append(faces[comp])
    return components


def _sew_component_triangles(
    verts: np.ndarray,
    tris: np.ndarray,
    sew: bool,
    tolerance: float,
) -> Optional[Any]:
    """Build planar TopoDS_Faces for a single connected component, sew, and promote closed shells to Solid."""
    sewer = BRepBuilderAPI_Sewing(float(tolerance)) if sew else None
    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)

    face_count = 0
    for i0, i1, i2 in tris:
        p0, p1, p2 = verts[i0], verts[i1], verts[i2]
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
        return None
    if sewer is None:
        return compound

    sewer.Perform()
    sewed = sewer.SewedShape()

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
        return solids[0]
    if len(solids) > 1:
        return _combine_shapes(solids)
    return sewed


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
    Splits disconnected or touching shells into independent manifold components
    before sewing so multi-body meshes (e.g. fasteners) remain valid watertight solids.
    """
    require_ocp()
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int32)
    if len(verts) == 0 or len(tris) == 0:
        compound = TopoDS_Compound()
        BRep_Builder().MakeCompound(compound)
        return BRepObject(compound, name=name, color=color, mesh_resolution=mesh_resolution)

    components = _split_mesh_components(tris) if sew else [tris]
    built_shapes = []
    for comp_tris in components:
        s = _sew_component_triangles(verts, comp_tris, sew=sew, tolerance=tolerance)
        if s is not None:
            built_shapes.append(s)

    if not built_shapes:
        shape = TopoDS_Compound()
        BRep_Builder().MakeCompound(shape)
    else:
        shape = _combine_shapes(built_shapes)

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


def wedge_to_brep(
    dx: float,
    dy: float,
    dz: float,
    ltx: float = 0.0,
    origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
    name: str = "Wedge",
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 16,
) -> BRepObject:
    """Create an exact analytic BRepObject for a 3D Wedge / Trapezoidal Incline."""
    require_ocp()
    mode = OriginMode.from_value(origin_mode)
    hx = float(dx) * 0.5
    hy = float(dy) * 0.5
    h = float(dz)
    clamped_ltx = max(0.0, min(float(dx), float(ltx)))
    z0 = 0.0 if mode == OriginMode.GROUND else -h * 0.5
    z1 = z0 + h

    poly = BRepBuilderAPI_MakePolygon()
    poly.Add(gp_Pnt(-hx, -hy, z0))
    poly.Add(gp_Pnt(hx, -hy, z0))
    poly.Add(gp_Pnt(hx, -hy, z1))
    if clamped_ltx > 1e-6:
        poly.Add(gp_Pnt(hx - clamped_ltx, -hy, z1))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
    shape = BRepPrimAPI_MakePrism(face, gp_Vec(0.0, float(dy), 0.0)).Shape()
    return BRepObject(shape, name=name, color=color, mesh_resolution=mesh_resolution)


def regular_prism_to_brep(
    sides: int,
    radius: float,
    height: float,
    origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
    name: str = "RegularPrism",
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 16,
) -> BRepObject:
    """Create an exact analytic BRepObject for a Regular N-Gon Prism."""
    require_ocp()
    mode = OriginMode.from_value(origin_mode)
    n = max(3, int(sides))
    r = float(radius)
    h = float(height)
    z0 = 0.0 if mode == OriginMode.GROUND else -h * 0.5

    poly = BRepBuilderAPI_MakePolygon()
    for i in range(n):
        theta = 2.0 * math.pi * i / n
        poly.Add(gp_Pnt(r * math.cos(theta), r * math.sin(theta), z0))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
    shape = BRepPrimAPI_MakePrism(face, gp_Vec(0.0, 0.0, h)).Shape()
    return BRepObject(shape, name=name, color=color, mesh_resolution=mesh_resolution)


def rounded_box_to_brep(
    length: float,
    width: float,
    height: float,
    radius: float = 5.0,
    origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
    name: str = "RoundedBox",
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
) -> BRepObject:
    """Create an exact analytic BRepObject for a Box with filleted vertical corners."""
    require_ocp()
    mode = OriginMode.from_value(origin_mode)
    lx, ly, lz = float(length), float(width), float(height)
    z0 = 0.0 if mode == OriginMode.GROUND else -lz * 0.5
    box_shape = BRepPrimAPI_MakeBox(gp_Pnt(-lx * 0.5, -ly * 0.5, z0), lx, ly, lz).Shape()

    max_r = min(lx, ly) * 0.5 - 1e-3
    r = min(max(0.0, float(radius)), max_r)
    if r > 1e-5:
        mk = BRepFilletAPI_MakeFillet(box_shape)
        exp = TopExp_Explorer(box_shape, TopAbs_EDGE)
        seen = []
        while exp.More():
            edge = TopoDS.Edge(exp.Current())
            if not any(edge.IsSame(e) for e in seen):
                seen.append(edge)
                p1 = BRep_Tool.Pnt_s(TopExp.FirstVertex_s(edge, True))
                p2 = BRep_Tool.Pnt_s(TopExp.LastVertex_s(edge, True))
                if abs(p1.X() - p2.X()) < 1e-5 and abs(p1.Y() - p2.Y()) < 1e-5 and abs(p1.Z() - p2.Z()) > 1e-4:
                    mk.Add(r, edge)
            exp.Next()
        mk.Build()
        if mk.IsDone():
            box_shape = mk.Shape()

    return BRepObject(box_shape, name=name, color=color, mesh_resolution=mesh_resolution)


def _coords_to_wire(coords_3d: np.ndarray) -> Optional["TopoDS_Wire"]:
    """Build a closed OCP TopoDS_Wire from a sequence of 3D points."""
    pts = np.asarray(coords_3d, dtype=np.float64)
    if len(pts) < 3:
        return None
    if np.linalg.norm(pts[0] - pts[-1]) < 1e-7:
        pts = pts[:-1]
    if len(pts) < 3:
        return None
    poly = BRepBuilderAPI_MakePolygon()
    prev = None
    count = 0
    for p in pts:
        if prev is not None and np.linalg.norm(p - prev) < 1e-7:
            continue
        poly.Add(gp_Pnt(float(p[0]), float(p[1]), float(p[2])))
        prev = p
        count += 1
    if count < 3:
        return None
    poly.Close()
    return poly.Wire() if poly.IsDone() else None


def _sketch_to_faces(sketch: Any, z_offset: float = 0.0) -> List["TopoDS_Face"]:
    """Convert a Sketch2D's Shapely polygon(s) into OCP planar TopoDS_Face(s) with holes."""
    if sketch is None or getattr(sketch, "is_empty", True):
        return []
    geom = sketch.geometry
    polys = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    faces: List[TopoDS_Face] = []
    for poly in polys:
        if poly.is_empty or poly.area <= 1e-9:
            continue
        ext_2d = np.asarray(poly.exterior.coords, dtype=np.float64)
        ext_3d = sketch.plane.to_3d(ext_2d, z_offset=z_offset)
        outer_wire = _coords_to_wire(ext_3d)
        if outer_wire is None:
            continue
        face_maker = BRepBuilderAPI_MakeFace(outer_wire, True)
        if not face_maker.IsDone():
            continue
        for interior in poly.interiors:
            int_2d = np.asarray(interior.coords, dtype=np.float64)
            int_3d = sketch.plane.to_3d(int_2d, z_offset=z_offset)
            hole_wire = _coords_to_wire(int_3d)
            if hole_wire is not None:
                face_maker.Add(hole_wire)
        face = face_maker.Face()
        fixer = ShapeFix_Face(face)
        fixer.Perform()
        faces.append(fixer.Face())
    return faces


def _apply_ground_z_offset(shape: Any, origin_mode: Union[OriginMode, str]) -> Any:
    """Shift an OCP shape along Z so min(Z) == 0 when OriginMode.GROUND is requested."""
    mode = OriginMode.from_value(origin_mode)
    if mode != OriginMode.GROUND:
        return shape
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    if box.IsVoid():
        return shape
    min_z = float(box.CornerMin().Z())
    if abs(min_z) < 1e-7:
        return shape
    trsf = gp_Trsf()
    trsf.SetTranslation(gp_Vec(0.0, 0.0, -min_z))
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def _combine_shapes(shapes: Sequence[Any]) -> Any:
    if len(shapes) == 1:
        return shapes[0]
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    for s in shapes:
        builder.Add(comp, s)
    return comp


def extrude_sketch_to_brep(
    sketch: Any,
    height: float = 20.0,
    both_directions: bool = False,
    origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
    name: str = "Extrude",
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
) -> Optional[BRepObject]:
    """Create an exact BRepObject by extruding a Sketch2D along its WorkPlane normal."""
    require_ocp()
    h = float(height)
    z_start = -h * 0.5 if both_directions else 0.0
    faces = _sketch_to_faces(sketch, z_offset=z_start)
    if not faces:
        return None
    n = np.asarray(sketch.plane.normal, dtype=np.float64)
    vec = gp_Vec(float(n[0] * h), float(n[1] * h), float(n[2] * h))
    solids = [BRepPrimAPI_MakePrism(f, vec).Shape() for f in faces]
    shape = _apply_ground_z_offset(_combine_shapes(solids), origin_mode)
    return BRepObject(shape, name=name, color=color, mesh_resolution=mesh_resolution)


def revolve_sketch_to_brep(
    sketch: Any,
    axis: str = "Z",
    angle_deg: float = 360.0,
    origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
    name: str = "Revolve",
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
) -> Optional[BRepObject]:
    """Create an exact BRepObject by revolving a Sketch2D around X, Y, or Z."""
    require_ocp()
    faces = _sketch_to_faces(sketch, z_offset=0.0)
    if not faces:
        return None
    ax_upper = str(axis).upper()
    if ax_upper == "X":
        ax_dir = gp_Dir(1.0, 0.0, 0.0)
    elif ax_upper == "Y":
        ax_dir = gp_Dir(0.0, 1.0, 0.0)
    else:
        ax_dir = gp_Dir(0.0, 0.0, 1.0)
    ax1 = gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), ax_dir)
    angle_rad = math.radians(max(1.0, min(360.0, float(angle_deg))))
    solids = [BRepPrimAPI_MakeRevol(f, ax1, angle_rad).Shape() for f in faces]
    shape = _apply_ground_z_offset(_combine_shapes(solids), origin_mode)
    return BRepObject(shape, name=name, color=color, mesh_resolution=mesh_resolution)


def sweep_sketch_to_brep(
    sketch: Any,
    path: np.ndarray,
    origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
    name: str = "Sweep",
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
) -> Optional[BRepObject]:
    """Create a BRepObject by sweeping a Sketch2D along a 3D polyline spine."""
    require_ocp()
    pts = np.asarray(path, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 2:
        return None
    poly = BRepBuilderAPI_MakePolygon()
    for p in pts:
        poly.Add(gp_Pnt(float(p[0]), float(p[1]), float(p[2])))
    if not poly.IsDone():
        return None
    spine = poly.Wire()

    tangent = pts[1] - pts[0]
    t_norm = float(np.linalg.norm(tangent))
    if t_norm < 1e-8:
        return None
    from ..modeling.sketch import WorkPlane, Sketch2D
    start_plane = WorkPlane(origin=pts[0], normal=tangent / t_norm)
    positioned_sketch = Sketch2D(geometry=sketch.geometry, plane=start_plane)
    faces = _sketch_to_faces(positioned_sketch, z_offset=0.0)
    if not faces:
        return None
    solids = []
    for f in faces:
        pipe = BRepOffsetAPI_MakePipe(spine, f)
        pipe.Build()
        if pipe.IsDone():
            solids.append(pipe.Shape())
    if not solids:
        return None
    shape = _apply_ground_z_offset(_combine_shapes(solids), origin_mode)
    return BRepObject(shape, name=name, color=color, mesh_resolution=mesh_resolution)


def loft_sketches_to_brep(
    sketches: Sequence[Any],
    origin_mode: Union[OriginMode, str] = OriginMode.GROUND,
    name: str = "Loft",
    color: Tuple[int, int, int, int] = DEFAULT_CAD_COLOR,
    mesh_resolution: Union[int, Tuple[int, int, int]] = 32,
) -> Optional[BRepObject]:
    """Create a BRepObject by lofting a smooth solid through 2+ Sketch2D sections."""
    require_ocp()
    valid = [s for s in sketches if s is not None and not getattr(s, "is_empty", True)]
    if len(valid) < 2:
        return None
    loft = BRepOffsetAPI_ThruSections(True, False)
    added = 0
    for s in valid:
        geom = s.geometry
        poly = list(geom.geoms)[0] if hasattr(geom, "geoms") else geom
        ext_2d = np.asarray(poly.exterior.coords, dtype=np.float64)
        ext_3d = s.plane.to_3d(ext_2d, z_offset=0.0)
        wire = _coords_to_wire(ext_3d)
        if wire is not None:
            loft.AddWire(wire)
            added += 1
    if added < 2:
        return None
    loft.Build()
    if not loft.IsDone():
        return None
    shape = _apply_ground_z_offset(loft.Shape(), origin_mode)
    return BRepObject(shape, name=name, color=color, mesh_resolution=mesh_resolution)
