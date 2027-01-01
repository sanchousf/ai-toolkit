import math
import pytest
import numpy as np

from cad.core.brep import (
    HAS_OCP,
    BRepObject,
    BRepPoint,
    BRepEdge,
    BRepPlane,
    mesh_to_brep,
)
from cad.core.geometry.enums import EvaluationPath, OriginMode
from cad.core.geometry.object import MeshObject
from cad.core.geometry.part import CADPart
from cad.core.primitives import (
    BoxModel,
    SphereModel,
    CylinderModel,
    ConeModel,
    TorusModel,
    CapsuleModel,
)
from cad.core.sdf import (
    SDFModel,
    SDFGroup,
    UnionOp,
    DifferenceOp,
    IntersectionOp,
    resolve_evaluation_path,
)


pytestmark = pytest.mark.skipif(not HAS_OCP, reason="cadquery-ocp is not installed")


def test_brep_point_edge_plane():
    p1 = BRepPoint(0.0, 0.0, 0.0)
    p2 = BRepPoint(10.0, 0.0, 0.0)
    assert math.isclose(p1.distance_to(p2), 10.0, rel_tol=1e-6)

    edge = BRepEdge.from_points(p1, p2)
    assert edge.curve_type == "line"
    assert math.isclose(edge.length, 10.0, rel_tol=1e-6)
    pts = edge.discretize(num_points=5)
    assert pts.shape == (5, 3)
    assert np.allclose(pts[0], [0.0, 0.0, 0.0], atol=1e-5)
    assert np.allclose(pts[-1], [10.0, 0.0, 0.0], atol=1e-5)

    circ = BRepEdge.circle(center=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), radius=5.0)
    assert circ.curve_type == "circle"
    assert math.isclose(circ.length, 2.0 * math.pi * 5.0, rel_tol=1e-4)

    plane = BRepPlane(origin=(0.0, 0.0, 5.0), normal=(0.0, 0.0, 1.0), width=20.0, height=10.0)
    assert math.isclose(plane.area, 200.0, rel_tol=1e-5)
    assert math.isclose(plane.distance_to((3.0, 4.0, 8.0)), 3.0, rel_tol=1e-6)
    proj = plane.project_point((3.0, 4.0, 8.0))
    assert np.allclose(proj.coords, [3.0, 4.0, 5.0], atol=1e-6)


def test_primitives_to_brep_and_curvature_adaptive_triangulation():
    box = BoxModel(10.0, 20.0, 30.0, origin_mode=OriginMode.GROUND)
    box_brep = box.to_brep()
    assert isinstance(box_brep, BRepObject)
    assert isinstance(box_brep, MeshObject)
    assert box_brep.is_valid()
    assert box_brep.num_faces == 6
    assert box_brep.num_edges == 12
    assert box_brep.num_vertices == 8
    assert len(box_brep.planes()) == 6
    assert math.isclose(box_brep.volume(), 6000.0, rel_tol=1e-4)
    # Planar box faces need only 12 triangles even at high resolution
    box_brep.triangulate(resolution=64)
    assert len(box_brep.faces) == 12

    sphere = SphereModel(10.0, origin_mode=OriginMode.CENTER)
    sph_brep = sphere.to_brep()
    assert sph_brep.is_valid()
    assert math.isclose(sph_brep.volume(), (4.0 / 3.0) * math.pi * (10.0 ** 3), rel_tol=1e-4)
    sph_brep.triangulate(resolution=12)
    coarse_tris = len(sph_brep.faces)
    sph_brep.triangulate(resolution=64)
    fine_tris = len(sph_brep.faces)
    assert fine_tris > coarse_tris

    cyl = CylinderModel(5.0, 20.0, origin_mode=OriginMode.GROUND).to_brep()
    assert math.isclose(cyl.volume(), math.pi * 25.0 * 20.0, rel_tol=1e-4)

    cone = ConeModel(5.0, 0.0, 12.0, origin_mode=OriginMode.GROUND).to_brep()
    assert math.isclose(cone.volume(), (1.0 / 3.0) * math.pi * 25.0 * 12.0, rel_tol=1e-4)

    torus = TorusModel(10.0, 2.0, origin_mode=OriginMode.CENTER).to_brep()
    assert math.isclose(torus.volume(), 2.0 * (math.pi ** 2) * 10.0 * (2.0 ** 2), rel_tol=1e-4)

    capsule = CapsuleModel(3.0, 10.0, origin_mode=OriginMode.GROUND).to_brep()
    expected_cap_vol = math.pi * 9.0 * 10.0 + (4.0 / 3.0) * math.pi * 27.0
    assert math.isclose(capsule.volume(), expected_cap_vol, rel_tol=1e-3)


def test_mesh_and_sdf_and_part_to_brep():
    # Arbitrary MeshObject -> faceted BRepObject
    box = BoxModel(10.0, 10.0, 10.0, origin_mode=OriginMode.CENTER)
    raw_mesh = MeshObject(name="RawBox", vertices=box.vertices, faces=box.faces)
    faceted = raw_mesh.to_brep()
    assert isinstance(faceted, BRepObject)
    assert faceted.num_faces == len(box.faces)
    assert math.isclose(faceted.volume(), 1000.0, rel_tol=1e-3)

    # CADPart -> BRepObject
    part = CADPart(name="BoxPart", base_object=box)
    part_brep = part.to_brep()
    assert isinstance(part_brep, BRepObject)
    assert math.isclose(part_brep.volume(), 1000.0, rel_tol=1e-3)

    # SDFModel -> BRepObject
    sdf_sph = SDFModel(
        lambda p: np.linalg.norm(p, axis=-1) - 6.0,
        bounding_box=((-7, -7, -7), (7, 7, 7)),
        resolution=20,
    )
    sdf_brep = sdf_sph.to_brep()
    assert isinstance(sdf_brep, BRepObject)
    assert len(sdf_brep.faces) > 0


def test_brep_to_sdf_precise_and_approximate():
    sph = SphereModel(10.0, origin_mode=OriginMode.CENTER).to_brep()

    # Single-point queries default to precise OCCT evaluation
    assert math.isclose(sph.signed_distance_local(np.array([0.0, 0.0, 0.0])), -10.0, abs_tol=1e-4)
    assert math.isclose(sph.signed_distance_local(np.array([10.0, 0.0, 0.0])), 0.0, abs_tol=1e-4)
    assert math.isclose(sph.signed_distance_local(np.array([15.0, 0.0, 0.0])), 5.0, abs_tol=1e-4)

    # Batch grid query defaults to fast TriangleMeshSDF approximation
    grid = np.array([[0.0, 0.0, 0.0], [15.0, 0.0, 0.0]], dtype=np.float32)
    approx_d = sph.signed_distance_local(grid)
    assert approx_d.shape == (2,)
    assert approx_d[0] < -9.0
    assert approx_d[1] > 4.5

    # Explicit precise batch query
    precise_d = sph.signed_distance_local(grid, precise=True)
    assert np.allclose(precise_d, [-10.0, 5.0], atol=1e-4)

    # Convert to SDFModel
    sdf_model = sph.to_sdf(resolution=24, precise=False)
    assert isinstance(sdf_model, SDFModel)
    assert len(sdf_model.faces) > 0


def test_brep_booleans_and_evaluation_path():
    b1 = BoxModel(10.0, 10.0, 10.0, origin_mode=OriginMode.CENTER).to_brep()
    c1 = CylinderModel(3.0, 20.0, origin_mode=OriginMode.CENTER).to_brep()

    # Direct B-rep boolean
    diff = b1.boolean_difference(c1)
    expected_vol = 1000.0 - math.pi * (3.0 ** 2) * 10.0
    assert math.isclose(diff.volume(), expected_vol, rel_tol=1e-3)

    # AUTO path with BRepObject -> BREP
    path = resolve_evaluation_path(DifferenceOp(), [b1, c1], EvaluationPath.AUTO)
    assert path == EvaluationPath.BREP

    grp = SDFGroup("BRepCut", objects=[b1, c1], op=DifferenceOp(), path=EvaluationPath.AUTO)
    assert grp.get_result_type() is BRepObject
    assert not grp.is_sdf_object
    assert len(grp.faces) > 0
    grp_brep = grp.to_brep()
    assert math.isclose(grp_brep.volume(), expected_vol, rel_tol=1e-3)

    # Explicit BREP path on primitives
    p_box = BoxModel(10.0, 10.0, 10.0, origin_mode=OriginMode.CENTER)
    p_cyl = CylinderModel(3.0, 20.0, origin_mode=OriginMode.CENTER)
    grp_forced = SDFGroup("ForcedBRep", objects=[p_box, p_cyl], op=DifferenceOp(), path=EvaluationPath.BREP)
    assert grp_forced.get_result_type() is BRepObject
    assert math.isclose(grp_forced.to_brep().volume(), expected_vol, rel_tol=1e-3)


def test_brep_scene_explorer_icons():
    from cad.viewer.icons import get_object_icon, get_object_type_icon

    assert get_object_type_icon(BRepObject) == "💎"
    assert get_object_icon(BRepObject) == "💎"

    box_brep = BoxModel(10.0, 10.0, 10.0).to_brep()
    assert "💎" in get_object_icon(box_brep)

    grp = SDFGroup(
        "BRepGroup",
        objects=[box_brep, CylinderModel(2.0, 12.0).to_brep()],
        op=DifferenceOp(),
        path=EvaluationPath.BREP,
    )
    assert "💎" in get_object_icon(grp)


def test_remaining_primitives_to_brep():
    from cad.core.primitives import WedgeModel, RegularPrismModel, RoundedBoxModel

    # Sharp wedge: V = 0.5 * dx * dy * dz
    w_sharp = WedgeModel(dx=20.0, dy=10.0, dz=12.0, ltx=0.0, origin_mode=OriginMode.GROUND).to_brep()
    assert w_sharp.is_valid()
    assert w_sharp.num_faces == 5
    assert math.isclose(w_sharp.volume(), 0.5 * 20.0 * 10.0 * 12.0, rel_tol=1e-4)

    # Truncated wedge: V = 0.5 * (dx + ltx) * dy * dz
    w_trunc = WedgeModel(dx=20.0, dy=10.0, dz=12.0, ltx=8.0, origin_mode=OriginMode.CENTER).to_brep()
    assert w_trunc.is_valid()
    assert w_trunc.num_faces == 6
    assert math.isclose(w_trunc.volume(), 0.5 * (20.0 + 8.0) * 10.0 * 12.0, rel_tol=1e-4)

    # Hexagonal prism: V = (3 * sqrt(3) / 2) * r^2 * h
    hex_p = RegularPrismModel(sides=6, radius=10.0, height=15.0, origin_mode=OriginMode.GROUND).to_brep()
    assert hex_p.is_valid()
    assert hex_p.num_faces == 8
    expected_hex_vol = (3.0 * math.sqrt(3.0) / 2.0) * (10.0 ** 2) * 15.0
    assert math.isclose(hex_p.volume(), expected_hex_vol, rel_tol=1e-4)

    # RoundedBox: 6 planar + 4 cylindrical faces = 10 faces
    rbox = RoundedBoxModel(length=30.0, width=20.0, height=10.0, radius=4.0, origin_mode=OriginMode.GROUND).to_brep()
    assert rbox.is_valid()
    assert rbox.num_faces == 10
    expected_rb_vol = (30.0 * 20.0 - (4.0 - math.pi) * (4.0 ** 2)) * 10.0
    assert math.isclose(rbox.volume(), expected_rb_vol, rel_tol=1e-3)


def test_modeling_operations_to_brep():
    from cad.core.modeling.sketch import Sketch2D, WorkPlane
    from cad.core.modeling.operations import ExtrusionModel, RevolveModel, SweepModel, LoftModel

    # 1. Extrusion with hole
    plate_sk = Sketch2D.rectangle(20.0, 20.0).difference(Sketch2D.circle(4.0))
    ext_brep = ExtrusionModel(plate_sk, height=10.0, origin_mode=OriginMode.GROUND).to_brep()
    assert isinstance(ext_brep, BRepObject)
    assert ext_brep.is_valid()
    expected_ext_vol = (400.0 - math.pi * 16.0) * 10.0
    assert math.isclose(ext_brep.volume(), expected_ext_vol, rel_tol=2e-2)

    # 2. Revolve (ring on XZ plane revolved around Z)
    rev_sk = Sketch2D.rectangle(4.0, 10.0, center=(10.0, 5.0), plane=WorkPlane.xz())
    rev_brep = RevolveModel(rev_sk, axis="Z", angle_deg=360.0, origin_mode=OriginMode.GROUND).to_brep()
    assert isinstance(rev_brep, BRepObject)
    assert rev_brep.is_valid()
    expected_rev_vol = math.pi * ((12.0 ** 2) - (8.0 ** 2)) * 10.0
    assert math.isclose(rev_brep.volume(), expected_rev_vol, rel_tol=1e-3)

    # 3. Sweep along straight/L path
    sw_sk = Sketch2D.rectangle(4.0, 4.0)
    sw_path = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 20.0]], dtype=np.float32)
    sw_brep = SweepModel(sw_sk, path=sw_path, origin_mode=OriginMode.GROUND).to_brep()
    assert isinstance(sw_brep, BRepObject)
    assert sw_brep.is_valid()
    assert math.isclose(sw_brep.volume(), 16.0 * 20.0, rel_tol=1e-2)

    # 4. Loft between two rectangles at z=0 and z=15
    s0 = Sketch2D.rectangle(10.0, 10.0, plane=WorkPlane.xy(z=0.0))
    s1 = Sketch2D.rectangle(6.0, 6.0, plane=WorkPlane.xy(z=15.0))
    loft_brep = LoftModel(sketches=[s0, s1], origin_mode=OriginMode.GROUND).to_brep()
    assert isinstance(loft_brep, BRepObject)
    assert loft_brep.is_valid()
    expected_loft_vol = (15.0 / 3.0) * (100.0 + 36.0 + math.sqrt(100.0 * 36.0))
    assert math.isclose(loft_brep.volume(), expected_loft_vol, rel_tol=2e-2)


def test_brep_fillet_chamfer_and_introspection():
    from cad.core.introspection import get_operations_schema

    box = BoxModel(20.0, 20.0, 20.0, origin_mode=OriginMode.CENTER).to_brep()
    orig_vol = box.volume()

    filleted = box.fillet(2.0)
    assert filleted.is_valid()
    assert filleted.volume() < orig_vol
    assert filleted.num_faces > box.num_faces

    # Selective edge chamfer (first 2 edges)
    chamfered = box.chamfer(2.0, edges=box.edges()[:2])
    assert chamfered.is_valid()
    assert chamfered.volume() < orig_vol
    assert chamfered.num_faces == box.num_faces + 2

    ops_schema = get_operations_schema()
    assert "BRepFillet" in ops_schema
    assert "BRepChamfer" in ops_schema
    assert "BRepBoolean" in ops_schema


def test_brep_step_iges_brep_export_import_roundtrip(tmp_path):
    from cad.core.geometry import ObjectGroup
    from cad.core.io import CADExporter, CADLoader
    from cad.core.common.capabilities import get_available_formats

    fmts = get_available_formats()
    assert "STEP" in fmts and "IGES" in fmts and "BREP" in fmts

    # Single filleted BRepObject
    box = BoxModel(20.0, 15.0, 10.0, origin_mode=OriginMode.GROUND).to_brep().fillet(2.0)
    expected_vol = box.volume()

    # 1. STEP file & bytes round-trip
    step_path = tmp_path / "part.step"
    CADExporter.export(box, step_path)
    assert step_path.is_file() and step_path.stat().st_size > 0
    loaded_step = CADLoader.load(step_path)
    assert isinstance(loaded_step, BRepObject)
    assert loaded_step.is_valid()
    assert math.isclose(loaded_step.volume(), expected_vol, rel_tol=1e-3)

    step_bytes = CADExporter.export_to_bytes(box, "step")
    loaded_step_mem = CADLoader.load_from_bytes(step_bytes, "step", name="mem_step")
    assert isinstance(loaded_step_mem, BRepObject)
    assert math.isclose(loaded_step_mem.volume(), expected_vol, rel_tol=1e-3)

    # 2. Native BREP file & bytes round-trip
    brep_path = tmp_path / "part.brep"
    CADExporter.export(box, brep_path)
    assert brep_path.is_file() and brep_path.stat().st_size > 0
    loaded_brep = CADLoader.load(brep_path)
    assert isinstance(loaded_brep, BRepObject)
    assert loaded_brep.num_faces == box.num_faces
    assert math.isclose(loaded_brep.volume(), expected_vol, rel_tol=1e-4)

    brep_bytes = CADExporter.export_to_bytes(box, "brep")
    loaded_brep_mem = CADLoader.load_from_bytes(brep_bytes, "brep", name="mem_brep")
    assert isinstance(loaded_brep_mem, BRepObject)
    assert math.isclose(loaded_brep_mem.volume(), expected_vol, rel_tol=1e-4)

    # 3. IGES file & bytes round-trip
    iges_path = tmp_path / "part.iges"
    CADExporter.export(box, iges_path)
    assert iges_path.is_file() and iges_path.stat().st_size > 0
    loaded_iges = CADLoader.load(iges_path)
    assert isinstance(loaded_iges, BRepObject)
    assert loaded_iges.num_faces > 0
    assert math.isclose(loaded_iges.surface_area(), box.surface_area(), rel_tol=1e-2)

    iges_bytes = CADExporter.export_to_bytes(box, "iges")
    loaded_iges_mem = CADLoader.load_from_bytes(iges_bytes, "iges", name="mem_iges")
    assert isinstance(loaded_iges_mem, BRepObject)
    assert loaded_iges_mem.num_faces > 0

    # 4. Multi-part ObjectGroup assembly export to STEP (preserves hierarchy, names, and colors via XCAF)
    b_left = BoxModel(10.0, 10.0, 10.0, origin_mode=OriginMode.GROUND, name="LeftBox", color=(52, 101, 164, 255)).translate(-15.0, 0.0, 0.0)
    c_right = CylinderModel(4.0, 10.0, origin_mode=OriginMode.GROUND, color=(200, 80, 60, 255)).translate(15.0, 0.0, 0.0)
    c_right.name = "RightCyl"
    asm = ObjectGroup("Assembly", objects=[b_left, c_right])
    asm_path = tmp_path / "assembly.step"
    CADExporter.export(asm, asm_path)
    loaded_asm = CADLoader.load(asm_path)
    assert isinstance(loaded_asm, ObjectGroup)
    assert loaded_asm.name == "Assembly"
    assert len(loaded_asm.children) == 2
    by_name = {c.name: c for c in loaded_asm.children}
    assert set(by_name.keys()) == {"LeftBox", "RightCyl"}
    assert tuple(by_name["LeftBox"].color) == (52, 101, 164, 255)
    assert tuple(by_name["RightCyl"].color) == (200, 80, 60, 255)
    total_vol = sum(c.volume() for c in loaded_asm.children)
    assert math.isclose(total_vol, 1000.0 + math.pi * 16.0 * 10.0, rel_tol=1e-3)

    # 5. Multi-part ObjectGroup assembly export to IGES & BREP preserves hierarchy (and IGES preserves part names)
    asm_iges_path = tmp_path / "assembly.iges"
    CADExporter.export(asm, asm_iges_path)
    loaded_iges_asm = CADLoader.load(asm_iges_path)
    assert isinstance(loaded_iges_asm, ObjectGroup)
    assert loaded_iges_asm.name == "Assembly"
    assert len(loaded_iges_asm.children) == 2
    assert {c.name for c in loaded_iges_asm.children} == {"LeftBox", "RightCyl"}

    asm_brep_path = tmp_path / "assembly.brep"
    CADExporter.export(asm, asm_brep_path)
    loaded_brep_asm = CADLoader.load(asm_brep_path)
    assert isinstance(loaded_brep_asm, ObjectGroup)
    assert len(loaded_brep_asm.children) == 2


def test_brep_entities_full_api():
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    # BRepPoint construction variants & accessors
    p_xyz = BRepPoint(1.0, 2.0, 3.0)
    p_gp = BRepPoint(gp_Pnt(4.0, 5.0, 6.0))
    p_seq = BRepPoint([1.0, 2.0, 3.0])
    p_vtx = BRepPoint(p_xyz.vertex)
    assert p_xyz.x == 1.0 and p_xyz.y == 2.0 and p_xyz.z == 3.0
    assert np.allclose(p_seq.coords, [1.0, 2.0, 3.0])
    assert p_vtx.distance_to(p_gp) == pytest.approx(math.sqrt(27.0), abs=1e-5)
    assert p_xyz.gp_pnt.X() == 1.0
    assert "BRepPoint(" in repr(p_xyz)

    # BRepEdge construction, properties, discretization, and error handling
    with pytest.raises(TypeError):
        BRepEdge("not_an_edge")  # type: ignore[arg-type]

    line = BRepEdge.from_points(p_xyz, [11.0, 2.0, 3.0])
    assert line.curve_type == "line"
    assert line.length == pytest.approx(10.0, abs=1e-5)
    assert line.start_point.distance_to(p_xyz) < 1e-5
    assert line.end_point.distance_to([11.0, 2.0, 3.0]) < 1e-5
    pts_n = line.discretize(num_points=5)
    assert pts_n.shape == (5, 3)
    pts_def = line.discretize(num_points=None, deflection=0.05)
    assert len(pts_def) >= 2
    assert "BRepEdge(" in repr(line)

    circ = BRepEdge.circle(center=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), radius=5.0)
    assert circ.curve_type == "circle"
    assert circ.length == pytest.approx(2.0 * math.pi * 5.0, abs=1e-3)
    assert circ.discretize(num_points=8).shape == (8, 3)
    assert len(circ.discretize(num_points=None, deflection=0.1)) >= 4

    # BRepPlane construction, bounded/unbounded, and errors
    with pytest.raises(TypeError):
        BRepPlane(face="not_a_face")  # type: ignore[arg-type]

    # Non-planar face (from Sphere) raises ValueError
    sph_brep = SphereModel(10.0).to_brep()
    exp = TopExp_Explorer(sph_brep.shape, TopAbs_FACE)
    assert exp.More()
    with pytest.raises(ValueError, match="not planar"):
        BRepPlane.from_face(TopoDS.Face(exp.Current()))

    pln_unbounded = BRepPlane(origin=(1.0, 2.0, 3.0), normal=(0.0, 0.0, 1.0), x_dir=(1.0, 0.0, 0.0))
    assert pln_unbounded.face is None
    assert pln_unbounded.area == 0.0
    assert pln_unbounded.gp_pln is not None
    assert np.allclose(pln_unbounded.origin, [1.0, 2.0, 3.0])
    assert np.allclose(pln_unbounded.normal, [0.0, 0.0, 1.0])
    assert np.allclose(pln_unbounded.x_dir, [1.0, 0.0, 0.0])
    assert np.allclose(pln_unbounded.y_dir, [0.0, 1.0, 0.0])
    assert pln_unbounded.distance_to([1.0, 2.0, 8.0]) == pytest.approx(5.0, abs=1e-5)
    f_unbounded = pln_unbounded.to_face(width=20.0, height=10.0)
    assert f_unbounded is not None

    pln_bounded = BRepPlane(origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), width=10.0, height=20.0)
    assert pln_bounded.face is not None
    assert pln_bounded.area == pytest.approx(200.0, abs=1e-3)
    assert pln_bounded.to_face() is pln_bounded.face
    assert "BRepPlane(" in repr(pln_bounded)


def test_brep_object_transforms_booleans_dressup_and_sdf():
    from cad.core.brep.converters import box_to_brep
    from cad.core.geometry.bone import Bone

    b1 = box_to_brep(20.0, 20.0, 20.0, origin_mode="center")
    b2 = box_to_brep(20.0, 20.0, 20.0, origin_mode="center")
    b2.position = [10.0, 0.0, 0.0]

    # Non-uniform scale exercises affine gp_GTrsf path in _apply_matrix_to_shape
    b_scaled = box_to_brep(10.0, 10.0, 10.0, origin_mode="center")
    b_scaled.scale = [2.0, 1.0, 0.5]
    ts = b_scaled.transformed_shape()
    assert ts is not None and not ts.IsNull()

    # to_brep returns self
    assert b1.to_brep() is b1

    # Booleans: union, difference, intersection
    u = b1.boolean_union(b2)
    d = b1.boolean_difference(b2)
    i = b1.boolean_intersection(b2)
    assert u.volume() == pytest.approx(12000.0, rel=0.05)
    assert d.volume() == pytest.approx(4000.0, rel=0.05)
    assert i.volume() == pytest.approx(4000.0, rel=0.05)

    # Edge resolution & fillet/chamfer validation errors
    edges = b1.edges()
    assert len(edges) == 12
    assert len(b1._resolve_edges([edges[0], edges[1].edge])) == 2
    with pytest.raises(TypeError):
        b1._resolve_edges(["bad_edge"])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        b1.fillet(0.0)
    with pytest.raises(ValueError):
        b1.chamfer(-1.0)

    fil = b1.fillet(2.0, edges=[edges[0]])
    assert fil.is_valid()
    ch = b1.chamfer(2.0, edges=[edges[0].edge])
    assert ch.is_valid()

    # Precise & approximate SDF + to_sdf(precise=True/False)
    assert float(b1.signed_distance(np.array([0.0, 0.0, 0.0], dtype=np.float32), precise=True)) == pytest.approx(-10.0, abs=1e-3)
    assert float(b1.signed_distance(np.array([10.0, 0.0, 0.0], dtype=np.float32), precise=True)) == pytest.approx(0.0, abs=1e-3)
    batch = np.asarray(b1.signed_distance(np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float32), precise=False))
    assert batch[0] < 0.0 and batch[1] > 0.0

    sdf_approx = b1.to_sdf(resolution=10, precise=False)
    assert len(sdf_approx.vertices) > 0
    sdf_precise = b1.to_sdf(resolution=6, precise=True)
    assert len(sdf_precise.vertices) > 0

    # Vertex-skinned BRepObject falls back to deformed numerical mesh SDF
    bone = Bone(name="B", length=10.0)
    bone.skin(b1)
    bone.position = [40.0, 0.0, 0.0]
    assert float(b1.signed_distance(np.array([40.0, 0.0, 0.0], dtype=np.float32))) < 0.0
    assert float(b1.signed_distance(np.array([0.0, 0.0, 0.0], dtype=np.float32))) > 20.0


def test_brep_converters_sketch_operations_and_edge_cases():
    from cad.core.brep.converters import (
        _combine_shapes,
        _coords_to_wire,
        _sketch_to_faces,
        box_to_brep,
        extrude_sketch_to_brep,
        loft_sketches_to_brep,
        revolve_sketch_to_brep,
        sweep_sketch_to_brep,
    )
    from cad.core.modeling.sketch import Sketch2D, WorkPlane

    # _coords_to_wire edge cases: too short, duplicate consecutive points, closed duplicate
    assert _coords_to_wire(np.array([[0, 0, 0], [1, 0, 0]])) is None
    assert _coords_to_wire(np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]])) is None
    w = _coords_to_wire(np.array([[0, 0, 0], [10, 0, 0], [10, 0, 0], [10, 10, 0], [0, 0, 0]]))
    assert w is not None

    # Empty sketch returns [] / None
    empty_sk = Sketch2D()
    assert _sketch_to_faces(None) == []
    assert _sketch_to_faces(empty_sk) == []
    assert extrude_sketch_to_brep(empty_sk) is None
    assert revolve_sketch_to_brep(empty_sk) is None

    # Sketch with hole + both_directions extrude
    sk = Sketch2D.rectangle(30.0, 30.0) - Sketch2D.circle(5.0)
    ext = extrude_sketch_to_brep(sk, height=10.0, both_directions=True, origin_mode="ground")
    assert ext is not None and ext.volume() > 0.0

    # Revolve around X, Y, Z (offset off all axes so revolution is non-degenerate)
    sk_xz = Sketch2D.rectangle(4.0, 4.0, center=(10.0, 10.0), plane=WorkPlane.xz())
    for ax in ("X", "Z"):
        rev = revolve_sketch_to_brep(sk_xz, axis=ax, angle_deg=180.0, origin_mode="center")
        assert rev is not None
    sk_xy = Sketch2D.rectangle(4.0, 4.0, center=(10.0, 10.0), plane=WorkPlane.xy())
    rev_y = revolve_sketch_to_brep(sk_xy, axis="Y", angle_deg=180.0, origin_mode="center")
    assert rev_y is not None

    # Sweep edge cases & valid sweep
    sk_circ = Sketch2D.circle(3.0)
    assert sweep_sketch_to_brep(sk_circ, np.array([[0, 0, 0]])) is None
    assert sweep_sketch_to_brep(sk_circ, np.array([[0, 0, 0], [0, 0, 0]])) is None
    assert sweep_sketch_to_brep(empty_sk, np.array([[0, 0, 0], [0, 0, 10]])) is None
    sw = sweep_sketch_to_brep(sk_circ, np.array([[0, 0, 0], [0, 0, 10], [10, 0, 20]]))
    assert sw is not None and sw.volume() > 0.0

    # Loft edge cases & valid loft
    assert loft_sketches_to_brep([sk_circ]) is None
    sk_top = Sketch2D.circle(6.0, plane=WorkPlane(origin=(0.0, 0.0, 15.0), normal=(0.0, 0.0, 1.0)))
    loft = loft_sketches_to_brep([sk_circ, sk_top])
    assert loft is not None and loft.volume() > 0.0

    # _combine_shapes single vs multiple
    b1 = box_to_brep(5.0, 5.0, 5.0)
    b2 = box_to_brep(5.0, 5.0, 5.0).translate(10.0, 0.0, 0.0)
    assert _combine_shapes([b1.shape]) is b1.shape
    comp = _combine_shapes([b1.shape, b2.transformed_shape()])
    assert comp is not None and not comp.IsNull()


def test_step_and_iges_edge_cases_and_fallbacks(tmp_path):
    from unittest.mock import patch

    from cad.core.brep.converters import _combine_shapes, box_to_brep
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.io.brep.common import (
        model_to_ocp_shape,
        resolve_shape_color,
        transform_to_rigid_trsf,
    )
    from cad.core.io.brep.iges import export_iges, export_iges_to_bytes, load_iges
    from cad.core.io.brep.step import export_step, export_step_to_bytes, load_step

    # Non-uniform transform returns None from transform_to_rigid_trsf
    b_scaled = BoxModel(10.0, 10.0, 10.0)
    b_scaled.scale = [2.0, 1.0, 1.0]
    assert transform_to_rigid_trsf(b_scaled.transform) is None

    # resolve_shape_color with None color_tool
    assert resolve_shape_color(b_scaled.to_brep().shape, None, (1, 2, 3, 255)) == (1, 2, 3, 255)

    # Empty group & invisible children in model_to_ocp_shape and STEP/IGES export
    hidden = BoxModel(10.0, 10.0, 10.0)
    hidden.visible = False
    empty_grp = ObjectGroup("EmptyOrHidden", [hidden])
    shp_empty = model_to_ocp_shape(empty_grp)
    assert shp_empty is not None

    # STEP / IGES export on empty group hits root_lbl is None fallback
    step_empty = tmp_path / "empty.step"
    export_step(empty_grp, step_empty)
    assert step_empty.exists()

    iges_empty = tmp_path / "empty.iges"
    try:
        export_iges(empty_grp, iges_empty)
    except RuntimeError:
        pass

    # Multi-solid compound expansion in IGES + round-trip bytes
    b1 = box_to_brep(10.0, 10.0, 10.0)
    b2 = box_to_brep(10.0, 10.0, 10.0).translate(25.0, 0.0, 0.0)
    comp_brep = BRepObject(_combine_shapes([b1.shape, b2.transformed_shape()]), name="MultiSolid", color=(200, 50, 50, 255))
    asm = ObjectGroup("RootAsm", [comp_brep, CylinderModel(5.0, 15.0, name="Pin").translate(0.0, 25.0, 0.0)])

    iges_bytes = export_iges_to_bytes(asm)
    assert len(iges_bytes) > 100
    iges_path = tmp_path / "multi.iges"
    iges_path.write_bytes(iges_bytes)
    loaded_iges = load_iges(iges_path, name="CustomIGES")
    assert loaded_iges is not None

    step_bytes = export_step_to_bytes(asm)
    assert len(step_bytes) > 100
    step_path = tmp_path / "multi.step"
    step_path.write_bytes(step_bytes)
    loaded_step = load_step(step_path, name="CustomSTEP")
    assert loaded_step is not None

    # Plain STEPControl_Reader fallback when XCAF GetFreeShapes returns 0 roots
    step_p = tmp_path / "plain_fallback.step"
    export_step(BoxModel(10.0, 10.0, 10.0), step_p)
    with patch("OCP.XCAFDoc.XCAFDoc_ShapeTool.GetFreeShapes", lambda self, seq: None):
        loaded_plain = load_step(step_p, name="FallbackBox")
        assert loaded_plain is not None and loaded_plain.name == "FallbackBox"

    # Missing file & corrupt file error branches
    with pytest.raises(FileNotFoundError):
        load_step(tmp_path / "missing.step")
    with pytest.raises(FileNotFoundError):
        load_iges(tmp_path / "missing.iges")

    bad_step = tmp_path / "corrupt.step"
    bad_step.write_text("NOT A VALID STEP FILE", encoding="utf-8")
    with pytest.raises(RuntimeError):
        load_step(bad_step)

    bad_iges = tmp_path / "corrupt.iges"
    bad_iges.write_text("NOT A VALID IGES FILE", encoding="utf-8")
    with pytest.raises(RuntimeError):
        load_iges(bad_iges)
