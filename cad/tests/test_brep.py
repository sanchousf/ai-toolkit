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
