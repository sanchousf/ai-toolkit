"""
Unit tests for SDF (Signed Distance Fields), SDFGroup, CompositeOp,
SolidifyOp, CavitiesOp, and CSG Combiners.
Module: cad.core.sdf
"""

from __future__ import annotations
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cad.core.geometry.vector import Axis
from cad.core.geometry.enums import CSGOperation, OriginMode
from cad.core.geometry.object import MeshObject
from cad.core.geometry.object_group import ObjectGroup
from cad.core.geometry.part import CADPart
from cad.core.primitives import BoxModel, SphereModel
from cad.core.modeling.features import exact_mesh_merge
from cad.core.sdf import (
    SDFOperation,
    UnionOp,
    IntersectionOp,
    DifferenceOp,
    CompositeOp,
    PipelineOp,
    ChainOp,
    SolidifyOp,
    CavitiesOp,
    PlugOp,
    SDFOps,
    SDFGroup,
)


def test_sdf_composite_and_special_ops():
    """Verify CompositeOp operator chaining, eval_sdf, and manifold construction for CSG/Solidify/Cavities."""
    # CompositeOp operators & coercion
    u = UnionOp()
    d = DifferenceOp()
    c_op = u + d
    assert isinstance(c_op, CompositeOp)
    assert len(c_op.operations) == 2
    assert "Union" in c_op.name and "Difference" in c_op.name

    c_op2 = c_op + UnionOp()
    assert len(c_op2.operations) == 3

    # PipelineOp & ChainOp aliases
    p_op = PipelineOp([u, d])
    assert isinstance(p_op, CompositeOp)
    ch_op = ChainOp([u])
    assert isinstance(ch_op, CompositeOp)

    # SDFOps helpers
    assert isinstance(SDFOps.composite(u, d), CompositeOp)
    assert isinstance(SDFOps.pipeline(u, d), CompositeOp)

    # eval_sdf and __call__ on CompositeOp
    b1 = BoxModel(10, 10, 10)
    b2 = SphereModel(5)
    b2.position = [15, 0, 0]

    val_call = c_op([1.5, 2.5])
    assert isinstance(val_call, float)

    pt = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    val_eval = c_op.eval_sdf([b1, b2], pt)
    assert isinstance(val_eval, (float, np.ndarray))

    # construct_manifold and construct_mesh on CompositeOp
    grp = SDFGroup("CompGroup", objects=[b1, b2], op=c_op)
    m_comp = c_op.construct_manifold(grp)
    assert m_comp is not None

    mesh_comp = c_op.construct_mesh(grp)
    if mesh_comp is not None:
        v, f = mesh_comp
        assert len(v) > 0 and len(f) > 0

    # SolidifyOp & CavitiesOp construct_manifold & eval_sdf
    sol_op = SolidifyOp(axis="Z", max_z=10.0, auto_cap=True)
    m_sol = sol_op.construct_manifold(grp)
    assert m_sol is not None
    d_sol = sol_op.eval_sdf([b1, b2], pt)
    assert isinstance(d_sol, (float, np.ndarray))

    cav_op = CavitiesOp(axis="Z", max_z=10.0, auto_cap=True)
    m_cav = cav_op.construct_manifold(grp)
    assert m_cav is not None
    d_cav = cav_op.eval_sdf([b1, b2], pt)
    assert isinstance(d_cav, (float, np.ndarray))

    plug_op = PlugOp(axis="Z", max_z=10.0, auto_cap=True)
    assert plug_op.name == "Cavities / Plug"

    # UnionOp, IntersectionOp, DifferenceOp construct_manifold
    u_m = UnionOp().construct_manifold(grp)
    assert u_m is not None
    i_m = IntersectionOp().construct_manifold(grp)
    assert i_m is not None
    d_m = DifferenceOp().construct_manifold(grp)
    assert d_m is not None

    # Single child and empty child branches for CSG ops
    grp_single = SDFGroup("Single", objects=[b1], op=UnionOp())
    assert UnionOp().construct_manifold(grp_single) is not None
    assert IntersectionOp().construct_manifold(grp_single) is not None
    assert DifferenceOp().construct_manifold(grp_single) is not None

    grp_empty = SDFGroup("Empty", objects=[], op=UnionOp())
    assert UnionOp().construct_manifold(grp_empty) is not None
    assert IntersectionOp().construct_manifold(grp_empty) is not None
    assert DifferenceOp().construct_manifold(grp_empty) is not None

    # SDFOperation base methods
    base_op = SDFOperation()
    assert base_op.construct_manifold(grp) is None
    assert base_op.construct_mesh(grp) is None


def test_sdf_cavities_and_solidify_manifold_construction():
    """Verify cavity and solidify manifold construction on hollow geometries."""
    box = BoxModel(30, 30, 30)
    inner = BoxModel(15, 15, 15)
    hollow = exact_mesh_merge(ObjectGroup("H", [box, inner]), op=CSGOperation.DIFFERENCE)
    grp = SDFGroup("HollowGroup", objects=[hollow])

    # Mock detect_hollow_spaces to return a cavity plug
    with patch("cad.core.analysis.topology.detect_hollow_spaces") as mock_detect:
        cav_info = MagicMock()
        cav_info.part = inner
        mock_detect.return_value = [cav_info]

        cav_op = CavitiesOp(axis="Z", max_z=15.0)
        m_cav = cav_op.construct_manifold(grp)
        assert m_cav is not None

        sol_op = SolidifyOp(axis="Z", max_z=15.0)
        m_sol = sol_op.construct_manifold(grp)
        assert m_sol is not None

    # IntersectionOp and DifferenceOp with multiple objects
    b1 = BoxModel(10, 10, 10)
    b2 = BoxModel(10, 10, 10)
    b2.position = [5, 5, 5]
    b3 = BoxModel(10, 10, 10)
    b3.position = [2, 2, 2]
    multi_grp = SDFGroup("Multi", objects=[b1, b2, b3])

    m_inter = IntersectionOp().construct_manifold(multi_grp)
    assert m_inter is not None
    m_diff = DifferenceOp().construct_manifold(multi_grp)
    assert m_diff is not None


def test_sdf_ground_origin_and_evaluation():
    """Verify OriginMode.GROUND offset calculation and batched SDF point evaluations."""
    b1 = BoxModel(10, 10, 10)
    b2 = BoxModel(10, 10, 10)
    b2.position = [5, 5, 5]

    # 1. SDFGroup with OriginMode.GROUND
    sdf_ground = SDFGroup("GroundSDF", objects=[b1, b2], origin_mode=OriginMode.GROUND, op=UnionOp())
    sdf_ground.construct_mesh()
    assert getattr(sdf_ground, "_z_ground_offset", 0.0) != 0.0 or len(sdf_ground.vertices) > 0

    # 2. CavitiesOp eval_sdf with points array
    cav_op = CavitiesOp(axis=Axis.Z, max_z=10.0, auto_cap=True)
    m_cav = cav_op.construct_manifold(sdf_ground)
    eval_single = cav_op.eval_sdf(sdf_ground.children, np.array([0.0, 0.0, 0.0], dtype=np.float32))
    eval_batch = cav_op.eval_sdf(sdf_ground.children, np.zeros((3, 3), dtype=np.float32))

    # 3. SolidifyOp eval_sdf
    sol_op = SolidifyOp(axis=Axis.Z, max_z=10.0, auto_cap=True)
    m_sol = sol_op.construct_manifold(sdf_ground)
    eval_sol = sol_op.eval_sdf(sdf_ground.children, np.array([0.0, 0.0, 0.0], dtype=np.float32))
    eval_sol_batch = sol_op.eval_sdf(sdf_ground.children, np.zeros((3, 3), dtype=np.float32))


def test_sdf_combiners_and_stubs():
    """Verify empty/non-empty manifold combiners, evaluation infinity stubs, and static helpers."""
    b1 = BoxModel(10, 10, 10)
    b2 = BoxModel(10, 10, 10)
    b2.position = [5, 5, 5]
    empty_p = CADPart("Empty", vertices=np.empty((0, 3)), faces=np.empty((0, 3)))

    grp = ObjectGroup("Assembly", [b1, b2])
    empty_grp = ObjectGroup("EmptyAssembly", [empty_p])

    # 1. UnionOp, IntersectionOp, DifferenceOp construct_manifold branches
    u_op = UnionOp()
    assert not u_op.construct_manifold(grp).is_empty()
    assert u_op.construct_manifold(empty_grp).is_empty()

    i_op = IntersectionOp()
    assert not i_op.construct_manifold(grp).is_empty()
    assert i_op.construct_manifold(empty_grp).is_empty()

    d_op = DifferenceOp()
    assert not d_op.construct_manifold(grp).is_empty()
    assert d_op.construct_manifold(empty_grp).is_empty()

    # 2. CavitiesOp & SolidifyOp __call__ and interpolations
    cav = CavitiesOp(interpolation="step_slice", smooth=False)
    assert cav([0.0]) == float("inf")
    assert np.all(cav([np.zeros(3)]) == float("inf"))
    m_cav_empty = cav.construct_manifold(empty_grp)
    assert m_cav_empty.is_empty()

    sol = SolidifyOp(axis=Axis.Z, max_z=15.0, auto_cap=True)
    assert sol.eval_sdf([b1], np.array([0.0, 0.0, 0.0])) is not None
    assert sol.eval_sdf([b1], np.zeros((3, 3))) is not None

    # 3. Static convenience methods
    assert SDFOps.solidify() is not None
    assert SDFOps.cavities() is not None
    assert SDFOps.plug() is not None
    assert SDFOps.difference() is not None


def test_has_analytical_sdf_property_across_object_types():
    """Verify MeshObject.has_analytical_sdf accurately classifies primitives, groups, raw meshes, and heightfields."""
    from cad.core.primitives import (
        CapsuleModel,
        ConeModel,
        CylinderModel,
        HeightfieldModel,
        RoundedBoxModel,
        TorusModel,
    )
    from cad.core.sdf import SDFModel

    analytical_objs = [
        BoxModel(10.0, 10.0, 10.0),
        RoundedBoxModel(10.0, 10.0, 10.0, radius=2.0),
        CylinderModel(radius=5.0, height=20.0),
        CapsuleModel(radius=4.0, height=20.0),
        ConeModel(6.0, 18.0),
        SphereModel(radius=6.0),
        TorusModel(major_radius=10.0, minor_radius=3.0),
        SDFModel(
            sdf_func=lambda p: np.linalg.norm(p, axis=-1) - 5.0,
            bounding_box=((-6.0, -6.0, -6.0), (6.0, 6.0, 6.0)),
            resolution=12,
        ),
    ]
    for obj in analytical_objs:
        assert obj.has_analytical_sdf is True, f"{type(obj).__name__} should have has_analytical_sdf=True"

    # Raw MeshObject and HeightfieldModel use numerical TriangleMeshSDF
    box = BoxModel(10.0, 10.0, 10.0)
    raw_mesh = MeshObject(name="RawMesh", vertices=box.local_vertices.copy(), faces=box.faces.copy())
    assert raw_mesh.has_analytical_sdf is False

    hf = HeightfieldModel(length=10.0, width=10.0, nx=4, ny=4, base_height=4.0)
    assert hf.has_analytical_sdf is False

    # ObjectGroup & SDFGroup propagate child analytical status
    assert ObjectGroup("EmptyGroup").has_analytical_sdf is False
    assert ObjectGroup("AnalyticGroup", [BoxModel(10, 10, 10), SphereModel(5)]).has_analytical_sdf is True
    assert ObjectGroup("MixedGroup", [BoxModel(10, 10, 10), raw_mesh]).has_analytical_sdf is False
    assert SDFGroup("AnalyticSDFGroup", [BoxModel(10, 10, 10), SphereModel(5)]).has_analytical_sdf is True
    assert SDFGroup("MixedSDFGroup", [BoxModel(10, 10, 10), raw_mesh]).has_analytical_sdf is False

    # CADPart delegates to base_object and returns False for raw meshes or feature-modified parts
    assert CADPart("MeshPart", base_object=raw_mesh).has_analytical_sdf is False
    assert CADPart("FromMeshPart", vertices=box.local_vertices.copy(), faces=box.faces.copy()).has_analytical_sdf is False
    analytic_part = CADPart("BoxPart", base_object=BoxModel(20, 20, 20))
    assert analytic_part.has_analytical_sdf is True
    analytic_part.add_hole(size="M3", depth=10.0, position=(0.0, 0.0, 20.0))
    assert analytic_part.has_analytical_sdf is False


def test_signed_distance_falls_back_to_numerical_for_vertex_skinned_primitive():
    """
    Vertex-skinned primitives must report has_analytical_sdf=False and evaluate
    signed_distance() against their live deformed mesh rather than the static rest-pose formula.
    """
    from cad.core.geometry.bone import Bone

    box = BoxModel(10.0, 10.0, 10.0, origin_mode=OriginMode.CENTER)
    assert box.has_analytical_sdf is True
    assert float(box.signed_distance(np.array([0.0, 0.0, 0.0], dtype=np.float32))) == pytest.approx(-5.0, abs=1e-4)

    bone = Bone(name="Root", length=10.0)
    bone.position = [0.0, 0.0, 0.0]
    bone.skin(box)

    assert box.has_analytical_sdf is False

    # Move the bone +30 mm along +X -> deformed vertices shift to x in [25, 35]
    bone.position = [30.0, 0.0, 0.0]

    # Origin (old rest center) is now 25 mm outside the deformed box
    d_old = float(box.signed_distance(np.array([0.0, 0.0, 0.0], dtype=np.float32)))
    assert d_old > 20.0, f"Expected old rest center to be outside (>20 mm), got {d_old}"

    # New deformed center (30, 0, 0) is inside the deformed box (~ -5 mm)
    d_new = float(box.signed_distance(np.array([30.0, 0.0, 0.0], dtype=np.float32)))
    assert d_new == pytest.approx(-5.0, abs=0.25), f"Expected ~-5.0 mm at deformed center, got {d_new}"

    # Batched evaluation matches single-point results
    pts = np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0]], dtype=np.float32)
    d_batch = np.asarray(box.signed_distance(pts), dtype=np.float32)
    assert d_batch[0] > 20.0
    assert d_batch[1] == pytest.approx(-5.0, abs=0.25)

    # Resetting pose invalidates cached _mesh_sdf and restores rest SDF
    box.reset_pose()
    box.skin_binding.paused = True
    assert float(box.signed_distance(np.array([0.0, 0.0, 0.0], dtype=np.float32))) == pytest.approx(-5.0, abs=0.25)
    assert float(box.signed_distance(np.array([30.0, 0.0, 0.0], dtype=np.float32))) > 20.0


def test_signed_distance_updates_transform_for_rigid_skinned_primitive():
    """
    Rigid (transform-only) skinned primitives keep has_analytical_sdf=True (local geometry is
    undeformed) and still reflect bone motion automatically in signed_distance().
    """
    from cad.core.geometry.bone import Bone

    box = BoxModel(10.0, 10.0, 10.0, origin_mode=OriginMode.CENTER)
    bone = Bone(name="RigidBone", length=10.0)
    bone.position = [0.0, 0.0, 0.0]
    bone.skin(box, transform_weights=[1.0])

    assert box.has_analytical_sdf is True

    bone.position = [0.0, 25.0, 0.0]
    assert float(box.signed_distance(np.array([0.0, 25.0, 0.0], dtype=np.float32))) == pytest.approx(-5.0, abs=1e-4)
    assert float(box.signed_distance(np.array([0.0, 0.0, 0.0], dtype=np.float32))) == pytest.approx(20.0, abs=1e-4)


def test_empty_mesh_object_no_recursion_on_vertices_or_sdf():
    """Calling vertices, bounding_box, or signed_distance on an empty MeshObject must not recurse."""
    empty = MeshObject(name="Empty")
    assert empty.has_analytical_sdf is False
    assert len(empty.vertices) == 0
    bmin, bmax, bsize = empty.bounding_box
    assert np.all(bsize == 0)
    assert float(empty.signed_distance(np.array([0.0, 0.0, 0.0], dtype=np.float32))) == 0.0
    batch = np.asarray(empty.signed_distance(np.zeros((4, 3), dtype=np.float32)), dtype=np.float32)
    assert batch.shape == (4,) and np.all(batch == 0.0)





def test_sdf_advanced_ops_chamfer_xor_blend_plug_and_cavities():
    from cad.core.sdf import (
        AddOp,
        BlendOp,
        CavitiesOp,
        ChamferDifferenceOp,
        ChamferIntersectionOp,
        ChamferUnionOp,
        EvaluationPath,
        PlugOp,
        SDFGroup,
        SDFModel,
        SolidifyOp,
        SubtractOp,
        UnionOp,
        XorOp,
        is_sdf_object,
        resolve_evaluation_path,
    )

    assert is_sdf_object(None) is False

    class _DummySDF:
        faces: list = []

        def signed_distance_local(self, pts):
            return np.zeros(len(pts))

    assert is_sdf_object(_DummySDF()) is True
    assert resolve_evaluation_path(XorOp(), [BoxModel(4, 4, 4)], requested_path=EvaluationPath.SDF) == EvaluationPath.SDF
    assert resolve_evaluation_path(XorOp(), [_DummySDF()]) == EvaluationPath.SDF

    s1 = SphereModel(radius=10.0)
    s2 = BoxModel(12.0, 12.0, 12.0)
    pts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [50.0, 50.0, 50.0]], dtype=np.float32)
    for op in (
        ChamferUnionOp(1.5),
        ChamferDifferenceOp(1.5),
        ChamferIntersectionOp(1.5),
        XorOp(),
        AddOp(),
        SubtractOp(),
        BlendOp(2.0),
    ):
        grp = SDFGroup(objects=[s1, s2], op=op)
        d = grp.signed_distance(pts)
        assert d.shape == (3,)
        assert np.all(np.isfinite(d))

    hollow = BoxModel(24.0, 24.0, 24.0).difference(BoxModel(14.0, 14.0, 14.0))
    for cop in (CavitiesOp(), PlugOp()):
        cg = SDFGroup(objects=[hollow], op=cop)
        cm = cop.construct_manifold(cg)
        assert cm is not None
        assert cop.eval_sdf([hollow], pts).shape == (3,)

    sdf_m = SDFModel(lambda p: np.linalg.norm(p, axis=1) - 5.0, bounding_box=((-6, -6, -6), (6, 6, 6)), name="SphereSDF")
    assert is_sdf_object(sdf_m) is True
    comp_op = UnionOp() + SolidifyOp()
    assert resolve_evaluation_path(comp_op, [s1, s2]) is not None
    assert resolve_evaluation_path(UnionOp(), [sdf_m]) == EvaluationPath.SDF


def test_sdf_operations_brep_cavities_and_helpers():
    from types import SimpleNamespace
    from unittest.mock import patch

    import manifold3d

    from cad.core.brep.entities import HAS_OCP
    from cad.core.geometry.bone import Bone
    from cad.core.geometry.enums import CSGOperation, EvaluationPath
    from cad.core.geometry.object import MeshObject
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.geometry.part import CADPart
    from cad.core.modeling.features import exact_mesh_merge
    from cad.core.sdf import (
        CavitiesOp,
        CompositeOp,
        DifferenceOp,
        IntersectionOp,
        SDFGroup,
        SDFModel,
        SDFOperation,
        SolidifyOp,
        UnionOp,
    )
    from cad.core.sdf.sdf_helpers import (
        _is_brep_capable_child,
        _is_brep_object,
        _is_valid_csg_child,
        extract_leaf_objects,
        is_sdf_object,
        merge_to_sdf_group,
        resolve_evaluation_path,
    )

    b1 = BoxModel(20.0, 20.0, 20.0, origin_mode="center")
    b2 = BoxModel(20.0, 20.0, 20.0, origin_mode="center").translate(8.0, 0.0, 0.0)
    grp = ObjectGroup("Pair", [b1, b2])
    empty_grp = ObjectGroup("Empty")

    u_op = UnionOp()
    i_op = IntersectionOp()
    assert u_op.construct_brep(empty_grp) is None
    assert i_op.construct_brep(empty_grp) is None
    u_brep = u_op.construct_brep(grp)
    i_brep = i_op.construct_brep(grp)
    assert u_brep is not None and u_brep.volume() > 0.0
    assert i_brep is not None and i_brep.volume() > 0.0

    outer = BoxModel(30.0, 30.0, 30.0, origin_mode="center")
    inner = BoxModel(14.0, 14.0, 14.0, origin_mode="center")
    hollow = exact_mesh_merge(ObjectGroup("H", [outer, inner]), op=CSGOperation.DIFFERENCE)
    h_grp = ObjectGroup("HGrp", [hollow])
    cav = CavitiesOp(axis="Z", step=2.0, min_volume=10.0, plug_index=0, auto_cap=True)
    m_cav = cav.construct_manifold(h_grp)
    assert m_cav is not None
    assert cav([]) == float("inf")

    sol = SolidifyOp(axis="Z", step=2.0)
    assert sol.construct_manifold(empty_grp).is_empty()
    assert not sol.construct_manifold(h_grp).is_empty()

    comp = CompositeOp([UnionOp(), DifferenceOp()])
    assert repr(comp)
    assert comp.eval_sdf([b1, b2], np.array([0.0, 0.0, 0.0], dtype=np.float32)) is not None
    assert SDFOperation().construct_brep(grp) is None

    sg = SDFGroup("TestSG", objects=[b1, b2], op="union", resolution=12, path=EvaluationPath.BREP)
    assert sg.vertex_count > 0 and sg.face_count > 0
    assert sg.surface_area > 0.0 and sg.volume > 0.0
    assert len(sg.face_colors) == sg.face_count
    assert sg.centroid.shape == (3,)
    sg.resolution = 10
    sg.path = EvaluationPath.SDF
    assert sg.is_sdf_object is True
    assert sg.to_mesh_object().face_count > 0

    bone = Bone(name="SGBone", length=10.0)
    bone.skin(sg)
    bone.position = [40.0, 0.0, 0.0]
    assert sg.has_analytical_sdf is False
    assert float(sg.signed_distance(np.array([40.0, 0.0, 0.0], dtype=np.float32))) < 0.0

    assert is_sdf_object(sg) is True
    assert is_sdf_object(b1) is False
    fresh_grp = ObjectGroup("FreshPair", [BoxModel(10, 10, 10), SphereModel(5)])
    assert len(extract_leaf_objects(fresh_grp)) == 2
    merged = merge_to_sdf_group([b1, b2], op="union")
    assert isinstance(merged, SDFGroup)
    assert resolve_evaluation_path(UnionOp(), [b1, b2], EvaluationPath.AUTO) in (
        EvaluationPath.BREP,
        EvaluationPath.CSG,
        EvaluationPath.SDF,
    )
    raw = MeshObject("Raw", vertices=b1.local_vertices.copy(), faces=b1.faces.copy())
    assert resolve_evaluation_path(UnionOp(), [raw], EvaluationPath.AUTO) == EvaluationPath.CSG

    # Sequential fallbacks when batch_boolean raises
    tb1 = BoxModel(10.0, 10.0, 10.0)
    tb2 = BoxModel(10.0, 10.0, 10.0).translate(5.0, 0.0, 0.0)
    two_grp = ObjectGroup("TwoBoxes", [tb1, tb2])
    with patch.object(manifold3d.Manifold, "batch_boolean", side_effect=RuntimeError("no batch")):
        assert not UnionOp().construct_manifold(two_grp).is_empty()
        assert SolidifyOp(axis="Z", min_z=0.0, max_z=10.0).construct_manifold(two_grp) is not None

    cav_objs = [
        SimpleNamespace(mesh=BoxModel(4.0, 4.0, 4.0)),
        SimpleNamespace(mesh=BoxModel(4.0, 4.0, 4.0).translate(10.0, 0.0, 0.0)),
    ]
    with patch("cad.core.analysis.topology.detect_hollow_spaces", return_value=cav_objs):
        assert not CavitiesOp(axis="Z", min_z=0.0, max_z=10.0, plug_index=None).construct_manifold(two_grp).is_empty()
        with patch.object(manifold3d.Manifold, "batch_boolean", side_effect=RuntimeError("no batch")):
            assert not CavitiesOp(axis="Z", plug_index=0).construct_manifold(two_grp).is_empty()
        cav_empty = CavitiesOp()
        assert cav_empty.eval_sdf([tb1], np.array([0.0, 0.0, 0.0], dtype=np.float32)) == float("inf")
        assert np.all(np.isinf(cav_empty.eval_sdf([tb1], np.zeros((2, 3), dtype=np.float32))))

    c_empty = CompositeOp([])
    assert c_empty([1.0, 2.0]) == [1.0, 2.0]
    assert c_empty.construct_manifold(two_grp).is_empty()
    assert c_empty.eval_sdf([tb1], np.array([0.0, 0.0, 0.0], dtype=np.float32)) is not None

    assert is_sdf_object(None) is False
    assert is_sdf_object(SimpleNamespace(faces=[], signed_distance_local=lambda p: 0.0)) is True
    assert _is_brep_object(None) is False
    assert _is_brep_capable_child(None) is False
    assert _is_valid_csg_child(None) is False
    assert _is_valid_csg_child(SimpleNamespace()) is False

    sdf_m = SDFModel(lambda p: np.linalg.norm(p, axis=-1) - 5.0, ((-6, -6, -6), (6, 6, 6)), resolution=8)
    assert is_sdf_object(sdf_m) is True
    assert _is_brep_capable_child(sdf_m) is False
    assert resolve_evaluation_path(UnionOp(), [sdf_m], EvaluationPath.AUTO) == EvaluationPath.SDF

    op_forced = UnionOp()
    op_forced.path = EvaluationPath.SDF  # type: ignore[attr-defined]
    assert resolve_evaluation_path(op_forced, [tb1, tb2], EvaluationPath.AUTO) == EvaluationPath.SDF

    comp_csg = CompositeOp([UnionOp(), DifferenceOp()])
    assert resolve_evaluation_path(comp_csg, [tb1, tb2], EvaluationPath.AUTO) == EvaluationPath.CSG
    assert resolve_evaluation_path(SimpleNamespace(), [tb1, tb2], EvaluationPath.AUTO) == EvaluationPath.SDF

    sg_empty = SDFGroup("EmptySG", objects=[], op="union")
    assert sg_empty.signed_distance_local(np.array([0.0, 0.0, 0.0], dtype=np.float32)) == float("inf")
    assert np.all(np.isinf(sg_empty.signed_distance_local(np.zeros((2, 3), dtype=np.float32))))
    if HAS_OCP:
        sg_brep = SDFGroup("BRepSG", objects=[BoxModel(10, 10, 10), SphereModel(6)], op="union", path=EvaluationPath.BREP)
        sg_brep._brep_object = tb1.to_brep()
        assert sg_brep.to_brep() is not None
        sg_csg = SDFGroup("CSGSG", objects=[BoxModel(10, 10, 10), SphereModel(6)], op="union", path=EvaluationPath.CSG)
        sg_csg._brep_object = None
        assert sg_csg.to_brep() is not None
        assert _is_brep_object(CADPart("BP", base_object=tb1.to_brep())) is True
    sg_chunked = SDFGroup(
        "ChunkedSG",
        objects=[SphereModel(5.0).translate(i * 6.0, 0.0, 0.0) for i in range(5)],
        op="union",
        resolution=12,
        path=EvaluationPath.SDF,
        simplify=False,
    )
    sg_chunked.construct_mesh(resolution=12, chunk_size=6)
    assert sg_chunked.vertex_count > 0
    sg_empty.construct_mesh()
    assert sg_empty.vertex_count == 0 and sg_empty.face_count == 0
    assert len(sg_empty.face_colors) == 0
    assert sg_empty.bounding_box[0].shape == (3,)
    sg_g = SDFGroup("GroundSG", objects=[BoxModel(10, 10, 10, origin_mode="center")], op="union", origin_mode="ground")
    sg_g._z_ground_offset = 5.0
    assert isinstance(sg_g.signed_distance_local(np.array([0.0, 0.0, 5.0], dtype=np.float32)), float)
    bone_sg = Bone(name="SGBone2", length=10.0)
    bone_sg.skin(sg_g)
    assert isinstance(sg_g.signed_distance(np.array([0.0, 0.0, 5.0], dtype=np.float32)), float)


def test_skinned_sdf_group_moving_child_rebuilds_cleanly():
    """Moving an operand child of a skinned SDFGroup must re-sync rest vertices & weights without corrupting faces."""
    from cad.core.geometry.bone import Bone
    from cad.core.sdf import SDFGroup

    b1 = BoxModel(20.0, 20.0, 20.0, origin_mode="center", name="A")
    b2 = BoxModel(14.0, 14.0, 14.0, origin_mode="center", name="B").translate(8.0, 0.0, 0.0)
    sg = SDFGroup("SkinnedUnion", objects=[b1, b2], op="union")

    root = Bone.from_points("Root", [0.0, 0.0, -10.0], [0.0, 0.0, 10.0], radius=2.0)
    tip = root.add_child_bone_world("Tip", [0.0, 0.0, 10.0], [15.0, 0.0, 10.0], radius=1.5)
    root.skin(sg, bones=[root, tip])

    # Pose the skeleton, then move child B to trigger a full boolean topology rebuild
    tip.set_pose_offset(0.0, 20.0, 0.0)
    _ = sg.get_vertices()

    b2.position = [12.0, 4.0, 0.0]
    verts_after = sg.get_vertices()
    faces_after = sg.get_faces()

    assert len(verts_after) > 0 and len(faces_after) > 0
    assert int(np.max(faces_after)) < len(verts_after)
    assert sg.skin_binding is not None
    assert sg.skin_binding.num_vertices == len(verts_after)
    assert sg.skin_binding.weights.shape == (len(verts_after), 2)
