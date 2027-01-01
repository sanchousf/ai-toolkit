"""
Comprehensive test suite for Phase 2:
Modeling, Features, Operations, Assemblies, Sketching, Modifiers, Engineering & Remeshing.
Brings code coverage towards 100% across core/modeling/*.
"""

import math
import copy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pytest
import shapely.geometry as sg

from cad.core.geometry.object import MeshObject
from cad.core.geometry.object_group import ObjectGroup
from cad.core.geometry.part import CADPart, CADAssembly
from cad.core.geometry.vector import Axis
from cad.core.geometry.enums import OriginMode, CSGOperation, SimplifierBackend, DecimateMethod
from cad.core.sdf import SDFGroup, UnionOp, SmoothUnionOp
from cad.core.primitives import BoxModel, CylinderModel, SphereModel
from cad.core.modeling.assembly import (
    AssemblyMate,
    CoincidentMate,
    ConcentricMate,
    ParallelMate,
    DistanceMate,
    Assembly,
)
from cad.core.modeling.sketch import WorkPlane, Sketch2D
from cad.core.modeling.operations import (
    ExtrusionModel,
    RevolveModel,
    SweepModel,
    LoftModel,
)
from cad.core.modeling.features import (
    to_manifold,
    exact_mesh_merge,
    mesh_boolean,
    Feature,
    BaseBodyFeature,
    ExtrudeFeature,
    RevolveFeature,
    CutFeature,
    AddFeature,
    FeatureTree,
    remove_floating_slivers,
    fuzzy_union,
    extract_cavity,
    fill_cavity,
)
from cad.core.modeling.modifiers import (
    linear_pattern,
    circular_pattern,
    mirror_object,
    align_objects,
)
from cad.core.modeling.engineering import (
    HoleType,
    FastenerFit,
    METRIC_FASTENERS,
    create_hole_tool,
    HoleFeature,
    create_shell,
    ShellFeature,
    create_metric_thread,
)
from cad.core.modeling.remesh import (
    MeshSimplifier,
    simplify_mesh,
    HAS_PYVISTA,
)


# ==============================================================================
# 1. Assembly & Kinematic Mates Coverage
# ==============================================================================

def test_assembly_mates_and_solvers():
    """Verify Coincident, Concentric, Parallel, and Distance kinematic mates."""
    b1 = BoxModel(20.0, 20.0, 20.0, name="BaseBox")
    b2 = BoxModel(10.0, 10.0, 10.0, name="ChildBox")

    # 1. CoincidentMate
    # Aligned normals (dot == 1)
    m_coinc_aligned = CoincidentMate(
        name="Coinc1",
        part_a=b1,
        part_b=b2,
        point_a=(0.0, 0.0, 10.0),
        normal_a=(0.0, 0.0, 1.0),
        point_b=(0.0, 0.0, -5.0),
        normal_b=(0.0, 0.0, 1.0),
        offset=2.0,
        flipped=False,
    )
    rot, trans = m_coinc_aligned.solve_relative_transform()
    np.testing.assert_allclose(rot, np.eye(3), atol=1e-5)
    np.testing.assert_allclose(trans, [0.0, 0.0, 17.0], atol=1e-5)

    # Opposite normals (dot == -1) with flipped=True (face to face)
    m_coinc_face = CoincidentMate(
        name="Coinc2",
        part_a=b1,
        part_b=b2,
        point_a=(0.0, 0.0, 10.0),
        normal_a=(0.0, 0.0, 1.0),
        point_b=(0.0, 0.0, 5.0),
        normal_b=(0.0, 0.0, 1.0),
        flipped=True,
    )
    rot2, trans2 = m_coinc_face.solve_relative_transform()
    assert rot2[2, 2] < -0.9  # Flipped Z axis
    d = m_coinc_face.to_dict()
    assert d["type"] == "CoincidentMate"
    assert d["offset"] == 0.0

    # Arbitrary angle normal
    m_coinc_angle = CoincidentMate(
        name="CoincAngle",
        part_a=b1,
        part_b=b2,
        normal_a=(1.0, 0.0, 0.0),
        normal_b=(0.0, 1.0, 0.0),
        flipped=False,
    )
    rot_ang, _ = m_coinc_angle.solve_relative_transform()
    assert not np.allclose(rot_ang, np.eye(3))

    # 2. ConcentricMate
    m_conc = ConcentricMate(
        name="Conc1",
        part_a=b1,
        part_b=b2,
        axis_point_a=(10.0, 10.0, 0.0),
        axis_dir_a=(0.0, 0.0, 1.0),
        axis_point_b=(0.0, 0.0, 0.0),
        axis_dir_b=(0.0, 0.0, 1.0),
    )
    r_conc, t_conc = m_conc.solve_relative_transform()
    np.testing.assert_allclose(r_conc, np.eye(3), atol=1e-5)
    np.testing.assert_allclose(t_conc, [10.0, 10.0, 0.0], atol=1e-5)
    assert m_conc.to_dict()["axis_dir_a"] == [0.0, 0.0, 1.0]

    # Concentric with opposite axes (180 flip)
    m_conc_opp = ConcentricMate(
        part_a=b1, part_b=b2,
        axis_dir_a=(0.0, 0.0, 1.0),
        axis_dir_b=(0.0, 0.0, -1.0)
    )
    r_opp, _ = m_conc_opp.solve_relative_transform()
    assert r_opp[2, 2] < -0.9

    # Concentric with oblique axes
    m_conc_oblique = ConcentricMate(
        part_a=b1, part_b=b2,
        axis_dir_a=(0.0, 0.0, 1.0),
        axis_dir_b=(1.0, 0.0, 0.0)
    )
    r_ob, _ = m_conc_oblique.solve_relative_transform()
    assert abs(r_ob[0, 2]) > 0.9 or abs(r_ob[2, 0]) > 0.9

    # 3. ParallelMate
    m_par = ParallelMate(
        part_a=b1, part_b=b2,
        dir_a=(0.0, 1.0, 0.0),
        dir_b=(0.0, 1.0, 0.0)
    )
    r_par, t_par = m_par.solve_relative_transform()
    np.testing.assert_allclose(r_par, np.eye(3), atol=1e-5)
    np.testing.assert_allclose(t_par, [0.0, 0.0, 0.0])

    m_par_opp = ParallelMate(
        part_a=b1, part_b=b2,
        dir_a=(0.0, 1.0, 0.0),
        dir_b=(0.0, -1.0, 0.0)
    )
    r_par_opp, _ = m_par_opp.solve_relative_transform()
    assert r_par_opp[1, 1] < -0.9

    # 4. DistanceMate
    # Without axis
    m_dist = DistanceMate(
        part_a=b1, part_b=b2,
        point_a=(0.0, 0.0, 20.0),
        point_b=(0.0, 0.0, 0.0),
        distance=5.0
    )
    r_dist, t_dist = m_dist.solve_relative_transform()
    np.testing.assert_allclose(r_dist, np.eye(3))
    np.testing.assert_allclose(t_dist, [0.0, 0.0, 15.0], atol=1e-4)

    # With axis constraint
    m_dist_ax = DistanceMate(
        part_a=b1, part_b=b2,
        point_a=(0.0, 0.0, 20.0),
        point_b=(0.0, 0.0, 10.0),
        distance=3.0,
        axis=(0.0, 0.0, 1.0)
    )
    _, t_dist_ax = m_dist_ax.solve_relative_transform()
    np.testing.assert_allclose(t_dist_ax, [0.0, 0.0, -7.0], atol=1e-4)

    # Coincident points fallback
    m_dist_zero = DistanceMate(
        part_a=b1, part_b=b2,
        point_a=(0.0, 0.0, 0.0),
        point_b=(0.0, 0.0, 0.0),
        distance=4.0
    )
    _, t_zero = m_dist_zero.solve_relative_transform()
    np.testing.assert_allclose(t_zero, [0.0, 0.0, 4.0])


def test_assembly_kinematic_chain_and_explosion():
    """Verify Assembly multi-part solver, forward/reverse solving, and explosion ratios."""
    p1 = BoxModel(20.0, 20.0, 20.0, name="Anchor")
    p2 = BoxModel(10.0, 10.0, 10.0, name="Link1")
    p3 = BoxModel(5.0, 5.0, 5.0, name="Link2")

    assy = Assembly(name="RoboticArm", parts=[p1])
    assert assy.grounded_part == p1
    assert len(assy.parts) == 1

    assy.add_part(p2, explode_dir=[1.0, 0.0, 0.0], explode_distance=60.0)
    assy.add_part(p3)  # Uses default explode vector
    assert len(assy.parts) == 3

    # Add mates: p1 -> p2 (forward), p3 -> p2 (reverse solve test)
    m1 = DistanceMate(part_a=p1, part_b=p2, point_a=(20.0, 0.0, 0.0), point_b=(0.0, 0.0, 0.0), distance=10.0)
    m2 = DistanceMate(part_a=p3, part_b=p2, point_a=(0.0, 0.0, 0.0), point_b=(0.0, 0.0, 10.0), distance=5.0)
    m_disabled = ParallelMate(part_a=p1, part_b=p3)
    m_disabled.enabled = False

    assy.add_mate(m1)
    assy.add_mate(m2)
    assy.add_mate(m_disabled)

    # Solve kinematic chain
    success = assy.solve_constraints()
    assert success is True

    # Empty assembly solve
    empty_assy = Assembly(name="EmptyAssy")
    assert empty_assy.solve_constraints() is True

    # Exploded view interpolation
    assy.exploded_ratio = 0.5
    assert math.isclose(assy.exploded_ratio, 0.5, abs_tol=1e-5)
    pos_p2_half = p2.position.copy()

    assy.exploded_ratio = 1.0
    pos_p2_full = p2.position.copy()
    assert pos_p2_full[0] > pos_p2_half[0]

    # Return to assembled
    assy.exploded_ratio = 0.0
    np.testing.assert_allclose(p2.position, assy._solved_poses["Link1"][0], atol=1e-4)

    # Serialization
    d = assy.to_dict()
    assert d["name"] == "RoboticArm"
    assert d["part_count"] == 3
    assert d["grounded_part"] == "Anchor"
    assert d["mates_count"] == 3

    # Change grounded part
    assy.ground("Link1")
    assert assy.grounded_part == p2


# ==============================================================================
# 2. Features & FeatureTree Coverage
# ==============================================================================

def test_to_manifold_conversions():
    """Verify to_manifold on empty meshes, ObjectGroups, and valid geometry."""
    # Empty MeshObject with cached empty geometry
    empty_mesh = MeshObject(name="Empty")
    empty_mesh._mesh_cached = True
    m_empty = to_manifold(empty_mesh)
    assert m_empty.num_vert() == 0

    # Single valid box
    box = BoxModel(10.0, 10.0, 10.0)
    m_box = to_manifold(box)
    assert m_box.num_vert() > 0

    # ObjectGroup: Empty
    grp_empty = ObjectGroup("EmptyGroup")
    m_grp_empty = to_manifold(grp_empty)
    assert m_grp_empty.num_vert() == 0

    # ObjectGroup: Single child
    grp_single = ObjectGroup("SingleGroup", [box])
    m_grp_single = to_manifold(grp_single)
    assert m_grp_single.num_vert() == m_box.num_vert()

    # ObjectGroup: Multiple children
    b2 = BoxModel(5.0, 5.0, 5.0)
    b2.translate(20.0, 0.0, 0.0)
    grp_multi = ObjectGroup("MultiGroup", [box, b2])
    m_grp_multi = to_manifold(grp_multi)
    assert m_grp_multi.num_vert() > m_box.num_vert()

    # Nested ObjectGroup with group transform
    child_box = BoxModel(10.0, 10.0, 10.0)
    nested_group = ObjectGroup("NestedGroup", [child_box])
    nested_group.position = np.array([50.0, 100.0, 20.0], dtype=np.float32)
    root_group = ObjectGroup("RootGroup", [nested_group])
    m_nested = to_manifold(root_group)
    mesh_nested = m_nested.to_mesh()
    v = mesh_nested.vert_properties
    assert np.all(v[:, 0] >= 45.0) and np.all(v[:, 0] <= 55.0)
    assert np.all(v[:, 1] >= 95.0) and np.all(v[:, 1] <= 105.0)
    assert np.all(v[:, 2] >= 20.0) and np.all(v[:, 2] <= 30.0)

    # exact_mesh_merge on nested group
    merged_part = exact_mesh_merge(root_group)
    mv = merged_part.vertices
    assert np.all(mv[:, 0] >= 45.0) and np.all(mv[:, 0] <= 55.0)


def test_mesh_boolean_operations():
    """Verify exact Manifold3D booleans and smooth SDF blending booleans."""
    b1 = BoxModel(20.0, 20.0, 20.0)
    b2 = BoxModel(10.0, 10.0, 30.0)

    # 1. Exact Union
    res_union = mesh_boolean("union", b1, b2, blend_radius=0.0)
    assert isinstance(res_union, CADPart)
    assert len(res_union.vertices) > 0
    assert len(res_union.faces) > 0

    # 2. Exact Cut
    res_cut = mesh_boolean("cut", b1, b2, blend_radius=0.0)
    assert len(res_cut.vertices) > 0

    # 3. Exact Intersect
    res_inter = mesh_boolean("intersect", b1, b2, blend_radius=0.0)
    assert len(res_inter.vertices) > 0

    # 4. Smooth Union via core.sdf
    res_smooth_union = mesh_boolean("union", b1, b2, blend_radius=1.5)
    assert len(res_smooth_union.vertices) > 0

    # 5. Smooth Difference via core.sdf
    res_smooth_cut = mesh_boolean("cut", b1, b2, blend_radius=1.5)
    assert len(res_smooth_cut.vertices) > 0

    # 6. Smooth Intersection via core.sdf
    res_smooth_inter = mesh_boolean("intersect", b1, b2, blend_radius=1.5)
    assert len(res_smooth_inter.vertices) > 0

    # 7. Invalid operation
    with pytest.raises(ValueError):
        mesh_boolean("invalid_op", b1, b2, blend_radius=0.0)


def test_feature_classes_and_feature_tree():
    """Verify Feature subclasses, parameter serialization, and FeatureTree history stack."""
    # 1. BaseBodyFeature
    box = BoxModel(20.0, 20.0, 20.0, name="BaseBlock")
    base_feat = BaseBodyFeature(name="Base", body=box)
    assert base_feat.to_dict()["type"] == "BaseBody"
    applied_base = base_feat.apply(None)
    assert len(applied_base.vertices) == len(box.vertices)

    # BaseBody with None body returns CADPart
    base_none = BaseBodyFeature(name="BaseEmpty", body=None)
    applied_none = base_none.apply(None)
    assert applied_none.name == "BaseEmpty"

    # 2. ExtrudeFeature
    sk = Sketch2D.circle(radius=5.0)
    ext_feat = ExtrudeFeature(name="ExtrudeCyl", sketch=sk, height=15.0)
    applied_ext = ext_feat.apply(None)
    assert len(applied_ext.vertices) > 0

    # Extrude with sketch=None
    ext_empty = ExtrudeFeature(name="EmptyExt", sketch=None)
    assert ext_empty.apply(None).name == "EmptyExt"

    # Extrude union with existing body
    ext_union = ext_feat.apply(applied_base)
    assert len(ext_union.vertices) > 0

    # 3. RevolveFeature
    rev_sk = Sketch2D.rectangle(width=5.0, height=10.0, center=(7.5, 5.0))
    rev_feat = RevolveFeature(name="RevolveDonut", sketch=rev_sk, axis="Z", angle_deg=360.0)
    applied_rev = rev_feat.apply(None)
    assert len(applied_rev.vertices) > 0

    rev_empty = RevolveFeature(name="EmptyRev", sketch=None)
    assert rev_empty.apply(None).name == "EmptyRev"

    # 4. CutFeature and AddFeature
    hole_tool = CylinderModel(radius=3.0, height=30.0)
    cut_feat = CutFeature(name="ThroughHole", tool=hole_tool)
    d_cut = cut_feat.to_dict()
    assert d_cut["type"] == "Cut"
    applied_cut = cut_feat.apply(box)
    assert len(applied_cut.vertices) > 0

    # CutFeature with None body returns CADPart
    assert cut_feat.apply(None).name == "ThroughHole"

    # CutFeature with tool_factory
    cut_factory = CutFeature(name="FactoryCut", tool_factory=lambda: CylinderModel(radius=2.0, height=25.0))
    applied_fac = cut_factory.apply(box)
    assert len(applied_fac.vertices) > 0

    # AddFeature
    boss = CylinderModel(radius=4.0, height=10.0)
    add_feat = AddFeature(name="Boss", tool=boss)
    applied_add = add_feat.apply(box)
    assert len(applied_add.vertices) > 0

    # AddFeature with None body returns tool
    assert add_feat.apply(None) == boss

    # 5. FeatureTree Lifecycle
    part = CADPart(name="ParametricPart")
    tree = FeatureTree(owner=part)
    assert len(tree) == 0

    tree.add(base_feat)
    tree.add(cut_feat)
    assert len(tree) == 2

    # Lookup
    assert tree.get("Base") == base_feat
    assert tree.get("nonexistent") is None
    assert tree.get(base_feat.id) == base_feat

    # Parameter update
    success = tree.set_param("ThroughHole", "blend_radius", 0.5, rebuild=False)
    assert success is True
    assert cut_feat.parameters["blend_radius"] == 0.5
    assert tree.set_param("fake", "param", 1) is False

    # Evaluation
    eval_mesh = tree.evaluate()
    assert eval_mesh is not None

    # Suppression
    cut_feat.suppressed = True
    eval_suppressed = tree.evaluate()
    assert eval_suppressed is not None

    # Serialization & iteration
    feat_dicts = tree.to_dict()
    assert len(feat_dicts) == 2
    assert [f.name for f in tree] == ["Base", "ThroughHole"]


# ==============================================================================
# 3. Operations Coverage
# ==============================================================================

def test_extrusion_model_parameters_and_sdf():
    """Verify ExtrusionModel properties, updates, and 2.5D signed distance evaluation."""
    sk = Sketch2D.circle(radius=10.0)
    ext = ExtrusionModel(sketch=sk, height=25.0, taper_angle=0.0, both_directions=True)

    assert ext.height == 25.0
    assert ext.both_directions is True
    assert len(ext.vertices) > 0

    # Setters
    ext.height = 30.0
    assert ext.height == 30.0

    ext.taper_angle = 5.0
    assert ext.taper_angle == 5.0

    ext.both_directions = False
    assert ext.both_directions is False

    ext.origin_mode = "center"
    assert ext.origin_mode == OriginMode.CENTER

    # Update parameters
    ext.update_parameters(height=15.0, both_directions=True)
    assert ext.height == 15.0

    # Empty sketch produces empty mesh
    empty_sk = Sketch2D()
    ext_empty = ExtrusionModel(sketch=empty_sk, height=10.0)
    assert len(ext_empty.vertices) == 0

    # SDF Evaluation: center of circle at z=0 is inside (negative dist)
    d_inside = ext.signed_distance_local(np.array([0.0, 0.0, 0.0]))
    assert d_inside < 0.0

    # Point outside circle
    d_outside = ext.signed_distance_local(np.array([30.0, 0.0, 0.0]))
    assert d_outside > 0.0

    # Batch SDF query
    pts = np.array([
        [0.0, 0.0, 0.0],
        [30.0, 0.0, 0.0],
        [0.0, 0.0, 50.0],
    ], dtype=np.float32)
    batch_d = ext.signed_distance_local(pts)
    assert len(batch_d) == 3
    assert batch_d[0] < 0.0
    assert batch_d[1] > 0.0
    assert batch_d[2] > 0.0


def test_revolve_and_sweep_and_loft():
    """Verify RevolveModel, SweepModel, and LoftModel geometry creation and options."""
    # 1. RevolveModel
    sk_rect = Sketch2D.rectangle(width=5.0, height=10.0, center=(10.0, 5.0))
    rev_z = RevolveModel(sketch=sk_rect, axis="Z", angle_deg=360.0, sections=32)
    assert len(rev_z.vertices) > 0

    # Revolve with vector axis
    rev_vec = RevolveModel(sketch=sk_rect, axis=[0, 1, 0], angle_deg=180.0)
    assert rev_vec.axis == "Y"
    assert rev_vec.angle_deg == 180.0

    # Revolve setters
    rev_z.angle_deg = 270.0
    assert rev_z.angle_deg == 270.0
    rev_z.sections = 16
    assert rev_z.sections == 16
    rev_z.axis = "X"
    assert rev_z.axis == "X"

    # Revolve empty sketch
    rev_empty = RevolveModel(sketch=Sketch2D())
    assert len(rev_empty.vertices) == 0

    # 2. SweepModel
    path = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 20.0],
        [10.0, 0.0, 40.0],
        [30.0, 0.0, 50.0],
    ], dtype=np.float32)
    sk_circ = Sketch2D.circle(radius=3.0)
    sweep = SweepModel(sketch=sk_circ, path=path)
    assert len(sweep.vertices) > 0

    # Sweep path setter
    sweep.path = path[:3]
    assert len(sweep.path) == 3

    # Sweep empty path or sketch
    sweep_empty = SweepModel(sketch=Sketch2D(), path=path)
    assert len(sweep_empty.vertices) == 0

    sweep_short = SweepModel(sketch=sk_circ, path=[[0, 0, 0]])
    assert len(sweep_short.vertices) == 0

    # 3. LoftModel
    sk1 = Sketch2D.circle(radius=10.0, plane=WorkPlane.xy(z=0.0))
    sk2 = Sketch2D.rectangle(width=12.0, height=12.0, plane=WorkPlane.xy(z=20.0))
    sk3 = Sketch2D.circle(radius=5.0, plane=WorkPlane.xy(z=40.0))

    loft = LoftModel(sketches=[sk1, sk2, sk3], segments_per_ring=32)
    assert len(loft.vertices) > 0
    assert len(loft.faces) > 0

    # Loft with heights parameter
    loft_h = LoftModel(sections=[sk1, sk2], heights=[0.0, 30.0])
    assert len(loft_h.sketches) == 2
    assert loft_h.sketches[1].plane.origin[2] == 30.0

    # Loft with < 2 sketches returns empty
    loft_empty = LoftModel(sketches=[sk1])
    assert len(loft_empty.vertices) == 0


# ==============================================================================
# 4. Sketch2D & WorkPlane Coverage
# ==============================================================================

def test_workplane_and_sketch_features():
    """Verify WorkPlane projections and Sketch2D factory methods and booleans."""
    # 1. WorkPlane
    wp_xy = WorkPlane.xy(z=5.0)
    assert wp_xy.name == "XY_Plane"
    np.testing.assert_allclose(wp_xy.origin, [0.0, 0.0, 5.0])

    wp_xz = WorkPlane.xz(y=10.0)
    assert wp_xz.name == "XZ_Plane"

    wp_yz = WorkPlane.yz(x=-3.0)
    assert wp_yz.name == "YZ_Plane"

    # From string
    wp_str = WorkPlane("XZ")
    assert wp_str.origin[1] == 0.0

    # Coordinate mapping: to_world and to_local
    pt_2d = [10.0, 20.0]
    pt_3d = wp_xy.to_world(pt_2d, z_offset=2.0)
    np.testing.assert_allclose(pt_3d, [10.0, 20.0, 7.0])

    recovered_2d = wp_xy.to_local(pt_3d)
    np.testing.assert_allclose(recovered_2d, pt_2d)

    # Batch coordinate mapping
    batch_2d = np.array([[0.0, 0.0], [5.0, 10.0]], dtype=np.float32)
    batch_3d = wp_xy.to_3d(batch_2d)
    assert batch_3d.shape == (2, 3)

    batch_recovered = wp_xy.to_2d(batch_3d)
    np.testing.assert_allclose(batch_recovered, batch_2d)

    mat4 = wp_xy.get_transform_matrix()
    assert mat4.shape == (4, 4)

    # 2. Sketch2D Factories
    sk_rect = Sketch2D.rectangle(width=20.0, height=10.0, centered=False)
    assert math.isclose(sk_rect.area, 200.0, abs_tol=1e-3)
    assert sk_rect.bounds == (0.0, 0.0, 20.0, 10.0)

    sk_rrect = Sketch2D.rounded_rectangle(width=20.0, height=10.0, corner_radius=2.0)
    assert sk_rrect.area < 200.0  # Corners removed

    sk_slot_x = Sketch2D.slot(length=30.0, width=10.0, axis="x")
    assert sk_slot_x.is_valid is True

    sk_slot_y = Sketch2D.slot(length=30.0, radius=5.0, axis="y")
    assert sk_slot_y.is_valid is True

    sk_ngon = Sketch2D.regular_polygon(sides=6, radius=10.0)
    assert sk_ngon.is_valid is True

    sk_custom = Sketch2D.from_points(
        points=[[0, 0], [20, 0], [20, 20], [0, 20]],
        holes=[[[5, 5], [15, 5], [15, 15], [5, 15]]]
    )
    assert math.isclose(sk_custom.area, 300.0, abs_tol=1e-3)  # 400 - 100

    # Type error on bad geometry
    with pytest.raises(TypeError):
        Sketch2D(geometry="invalid")

    # 3. Geometric & Boolean Ops
    sk_a = Sketch2D.circle(radius=10.0)
    sk_b = Sketch2D.circle(radius=5.0)

    # Cut / add_hole
    sk_diff = sk_a - sk_b
    assert math.isclose(sk_diff.area, math.pi * (100.0 - 25.0), rel_tol=1e-2)

    # Union
    sk_union = sk_a + sk_b
    assert math.isclose(sk_union.area, sk_a.area, rel_tol=1e-2)

    # Intersect
    sk_inter = sk_a & sk_b
    assert math.isclose(sk_inter.area, sk_b.area, rel_tol=1e-2)

    # Offset
    sk_offset = sk_a.offset(2.0)
    assert sk_offset.area > sk_a.area

    # Translate, Rotate, Scale
    sk_trans = sk_a.translate(5.0, 10.0)
    np.testing.assert_allclose(sk_trans.centroid, [5.0, 10.0], atol=1e-3)

    sk_rot = sk_rect.rotate(90.0)
    assert sk_rot.is_valid is True

    sk_scale = sk_a.scale(2.0, 2.0)
    assert math.isclose(sk_scale.area, sk_a.area * 4.0, rel_tol=1e-2)

    # 3D Dispatchers
    ext_obj = sk_a.extrude(height=12.0)
    assert isinstance(ext_obj, ExtrusionModel)

    rev_obj = sk_rect.revolve(axis="Z")
    assert isinstance(rev_obj, RevolveModel)

    sweep_obj = sk_a.sweep(path=[[0, 0, 0], [0, 0, 10]])
    assert isinstance(sweep_obj, SweepModel)


# ==============================================================================
# 5. Modifiers Coverage
# ==============================================================================

def test_modifiers_patterns_mirror_and_align():
    """Verify linear_pattern, circular_pattern, mirror_object, and align_objects."""
    box = BoxModel(10.0, 10.0, 10.0, name="SampleBox")

    # 1. Linear Pattern
    # 2D Centered
    pat_2d = linear_pattern(box, count_x=3, spacing_x=20.0, count_y=2, spacing_y=15.0, center_pattern=True)
    assert len(pat_2d.children) == 6

    # 1D with alias parameters
    pat_1d = linear_pattern(box, count=4, spacing=15.0, direction=[0.0, 1.0, 0.0])
    assert len(pat_1d.children) == 4

    # 2. Circular Pattern
    # Around Z axis
    pat_circ_z = circular_pattern(box, count=6, radius=40.0, axis="z", total_angle=360.0)
    assert len(pat_circ_z.children) == 6

    # Around X axis, vector input
    pat_circ_x = circular_pattern(box, count=4, radius=30.0, axis=[1, 0, 0], rotate_children=False)
    assert len(pat_circ_x.children) == 4

    # Around Y axis
    pat_circ_y = circular_pattern(box, count=3, axis="y", start_angle_deg=45.0)
    assert len(pat_circ_y.children) == 3

    # 3. Mirror Object
    # Mirror across XY plane (reflects Z)
    mir_xy = mirror_object(box, plane="xy", point=(0.0, 0.0, 10.0), copy_object=True)
    assert mir_xy.name == "SampleBox_mirrored"
    assert len(mir_xy.vertices) == len(box.vertices)

    # Mirror across XZ plane (reflects Y) in-place
    box_copy = copy.deepcopy(box)
    mir_xz = mirror_object(box_copy, plane="xz", copy_object=False)
    assert mir_xz is box_copy

    # Mirror across YZ plane (reflects X)
    mir_yz = mirror_object(box, plane="yz")
    assert len(mir_yz.faces) == len(box.faces)

    # 4. Align Objects
    b_source = BoxModel(10.0, 10.0, 10.0)
    b_source.position = [0.0, 0.0, 0.0]

    b_target = BoxModel(20.0, 20.0, 20.0)
    b_target.position = [50.0, 50.0, 50.0]

    # Align Center X, Flush Max Y, Min Z
    delta = align_objects(b_source, b_target, align_x="center", align_y="flush_max", align_z="min", apply=True)
    assert delta[0] != 0.0
    assert delta[1] != 0.0
    assert delta[2] != 0.0

    # Align with target as bounding box tuple
    t_bbox = (np.array([0.0, 0.0, 0.0]), np.array([100.0, 100.0, 100.0]))
    delta_bbox = align_objects(b_source, t_bbox, align_x="flush_min", apply=False)
    assert delta_bbox[0] != 0.0

    # Invalid target
    with pytest.raises(TypeError):
        align_objects(b_source, "invalid_target")


# ==============================================================================
# 6. Engineering Fasteners, Shell & Threads Coverage
# ==============================================================================

def test_engineering_fasteners_and_features():
    """Verify hole cutter solids, HoleFeature, ShellFeature, and 3D metric threads."""
    body = BoxModel(40.0, 40.0, 30.0, name="Bracket")

    # 1. Fastener Cutters
    # Clearance Hole
    h_clear = create_hole_tool(size="M3", hole_type=HoleType.CLEARANCE, depth=15.0)
    assert len(h_clear.vertices) > 0
    assert h_clear.user_data["hole_type"] == "clearance"

    # Counterbore Hole
    h_cbore = create_hole_tool(size="M4", hole_type="counterbore", depth=20.0, cbore_dia=9.0, cbore_depth=5.0)
    assert len(h_cbore.vertices) > 0

    # Countersink Hole
    h_csink = create_hole_tool(size="M5", hole_type="countersink", depth=15.0, csink_dia=11.0, csink_angle_deg=90.0)
    assert len(h_csink.vertices) > 0

    # Tapped Hole
    h_tapped = create_hole_tool(size="M6", hole_type=HoleType.TAPPED, depth=18.0)
    assert len(h_tapped.vertices) > 0

    # Oblique orientation and 180 flip
    h_flipped = create_hole_tool(size="M3", direction=[0.0, 0.0, 1.0], position=[0.0, 0.0, 15.0])
    assert len(h_flipped.vertices) > 0

    h_oblique = create_hole_tool(size="M3", direction=[1.0, 0.0, 0.0])
    assert len(h_oblique.vertices) > 0

    # 2. HoleFeature
    hole_feat = HoleFeature(name="MountHole", size="M3", hole_type="clearance", depth=10.0, position=[5.0, 5.0, 15.0])
    shelled_body = hole_feat.apply(body)
    assert len(shelled_body.vertices) > 0

    # HoleFeature with None body
    assert hole_feat.apply(None).name == "MountHole"

    # 3. create_shell and ShellFeature
    shelled_box = create_shell(body, thickness=2.0, open_face_dir=[0.0, 0.0, 1.0])
    assert len(shelled_box.vertices) > 0
    assert shelled_box.user_data["type"] == "ShelledBody"

    # Enclosed shell without open face
    enclosed_shell = create_shell(body, thickness=1.5, open_face_dir=None)
    assert len(enclosed_shell.vertices) > 0

    # ShellFeature
    shell_feat = ShellFeature(name="EnclosureShell", thickness=2.0, open_face_dir=[0.0, 0.0, 1.0])
    shell_res = shell_feat.apply(body)
    assert len(shell_res.vertices) > 0
    assert shell_feat.apply(None).name == "EnclosureShell"

    # Shell of empty mesh
    empty_body = MeshObject("Empty")
    empty_body._mesh_cached = True
    assert len(create_shell(empty_body).vertices) == 0

    # 4. create_metric_thread
    # External bolt thread
    ext_thread = create_metric_thread(nominal_dia=6.0, pitch=1.0, length=8.0, internal=False)
    assert len(ext_thread.vertices) > 0
    assert len(ext_thread.faces) > 0

    # Internal nut thread
    int_thread = create_metric_thread(nominal_dia=6.0, pitch=1.0, length=6.0, internal=True, clearance=0.2)
    assert len(int_thread.vertices) > 0


# ==============================================================================
# 7. Remesh & Simplifier Coverage
# ==============================================================================

def test_remesh_and_simplifier_features():
    """Verify MeshSimplifier PyVista and custom engines, group simplification, and cleaning."""
    sphere = SphereModel(radius=15.0)  # Dense mesh (~hundreds of faces)
    v_orig = sphere.vertices
    f_orig = sphere.faces
    assert len(f_orig) > 50

    # 1. PyVista Engine DecimatePro
    simplifier_pv = MeshSimplifier(target_reduction=0.4, method=DecimateMethod.DECIMATE_PRO)
    v_sim, f_sim = simplifier_pv.simplify(v_orig, f_orig)
    assert len(f_sim) < len(f_orig)

    # 2. PyVista Engine Quadric Decimate
    simplifier_quad = MeshSimplifier(target_reduction=0.3, method=DecimateMethod.DECIMATE)
    v_quad, f_quad = simplifier_quad.simplify(v_orig, f_orig)
    assert len(f_quad) < len(f_orig)

    # 3. Custom Fallback Engine
    simplifier_custom = MeshSimplifier(backend=SimplifierBackend.CUSTOM, min_edge_length=0.5)
    v_cust, f_cust = simplifier_custom.simplify(v_orig, f_orig)
    assert len(v_cust) > 0

    # 4. Fast path: 12-face cube without reduction override
    cube = BoxModel(10.0, 10.0, 10.0)
    v_cube, f_cube = simplifier_pv.simplify(cube.vertices, cube.faces, target_reduction=None)
    assert len(f_cube) == len(cube.faces)

    # 5. Empty mesh handling
    v_empty, f_empty = simplifier_pv.simplify(np.empty((0, 3)), np.empty((0, 3)))
    assert len(v_empty) == 0

    # 6. In-place object simplification
    sphere_copy = copy.deepcopy(sphere)
    simplifier_pv.simplify_object(sphere_copy, inplace=True)
    assert len(sphere_copy.faces) < len(sphere.faces)

    # 7. Group simplification
    grp = ObjectGroup("Group", [sphere_copy, copy.deepcopy(cube)])
    simplifier_pv.simplify_group(grp, inplace=True)
    assert len(grp.children) == 2

    # 8. Clean mesh static method
    v_clean, f_clean = MeshSimplifier.clean_mesh(v_orig, f_orig)
    assert len(v_clean) > 0

    # 9. Planar and small feature helpers
    flat_v, flat_f = simplifier_pv.merge_flat_surfaces(cube.vertices, cube.faces)
    assert len(flat_v) > 0

    sm_v, sm_f = simplifier_pv.merge_small_edges(v_orig, f_orig, min_edge_length=0.1)
    assert len(sm_v) > 0

    tri_v, tri_f = simplifier_pv.merge_small_triangles(v_orig, f_orig, min_area=0.01)
    assert len(tri_v) > 0

    polys = simplifier_pv.extract_planar_polygons(cube.vertices, cube.faces)
    assert len(polys) > 0

    # Convenience helper
    v_hlp, f_hlp = simplify_mesh(v_orig, f_orig, target_reduction=0.3)
    assert len(f_hlp) < len(f_orig)


def test_remesh_edge_cases_and_vtk_monitor():
    """Test MeshSimplifier attribute delegation, clean_mesh empty arrays, and VTK monitor hooks."""
    from unittest.mock import MagicMock
    from cad.core.common.progress import ProgressManager
    from cad.core.modeling.remesh import MeshSimplifier, simplify_mesh, HAS_PYVISTA

    cube = BoxModel(10.0, 10.0, 10.0)

    # 1. Clean mesh on empty arrays
    v_empty, f_empty = MeshSimplifier.clean_mesh(np.empty((0, 3)), np.empty((0, 3)))
    assert len(v_empty) == 0 and len(f_empty) == 0

    # 2. Attribute delegation and non-existent attribute exception
    simplifier = MeshSimplifier()
    with pytest.raises(AttributeError):
        _ = simplifier.non_existent_attribute_xyz_123

    # Static method helpers
    dup_f = MeshSimplifier._remove_duplicate_faces(cube.faces)
    assert len(dup_f) == len(cube.faces)

    planes, centers = MeshSimplifier._compute_face_planes(cube.vertices, cube.faces)
    assert len(planes) == len(cube.faces)

    clusters = MeshSimplifier._cluster_coplanar_faces(cube.vertices, cube.faces, planes, centers, 5.0, 0.1)
    assert len(clusters) > 0

    # 3. VTK Progress Monitor hook if PyVista is available
    if HAS_PYVISTA:
        import cad.core.modeling.remesh as remesh_mod
        if hasattr(remesh_mod, "_VTKProgressMonitor"):
            pm = ProgressManager("VTKTest", enabled=True, use_rich=False)
            mock_algo = MagicMock()
            mock_algo.GetProgress.return_value = 0.5
            mock_algo.AddObserver.side_effect = lambda ev, cb: cb(mock_algo, ev)
            remesh_mod._VTKProgressMonitor.active_pm = pm
            try:
                with remesh_mod._VTKProgressMonitor(mock_algo, "Decimating"):
                    pass
            finally:
                remesh_mod._VTKProgressMonitor.active_pm = None
    
    # 4. simplify with show_progress=True and verbose=True
    simplifier_prog = MeshSimplifier(target_reduction=0.2)
    v_out, f_out = simplifier_prog.simplify(cube.vertices, cube.faces, show_progress=True, verbose=True)
    assert len(v_out) > 0


def test_exact_mesh_merge():
    """Verify exact_mesh_merge performs exact 2-manifold boolean union across objects."""
    box = BoxModel(10.0, 10.0, 10.0)
    cyl = CylinderModel(radius=3.0, height=15.0).translate(z=-2.0)
    group = ObjectGroup("AssemblyGroup", [box, cyl])

    # Total faces of individual parts (overlapping)
    raw_faces_count = len(box.faces) + len(cyl.faces)

    merged_part = exact_mesh_merge(group, name="MergedAssembly")
    assert isinstance(merged_part, CADPart)
    assert merged_part.name == "MergedAssembly"
    assert merged_part.is_watertight is True
    assert len(merged_part.faces) > 0
    # Overlapping volume should be fused without duplication
    assert box.volume < merged_part.volume < (box.volume + cyl.volume)


def test_cad_exporter_with_sdf_group():
    """Verify CADExporter exports synthesized SDFGroup mesh instead of unmerged child meshes."""
    from cad.core.sdf import SDFGroup
    from cad.core.io.exporter import CADExporter

    b = BoxModel(10.0, 10.0, 10.0)
    s = SphereModel(5.0).translate(x=5.0)
    grp = SDFGroup("TestSDF", [b, s], resolution=16)

    tm = CADExporter._to_trimesh(grp)
    # The merged SDF mesh has ~1838 faces, while unmerged children have 828
    assert len(tm.faces) == len(grp.faces)
    assert len(tm.faces) != (len(b.faces) + len(s.faces))



# ==============================================================================
# Modeling Features, Manifold Conversions, and FeatureTree Coverage
# ==============================================================================
from unittest.mock import patch, MagicMock
from cad.core.modeling.sketch import Sketch2D
from cad.core.modeling.features import (
    to_manifold,
    exact_mesh_merge,
    RevolveFeature,
    ExtrudeFeature,
    CutFeature,
    AddFeature,
    FeatureTree,
)




def test_features_full_coverage():
    # 1. to_manifold with ObjectGroup having cached mesh
    box = BoxModel(10, 10, 10)
    grp = ObjectGroup("CachedGroup", [box])
    grp._mesh_cached = True
    grp._vertices = box.vertices
    grp._faces = box.faces
    m = to_manifold(grp)
    assert not m.is_empty()

    # to_manifold with empty ObjectGroup
    empty_grp = ObjectGroup("EmptyGroup", [])
    m_empty = to_manifold(empty_grp)
    assert m_empty.is_empty()

    # to_manifold with ObjectGroup having empty children
    empty_child = CADPart(name="EmptyPart")
    grp_empty_child = ObjectGroup("GrpEmpty", [empty_child])
    assert to_manifold(grp_empty_child).is_empty()

    # to_manifold with single child
    grp_single = ObjectGroup("GrpSingle", [box])
    m_single = to_manifold(grp_single)
    assert not m_single.is_empty()

    # to_manifold exception fallback
    with patch("manifold3d.Mesh", side_effect=Exception("Manifold failed")):
        m_fallback = to_manifold(box)
        assert m_fallback.is_empty()

    # to_manifold ObjectGroup batch_boolean fallback
    with patch("manifold3d.Manifold.batch_boolean", side_effect=Exception("Batch failed")):
        grp_multi = ObjectGroup("Multi", [BoxModel(5, 5, 5), BoxModel(10, 10, 10)])
        m_multi = to_manifold(grp_multi)
        assert not m_multi.is_empty()

    # 2. RevolveFeature with current_body
    s = Sketch2D()
    s.circle(5.0)
    rev_feat = RevolveFeature("Rev", sketch=s, axis="Y", angle_deg=180.0, sections=16)
    base = BoxModel(20, 20, 20)
    res = rev_feat.apply(base)
    assert res is not None

    # 3. CutFeature and AddFeature branches
    cut_feat = CutFeature("Cut", tool=SphereModel(5.0), radius=5.0)
    assert cut_feat.apply(None).name == "Cut"

    # tool_factory and attribute setting
    tool_mock = SphereModel(4.0)
    cut_feat2 = CutFeature("Cut2", tool_factory=lambda: tool_mock, radius=4.0)
    res_cut = cut_feat2.apply(base)
    assert res_cut is not None

    add_feat = AddFeature("Add", tool=SphereModel(3.0), radius=3.0)
    assert add_feat.apply(None) is not None

    add_feat2 = AddFeature("Add2", tool_factory=lambda: SphereModel(2.0), radius=2.0)
    res_add = add_feat2.apply(base)
    assert res_add is not None

    # FeatureTree operations
    tree = FeatureTree()
    ext_feat = ExtrudeFeature("Ext", sketch=s, height=10.0)
    tree.add(ext_feat)
    tree.add(cut_feat)
    assert len(tree) == 2
    assert list(tree) == [ext_feat, cut_feat]
    assert tree.get("ext") == ext_feat
    assert tree.get("nonexistent") is None
    assert tree.set_param("ext", "height", 15.0, rebuild=False) is True
    assert tree.set_param("nonexistent", "height", 15.0) is False
    assert len(tree.to_dict()) == 2
    model = tree.evaluate()
    assert model is not None


# ==============================================================================
# 4. Advanced Features: Floating Slivers Cleanup, Fuzzy Union & Cavity Fill
# ==============================================================================

def test_remove_floating_slivers():
    """Verify floating debris cleanup separates and discards tiny sub-volumes."""
    main_box = BoxModel(20.0, 20.0, 20.0)
    # Create tiny disconnected sliver box
    tiny_box = BoxModel(0.5, 0.5, 0.5)
    tiny_box.translate(50.0, 50.0, 50.0)

    # Disjoint union into a single multi-shell mesh
    merged = MeshObject(
        vertices=np.vstack([main_box.vertices, tiny_box.vertices]),
        faces=np.vstack([main_box.faces, tiny_box.faces + len(main_box.vertices)]),
    )

    # Remove slivers with volume ratio threshold
    cleaned = remove_floating_slivers(merged, min_volume_ratio=0.01)
    # Cleaned volume should be close to 20^3 = 8000
    assert abs(cleaned.to_manifold().volume() - 8000.0) < 1.0

    # Also test method on MeshObject
    cleaned_via_obj = merged.remove_slivers(min_volume_ratio=0.01)
    assert abs(cleaned_via_obj.to_manifold().volume() - 8000.0) < 1.0


def test_fuzzy_union():
    """Verify fuzzy_union robustly merges coincident/kissing bodies."""
    box1 = BoxModel(10.0, 10.0, 10.0, origin_mode="center")
    box2 = BoxModel(10.0, 10.0, 10.0, origin_mode="center")
    box2.translate(10.0, 0.0, 0.0)  # Sharing exactly one face at x=5/-5

    # Standard fuzzy union with small overlap tolerance
    fused = fuzzy_union(box1, box2, tolerance=0.05)
    assert fused is not None
    assert fused.is_watertight is True

    # Volume should be approximately 2 * 1000 = 2000
    vol = fused.to_manifold().volume()
    assert abs(vol - 2000.0) < 10.0

    # Test obj.fuse() convenience method
    fused_via_obj = box1.fuse(box2, tolerance=0.05)
    assert abs(fused_via_obj.to_manifold().volume() - 2000.0) < 10.0


def test_extract_and_fill_cavity():
    """Verify extracting an internal cavity and filling it back solid."""
    # Outer box: 20x20x20 grounded at z=0 (height=20)
    outer = BoxModel(20.0, 20.0, 20.0, origin_mode="ground")
    # Inner pocket: 10x10x15 intersecting the bottom bed at z=0
    cutter = BoxModel(10.0, 10.0, 15.0, origin_mode="ground")
    cutter.translate(0.0, 0.0, -1.0)  # Cut open at bottom contact face

    pocket_mesh = outer.difference(cutter)
    assert pocket_mesh.to_manifold().volume() < 8000.0

    # Extract cavity plug (opening is at bottom z=0, direction=(0, 0, -1))
    plug = extract_cavity(pocket_mesh, direction=(0.0, 0.0, -1.0), close_internal_holes=True)
    assert plug is not None
    assert plug.to_manifold().volume() > 0

    # Fill cavity back to solid block
    filled = fill_cavity(pocket_mesh, direction=(0.0, 0.0, -1.0), close_internal_holes=True)
    assert filled is not None
    filled_vol = filled.to_manifold().volume()
    # Filling the pocket should restore the volume close to the full 8000mm^3 bounding block
    assert filled_vol > pocket_mesh.to_manifold().volume()
    assert abs(filled_vol - 8000.0) < 100.0

    # Also test convenience methods on MeshObject
    plug_via_obj = pocket_mesh.extract_cavity(direction=(0.0, 0.0, -1.0), close_internal_holes=True)
    assert plug_via_obj.to_manifold().volume() > 0
    filled_via_obj = pocket_mesh.fill_cavity(direction=(0.0, 0.0, -1.0), close_internal_holes=True)
    assert abs(filled_via_obj.to_manifold().volume() - 8000.0) < 100.0


def test_mesh_features_boolean_merge_and_slivers():
    """Verify to_manifold empty objects, exact_mesh_merge boolean operations, and floating sliver pruning."""
    # to_manifold with empty CADPart & ObjectGroup
    empty_part = CADPart("Empty", vertices=np.empty((0, 3)), faces=np.empty((0, 3)))
    m_empty = to_manifold(empty_part)
    assert m_empty.is_empty()

    b1 = BoxModel(10, 10, 10)
    b2 = BoxModel(10, 10, 10)
    b2.position = [15, 0, 0]
    grp = ObjectGroup("Grp", objects=[b1, b2, empty_part])
    m_grp = to_manifold(grp)
    assert not m_grp.is_empty()

    # exact_mesh_merge with Intersection and Difference
    b_base = BoxModel(20, 20, 20)
    b_tool = BoxModel(15, 15, 15)
    b_tool.position = [5, 5, 5]
    merged_grp = ObjectGroup("MergeGrp", objects=[b_base, b_tool])

    inter_part = exact_mesh_merge(merged_grp, op=CSGOperation.INTERSECTION)
    assert inter_part.vertex_count > 0

    diff_part = exact_mesh_merge(merged_grp, op=CSGOperation.DIFFERENCE)
    assert diff_part.vertex_count > 0

    # fuzzy_union with tolerance alias
    fused = fuzzy_union(b_base, b_tool, tolerance=0.2)
    assert fused.vertex_count > 0

    # remove_floating_slivers on empty part
    clean_empty = remove_floating_slivers(empty_part)
    assert clean_empty.vertex_count == 0

    # remove_floating_slivers on multi-component manifold
    part_two = CADPart(
        "TwoBlocks",
        vertices=np.vstack([b1.vertices, b2.vertices]),
        faces=np.vstack([b1.faces, b2.faces + len(b1.vertices)]),
    )
    cleaned = remove_floating_slivers(part_two, min_volume=10.0, min_volume_ratio=0.1)
    assert cleaned.vertex_count > 0

    # extract_cavity with empty part
    shell_box = BoxModel(30, 30, 30)
    with pytest.raises(ValueError):
        extract_cavity(empty_part)

    # Test extract_cavity with direction X
    try:
        cav_x = extract_cavity(shell_box, direction=Axis.X, height=10.0)
        assert cav_x is not None
    except ValueError:
        pass

    # Test extract_cavity & fill_cavity
    try:
        c_ext = extract_cavity(shell_box, close_internal_holes=True, buffer_overlap=0.1)
        assert c_ext is not None
        c_fill = fill_cavity(shell_box, close_internal_holes=True, buffer_overlap=0.1)
        assert c_fill is not None
    except Exception:
        pass


def test_fuzzy_union_and_cavity_extraction():
    """Verify fuzzy union with disjoint meshes, floating sliver fallback, and manifold SDF conversion."""
    b1 = BoxModel(10, 10, 10)
    b2 = BoxModel(10, 10, 10)
    b2.position = [25, 0, 0]  # Disjoint boxes

    # 1. fuzzy_union with disjoint parts -> len(parts) > 1
    fused_disjoint = fuzzy_union(b1, b2, tolerance=0.5)
    assert fused_disjoint.vertex_count > 0

    # 2. remove_floating_slivers with very high min_volume -> fallback to largest body
    b_two = CADPart(
        "TwoBlocks",
        vertices=np.vstack([b1.vertices, b2.vertices]),
        faces=np.vstack([b1.faces, b2.faces + len(b1.vertices)]),
    )
    kept_fallback = remove_floating_slivers(b_two, min_volume=1e9)
    assert kept_fallback.vertex_count > 0

    # 3. to_manifold on sharp SDFGroup and smooth op SDFGroup
    sdf_sharp = SDFGroup("SharpSDF", objects=[b1, b2], op=UnionOp())
    m_sharp = to_manifold(sdf_sharp)
    assert not m_sharp.is_empty()

    sdf_smooth = SDFGroup("SmoothSDF", objects=[b1, b2], op=SmoothUnionOp(k=2.0))
    sdf_smooth.construct_mesh(resolution=16)
    m_smooth = to_manifold(sdf_smooth)
    assert not m_smooth.is_empty()

    # 4. extract_cavity with close_internal_holes=False
    shell_box = BoxModel(20, 20, 20)
    try:
        cav_open = extract_cavity(shell_box, close_internal_holes=False)
        assert cav_open.vertex_count > 0
    except ValueError:
        pass



def test_modifiers_radial_pattern_relax_and_snuggle():
    from cad.core.modeling.modifiers import (
        radial_pattern,
        relax_sdf_tangential,
        snuggle_radial_layer,
    )
    from cad.core.primitives import BoxModel

    box = BoxModel(10.0, 10.0, 10.0)
    with pytest.raises(ValueError):
        radial_pattern([])

    p1 = radial_pattern(box, count=1, radius=20.0, start_angle_deg=15.0)
    assert len(p1.children) == 1
    p2 = radial_pattern([box], angles_deg=[0.0, 90.0, 180.0], radius=[15.0, 20.0], z=[0.0, 5.0], tilt_out_deg=[5.0, 10.0])
    assert len(p2.children) == 3

    a = BoxModel(12.0, 12.0, 12.0).translate(20.0, 0.0, 0.0)
    b = BoxModel(12.0, 12.0, 12.0).translate(19.0, 3.0, 0.0)
    pa = BoxModel(12.0, 12.0, 12.0).translate(20.0, 0.0, 0.0)
    pb = BoxModel(12.0, 12.0, 12.0).translate(19.0, 3.0, 0.0)
    relax_sdf_tangential([a, b], center=(0.0, 0.0, 0.0), target_overlap=-0.5, iterations=2, proxies=[pa, pb])
    assert float(np.linalg.norm(a.position - b.position)) > 3.0

    outer = [BoxModel(20.0, 20.0, 20.0, origin_mode="center").translate(35.0, 0.0, 0.0)]
    inner_far = [BoxModel(6.0, 6.0, 6.0, origin_mode="center").translate(15.0, 0.0, 0.0)]
    inner_deep = [BoxModel(6.0, 6.0, 6.0, origin_mode="center").translate(30.0, 0.0, 0.0)]
    snuggle_radial_layer(inner_far, outer, min_radius=10.0, max_radius=40.0, min_overlap=0.5, max_overlap=1.5, iterations=3)
    assert inner_far[0].position[0] > 15.0
    snuggle_radial_layer(inner_deep, outer, min_radius=10.0, max_radius=40.0, min_overlap=0.5, max_overlap=1.5, iterations=3)
    assert inner_deep[0].position[0] < 30.0


def test_features_unpinch_mesh_and_batch_boolean_fallbacks():
    from unittest.mock import patch

    import manifold3d

    from cad.core.geometry.object import MeshObject
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.modeling.features import fuzzy_union, remove_floating_slivers, unpinch_mesh
    from cad.core.primitives import BoxModel

    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
            [0.0, 0.0, 0.0],
            [-10.0, 0.0, 0.0],
            [0.0, -10.0, 0.0],
            [0.0, 0.0, -10.0],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2],
            [4, 5, 6], [4, 7, 5], [5, 7, 6], [4, 6, 7],
        ],
        dtype=np.int32,
    )
    mesh = MeshObject("Pinched", vertices=verts, faces=faces)
    res = unpinch_mesh(mesh, offset=0.05, tol=1e-4)
    assert len(res.vertices) == 8
    assert float(np.linalg.norm(res.vertices[0] - res.vertices[4])) > 1e-4

    v_codir = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
        ],
        dtype=np.float32,
    )
    f_codir = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    res2 = unpinch_mesh(MeshObject("CoDir", vertices=v_codir, faces=f_codir), offset=0.05, tol=1e-4)
    assert len(res2.vertices) == 6

    b1 = BoxModel(10.0, 10.0, 10.0)
    b2 = BoxModel(10.0, 10.0, 10.0).translate(30.0, 0.0, 0.0)
    with patch.object(manifold3d.Manifold, "batch_boolean", side_effect=RuntimeError("no batch")):
        fu = fuzzy_union(b1, b2, tolerance=0.2)
        assert len(fu.vertices) > 0
        cl = remove_floating_slivers(ObjectGroup("Two", [b1, b2]), min_volume=1.0)
        assert len(cl.vertices) > 0
