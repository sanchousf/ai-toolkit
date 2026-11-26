"""
Unit tests for Phase 2 Parametric & Procedural 3D CAD Modeling:
- Standard CAD Primitives: WedgeModel, RegularPrismModel
- 2D Sketching Subsystem: WorkPlane, Sketch2D (profiles, booleans, offsets, transforms)
- Procedural 3D Operations: ExtrusionModel, RevolveModel, SweepModel, LoftModel
- Transform Modifiers: linear_pattern, circular_pattern, mirror_object, align_objects
- Exact 3D Booleans: manifold3d CSG (cut, union, intersect) and operator overloads
- Parametric Feature Tree: CADPart, FeatureTree, ExtrudeFeature, CutFeature, rebuild()
"""

import math
import sys
from pathlib import Path
import numpy as np
import pytest
import trimesh

TESTS_DIR = Path(__file__).resolve().parent
CAD_DIR = TESTS_DIR.parent
if str(CAD_DIR) not in sys.path:
    sys.path.insert(0, str(CAD_DIR))

from cad.core.geometry.object import MeshObject
from cad.core.geometry.part import CADPart
from cad.core.primitives.primitives import BoxModel, CylinderModel, WedgeModel, RegularPrismModel
from cad.core.modeling.sketch import WorkPlane, Sketch2D
from cad.core.modeling.operations import ExtrusionModel, RevolveModel, SweepModel, LoftModel
from cad.core.modeling.modifiers import linear_pattern, circular_pattern, mirror_object, align_objects
from cad.core.modeling.features import (
    FeatureTree, BaseBodyFeature, ExtrudeFeature, RevolveFeature, CutFeature, AddFeature, mesh_boolean
)


# ============================================================================
# 1. Standard CAD Primitives: WedgeModel & RegularPrismModel
# ============================================================================

def test_wedge_model_geometry_and_watertightness():
    """Verify WedgeModel geometry, volume, and watertight mesh manifoldness."""
    wedge = WedgeModel(dx=20.0, dy=10.0, dz=15.0, origin_mode="center")
    assert wedge.vertex_count == 6
    assert wedge.face_count == 8

    # Check trimesh watertightness
    mesh = trimesh.Trimesh(vertices=wedge.vertices, faces=wedge.faces)
    assert mesh.is_watertight
    expected_vol = 0.5 * 20.0 * 10.0 * 15.0  # Triangular prism volume: 1500
    assert math.isclose(mesh.volume, expected_vol, rel_tol=1e-3)


def test_wedge_model_sdf():
    """Verify WedgeModel signed distance function inside, outside, and on face."""
    wedge = WedgeModel(dx=20.0, dy=10.0, dz=15.0, origin_mode="ground")
    # Ground mode: X in [-10, 10], Y in [-5, 5], Z in [0, 15]
    # Triangle slope in X-Z from (-10, 0) to (+10, 15)
    p_inside = np.array([2.0, 0.0, 2.0])
    p_outside = np.array([30.0, 0.0, 20.0])
    p_on_bottom = np.array([0.0, 0.0, 0.0])

    assert wedge.signed_distance(p_inside) < 0.0
    assert wedge.signed_distance(p_outside) > 0.0
    assert math.isclose(wedge.signed_distance(p_on_bottom), 0.0, abs_tol=1e-3)

    # Numerical gradient check
    grad = wedge.signed_distance_gradient(p_outside)
    assert math.isclose(np.linalg.norm(grad), 1.0, abs_tol=1e-2)


def test_regular_prism_model_geometry_and_sdf():
    """Verify RegularPrismModel (Hexagon) mesh, watertightness, and analytical SDF."""
    # 6-sided prism (Hexagon), circumradius 10, height 20
    hex_prism = RegularPrismModel(sides=6, circumradius=10.0, height=20.0, origin_mode="center")
    # 2*n + 2 center cap verts = 14 verts
    assert hex_prism.vertex_count == 14
    # 4*n = 24 tris
    assert hex_prism.face_count == 24

    mesh = trimesh.Trimesh(vertices=hex_prism.vertices, faces=hex_prism.faces)
    assert mesh.is_watertight
    # Regular hexagon area = (3*sqrt(3)/2) * r^2 ~ 2.598 * 100 = 259.807
    expected_area = (3.0 * math.sqrt(3.0) / 2.0) * (10.0 ** 2)
    expected_vol = expected_area * 20.0
    assert math.isclose(mesh.volume, expected_vol, rel_tol=1e-2)

    # SDF evaluation
    p_center = np.array([0.0, 0.0, 0.0])
    p_outside = np.array([20.0, 0.0, 0.0])
    assert hex_prism.signed_distance(p_center) < 0.0
    assert hex_prism.signed_distance(p_outside) > 5.0


# ============================================================================
# 2. 2D Sketching Subsystem: WorkPlane & Sketch2D
# ============================================================================

def test_workplane_transforms():
    """Verify WorkPlane 2D <-> 3D coordinate transformations for XY, XZ, YZ and custom planes."""
    xy_plane = WorkPlane("XY")
    p2d = (10.0, 20.0)
    p3d = xy_plane.to_3d(p2d, z_offset=5.0)
    np.testing.assert_allclose(p3d, [10.0, 20.0, 5.0])
    np.testing.assert_allclose(xy_plane.to_2d(p3d), p2d)

    xz_plane = WorkPlane("XZ")
    p3d_xz = xz_plane.to_3d((15.0, 25.0), z_offset=0.0)
    np.testing.assert_allclose(p3d_xz, [15.0, 0.0, 25.0])
    np.testing.assert_allclose(xz_plane.to_2d(p3d_xz), (15.0, 25.0))

    yz_plane = WorkPlane("YZ")
    p3d_yz = yz_plane.to_3d((5.0, 8.0), z_offset=0.0)
    np.testing.assert_allclose(p3d_yz, [0.0, 5.0, 8.0])


def test_sketch2d_primitives_and_booleans():
    """Verify Sketch2D creation of rectangles, circles, slots, and 2D booleans."""
    rect = Sketch2D.rectangle(40.0, 20.0)
    assert math.isclose(rect.area, 800.0, rel_tol=1e-3)
    assert rect.is_valid

    circle = Sketch2D.circle(radius=5.0)
    assert math.isclose(circle.area, math.pi * 25.0, rel_tol=1e-2)

    slot = Sketch2D.slot(length=30.0, radius=5.0)
    assert slot.is_valid
    assert slot.area > 0.0

    rounded = Sketch2D.rounded_rectangle(width=50.0, height=30.0, corner_radius=5.0)
    assert rounded.is_valid
    assert rounded.area < 1500.0  # Less than sharp 50x30 rectangle

    # Cut circle hole from rectangle
    plate_with_hole = rect.cut(circle)
    expected_area = 800.0 - (math.pi * 25.0)
    assert math.isclose(plate_with_hole.area, expected_area, rel_tol=1e-2)

    # Offset (buffer)
    expanded = rect.offset(2.0)
    assert expanded.area > rect.area

    # Transforms
    moved = rect.translate(10.0, -5.0)
    np.testing.assert_allclose(moved.bounds[0], -10.0)  # -20 + 10 = -10


# ============================================================================
# 3. Procedural 3D Operations: Extrude, Revolve, Sweep, Loft
# ============================================================================

def test_extrusion_model_watertightness_and_sdf():
    """Verify ExtrusionModel generates watertight 3D mesh and evaluates 2.5D SDF."""
    sketch = Sketch2D.rounded_rectangle(40.0, 30.0, corner_radius=4.0).cut(
        Sketch2D.circle(radius=6.0)
    )
    extrude = ExtrusionModel(sketch=sketch, height=12.0, plane="XY")
    assert extrude.vertex_count > 0
    assert extrude.face_count > 0

    mesh = trimesh.Trimesh(vertices=extrude.vertices, faces=extrude.faces)
    assert mesh.is_watertight
    assert mesh.volume > 0.0

    # Test 2.5D SDF
    # Point inside the solid part of the plate
    p_solid = np.array([12.0, 8.0, 6.0])
    assert extrude.signed_distance(p_solid) < 0.0

    # Point in the cut hole at center
    p_hole = np.array([0.0, 0.0, 6.0])
    assert extrude.signed_distance(p_hole) > 0.0

    # Point far outside in Z
    p_far_z = np.array([12.0, 8.0, 25.0])
    assert extrude.signed_distance(p_far_z) > 10.0


def test_revolve_model():
    """Verify RevolveModel generates valid watertight solids of revolution."""
    # Rectangle profile offset from revolution axis (torus-like ring)
    # Profile in X in [10, 15], Y in [0, 8]
    profile = Sketch2D.from_points([
        (10.0, 0.0), (15.0, 0.0), (15.0, 8.0), (10.0, 8.0)
    ])
    rev = RevolveModel(sketch=profile, angle_deg=360.0, axis=(0, 1, 0), segments=32)
    assert rev.vertex_count > 0
    assert rev.face_count > 0

    mesh = trimesh.Trimesh(vertices=rev.vertices, faces=rev.faces)
    assert mesh.is_watertight
    # Pappus's centroid theorem: Volume = Area * 2 * pi * R_centroid
    # Area = 5 * 8 = 40, R_centroid = 12.5 -> Volume = 40 * 2 * pi * 12.5 = 1000 * pi ~ 3141.59
    assert math.isclose(mesh.volume, 1000.0 * math.pi, rel_tol=0.05)


def test_sweep_model():
    """Verify SweepModel generates tubular / swept 3D geometry along a 3D path."""
    circle_profile = Sketch2D.circle(radius=3.0, segments=16)
    path = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 20.0],
        [10.0, 0.0, 30.0],
        [20.0, 0.0, 30.0],
    ]
    sweep = SweepModel(sketch=circle_profile, path=path)
    assert sweep.vertex_count > 0
    assert sweep.face_count > 0

    mesh = trimesh.Trimesh(vertices=sweep.vertices, faces=sweep.faces)
    assert mesh.volume > 0.0


def test_loft_model():
    """Verify LoftModel lofts smooth transitions across multiple cross-sections."""
    bottom = Sketch2D.circle(radius=10.0, segments=24)
    middle = Sketch2D.circle(radius=6.0, segments=24)
    top = Sketch2D.regular_polygon(sides=6, radius=12.0)

    loft = LoftModel(sections=[bottom, middle, top], heights=[0.0, 15.0, 30.0])
    assert loft.vertex_count > 0
    assert loft.face_count > 0

    mesh = trimesh.Trimesh(vertices=loft.vertices, faces=loft.faces)
    assert mesh.volume > 0.0


# ============================================================================
# 4. Transform Modifiers: Linear, Circular, Mirror, Align
# ============================================================================

def test_linear_pattern():
    """Verify linear_pattern replicates geometry with specified step vectors."""
    base = BoxModel(dx=10.0, dy=10.0, dz=10.0, origin_mode="center")
    pattern = linear_pattern(base, direction=(1, 0, 0), count=4, spacing=20.0)
    assert len(pattern) == 4
    for i, inst in enumerate(pattern):
        expected_x = i * 20.0
        assert math.isclose(inst.position[0], expected_x, abs_tol=1e-4)


def test_circular_pattern():
    """Verify circular_pattern distributes objects evenly around an axis."""
    pin = CylinderModel(radius=2.0, height=10.0)
    ring = circular_pattern(pin, count=6, radius=25.0, axis=(0, 0, 1), start_angle_deg=0.0)
    assert len(ring) == 6
    for i, inst in enumerate(ring):
        angle = math.radians(i * 60.0)
        expected_x = 25.0 * math.cos(angle)
        expected_y = 25.0 * math.sin(angle)
        assert math.isclose(inst.position[0], expected_x, abs_tol=1e-4)
        assert math.isclose(inst.position[1], expected_y, abs_tol=1e-4)


def test_mirror_object_winding_order():
    """Verify mirror_object reflects vertices and reverses face winding to preserve outward normals."""
    wedge = WedgeModel(dx=10.0, dy=10.0, dz=10.0, origin_mode="center")
    mirrored = mirror_object(wedge, plane="YZ")  # Reflects X axis

    mesh_orig = trimesh.Trimesh(vertices=wedge.vertices, faces=wedge.faces)
    mesh_mirrored = trimesh.Trimesh(vertices=mirrored.vertices, faces=mirrored.faces)

    assert mesh_mirrored.is_watertight
    assert math.isclose(mesh_mirrored.volume, mesh_orig.volume, rel_tol=1e-3)


def test_align_objects():
    """Verify align_objects contact alignment (min, max, center, flush)."""
    target = BoxModel(length=100.0, width=100.0, height=20.0, origin_mode="ground")
    source = BoxModel(length=20.0, width=20.0, height=10.0, origin_mode="ground")

    # Align source center on X and Y, and place flush on top of target in Z (min of source = max of target)
    align_objects(source, target, align_x="center", align_y="center", align_z="flush_max")

    assert math.isclose(source.position[0], 0.0, abs_tol=1e-4)
    assert math.isclose(source.position[1], 0.0, abs_tol=1e-4)
    assert math.isclose(source.position[2], 20.0, abs_tol=1e-4)  # on top of Z=20


# ============================================================================
# 5. Exact 3D Booleans via manifold3d & Operator Overloads
# ============================================================================

def test_manifold_exact_mesh_booleans():
    """Verify manifold3d exact boolean difference (cut), union, and intersection with SDF queries."""
    block = BoxModel(dx=40.0, dy=40.0, dz=10.0, origin_mode="center")
    drill = CylinderModel(radius=5.0, height=20.0, origin_mode="center")

    # Operator cut: block - drill
    result_part = block - drill
    assert isinstance(result_part, CADPart)
    assert result_part.vertex_count > 0
    assert result_part.face_count > 0
    assert result_part.base_object is not None

    mesh = trimesh.Trimesh(vertices=result_part.vertices, faces=result_part.faces)
    assert mesh.is_watertight

    # Expected volume = Block (40*40*10 = 16000) - Hole (pi * 5^2 * 10 = 250*pi ~ 785.4) ~ 15214.6
    expected_vol = (40.0 * 40.0 * 10.0) - (math.pi * 25.0 * 10.0)
    assert math.isclose(mesh.volume, expected_vol, rel_tol=0.02)

    # Verify Signed Distance Function on manifold3d boolean result
    # Point at center of drilled hole: inside hole => outside solid CADPart => distance > 0
    p_hole = np.array([0.0, 0.0, 0.0])
    assert result_part.signed_distance(p_hole) > 0.0

    # Point in the remaining solid block (e.g. x=15): inside solid CADPart => distance < 0
    p_solid = np.array([15.0, 0.0, 0.0])
    assert result_part.signed_distance(p_solid) < 0.0

    # Point far outside the block => distance > 0
    p_out = np.array([50.0, 0.0, 0.0])
    assert result_part.signed_distance(p_out) > 25.0

    # SDF Gradient check
    grad = result_part.signed_distance_gradient(p_out)
    assert math.isclose(np.linalg.norm(grad), 1.0, abs_tol=0.05)


def test_manifold_union_and_intersect():
    """Verify operator + (union) and & (intersect) geometry and SDF evaluation."""
    b1 = BoxModel(dx=20.0, dy=20.0, dz=20.0, origin_mode="center")
    b2 = BoxModel(dx=20.0, dy=20.0, dz=20.0, origin_mode="center")
    b2.position = (10.0, 0.0, 0.0)

    # Union: two overlapping boxes of size 20x20x20 overlapping by 10 in X
    # Total volume = 20*20*20 + 20*20*20 - 10*20*20 = 8000 + 8000 - 4000 = 12000
    union_part = b1 + b2
    assert union_part.base_object is not None
    mesh_u = trimesh.Trimesh(vertices=union_part.vertices, faces=union_part.faces)
    assert mesh_u.is_watertight
    assert math.isclose(mesh_u.volume, 12000.0, rel_tol=0.02)

    # Union SDF checks: point in b1, in b2, in overlap, and outside
    assert union_part.signed_distance(np.array([-5.0, 0.0, 0.0])) < 0.0
    assert union_part.signed_distance(np.array([15.0, 0.0, 0.0])) < 0.0
    assert union_part.signed_distance(np.array([5.0, 0.0, 0.0])) < 0.0
    assert union_part.signed_distance(np.array([30.0, 0.0, 0.0])) > 0.0

    # Intersection: volume of overlapping region = 10*20*20 = 4000
    inter_part = b1 & b2
    assert inter_part.base_object is not None
    mesh_i = trimesh.Trimesh(vertices=inter_part.vertices, faces=inter_part.faces)
    assert mesh_i.is_watertight
    assert math.isclose(mesh_i.volume, 4000.0, rel_tol=0.02)

    # Intersect SDF checks: point only in overlap is inside (< 0)
    assert inter_part.signed_distance(np.array([5.0, 0.0, 0.0])) < 0.0
    assert inter_part.signed_distance(np.array([-5.0, 0.0, 0.0])) > 0.0  # only in b1
    assert inter_part.signed_distance(np.array([15.0, 0.0, 0.0])) > 0.0  # only in b2


# ============================================================================
# 6. Parametric CADPart Feature Tree and Rebuild
# ============================================================================

def test_cadpart_feature_tree_rebuild():
    """Verify CADPart feature tree recording, parameter mutation, dynamic rebuild, and SDF update."""
    base_plate = BoxModel(dx=60.0, dy=40.0, dz=8.0, origin_mode="center")
    cutter = CylinderModel(radius=4.0, height=20.0, origin_mode="center")

    part = CADPart(name="ParametricPlate", base_object=base_plate)
    assert len(part.feature_tree.features) == 1  # BaseBodyFeature
    # Base part signed distance
    assert part.signed_distance(np.array([0.0, 0.0, 0.0])) < 0.0

    # Add CutFeature
    cut_feat = CutFeature(name="CenterHole", tool_mesh=cutter)
    part.add_feature(cut_feat)
    assert len(part.feature_tree.features) == 2
    assert part.base_object is not None

    # Verify mesh has hole
    m1 = trimesh.Trimesh(vertices=part.vertices, faces=part.faces)
    vol1 = m1.volume
    expected_vol1 = (60.0 * 40.0 * 8.0) - (math.pi * 16.0 * 8.0)
    assert math.isclose(vol1, expected_vol1, rel_tol=0.02)

    # SDF checks with hole radius = 4:
    # Center is inside hole => outside solid => > 0
    assert part.signed_distance(np.array([0.0, 0.0, 0.0])) > 0.0
    # Point at x=6 (beyond radius 4, within 30): inside solid => < 0
    p6 = np.array([6.0, 0.0, 0.0])
    assert part.signed_distance(p6) < 0.0

    # Mutate parameter: enlarge hole radius from 4 to 8
    part.set_feature_param(cut_feat.id, "radius", 8.0)
    part.rebuild()

    m2 = trimesh.Trimesh(vertices=part.vertices, faces=part.faces)
    vol2 = m2.volume
    expected_vol2 = (60.0 * 40.0 * 8.0) - (math.pi * 64.0 * 8.0)
    assert math.isclose(vol2, expected_vol2, rel_tol=0.02)
    assert vol2 < vol1

    # Now with radius = 8, point at x=6 is INSIDE the enlarged hole => distance > 0!
    assert part.signed_distance(p6) > 0.0


def test_cadpart_direct_sdf_group_and_object_group():
    """Verify CADPart can be initialized directly with an SDFGroup or ObjectGroup."""
    from cad.core.sdf.sdf import SDFGroup, DifferenceOp
    from cad.core.geometry.object import ObjectGroup

    b = BoxModel(dx=30.0, dy=30.0, dz=10.0, origin_mode="center")
    c = CylinderModel(radius=5.0, height=20.0, origin_mode="center")

    sdf_grp = SDFGroup(name="DirectSDF", objects=[b, c], op=DifferenceOp())
    part_sdf = CADPart(name="PartFromSDF", base_object=sdf_grp)
    assert part_sdf.base_object is not None
    assert part_sdf.cast_as(SDFGroup) is not None
    assert part_sdf.signed_distance(np.array([0.0, 0.0, 0.0])) > 0.0   # in hole
    assert part_sdf.signed_distance(np.array([10.0, 0.0, 0.0])) < 0.0  # in solid

    obj_grp = ObjectGroup(name="DirectObj", objects=[b, c])
    part_obj = CADPart(name="PartFromObj", base_object=obj_grp)
    assert part_obj.base_object is not None
    assert part_obj.cast_as(ObjectGroup) is not None
    assert part_obj.signed_distance(np.array([0.0, 0.0, 0.0])) < 0.0   # in union
    assert part_obj.signed_distance(np.array([50.0, 50.0, 50.0])) > 0.0
