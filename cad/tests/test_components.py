"""
Unit Tests for 3D Primitives (Box, Sphere, Cylinder, Capsule, Cone, Torus),
SDFMesher, SDFModel, SDFGroup (CSG Combiner Functors), ObjectGroup,
Flying Camera, and STL Helper.
"""

import os
import sys
import tempfile
import math
from pathlib import Path
import pytest
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS_ROOT = SCRIPT_DIR.parent
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from cad.core.geometry.enums import CSGOperation, OriginMode, SimplifierBackend
from cad.core.common.progress import ProgressManager, NullProgress
from cad.core.geometry.object import MeshObject
from cad.core.geometry.object_group import ObjectGroup, ObjectsGroup
from cad.core.sdf import (
    SDFModel,
    SDFObject,
    SDFGroup,
    SDFObjectsGroup,
    SDFOperation,
    SDFOps,
    UnionOp,
    IntersectionOp,
    DifferenceOp,
    SmoothUnionOp,
    SmoothIntersectionOp,
    SmoothDifferenceOp,
    BlendOp,
    AddOp,
    SubtractOp,
    XorOp,
    ChamferUnionOp,
    ChamferDifferenceOp,
    merge_to_sdf_group,
    extract_leaf_objects,
)
from cad.core.sdf.sdf_mesher import SDFMesher
from cad.core.primitives import (
    BoxModel,
    SphereModel,
    CylinderModel,
    CapsuleModel,
    ConeModel,
    TorusModel,
    PolylineModel,
    PolylineObject,
)
from cad.core.geometry.stl_helper import STLHelper
from cad.core.rendering.camera import FlyingCamera


def test_box_model_geometry_and_sdf():
    """Verify parametric box vertex, face generation, signed distance and gradient."""
    l, w, h = 40.0, 30.0, 20.0
    box = BoxModel(length=l, width=w, height=h, origin_mode="ground")
    
    assert box.vertex_count == 8, f"Expected 8 vertices, got {box.vertex_count}"
    assert box.face_count == 12, f"Expected 12 faces, got {box.face_count}"
    
    expected_vol = l * w * h  # 24,000 mm^3
    assert math.isclose(box.volume, expected_vol, rel_tol=1e-3)
    
    # SDF Tests: Center is (0, 0, 10)
    p_inside = np.array([0.0, 0.0, 10.0])
    p_surf = np.array([20.0, 0.0, 10.0])  # +X surface
    p_outside = np.array([30.0, 0.0, 10.0])
    
    assert box.signed_distance(p_inside) < 0.0
    assert math.isclose(box.signed_distance(p_surf), 0.0, abs_tol=1e-3)
    assert math.isclose(box.signed_distance(p_outside), 10.0, abs_tol=1e-3)
    
    # Gradient test (inherited default compute_numerical_gradient)
    grad_surf = box.signed_distance_gradient(p_surf)
    assert np.allclose(grad_surf, [1.0, 0.0, 0.0], atol=1e-2)
    
    # Batch test
    pts_batch = np.array([p_inside, p_surf, p_outside])
    dists = box.signed_distance(pts_batch)
    assert len(dists) == 3
    assert dists[0] < 0 and abs(dists[1]) < 1e-3 and dists[2] > 0
    
    print("[PASS] test_box_model_geometry_and_sdf passed.")


def test_sphere_model_geometry_and_sdf():
    """Verify parametric UV sphere generation, signed distance and gradient."""
    r = 20.0
    sphere = SphereModel(radius=r, rings=16, sectors=24, origin_mode="ground")
    assert sphere.vertex_count > 50
    assert sphere.face_count > 50
    
    # Center is (0, 0, 20)
    p_inside = np.array([0.0, 0.0, 20.0])
    p_surf = np.array([20.0, 0.0, 20.0])
    p_outside = np.array([35.0, 0.0, 20.0])
    
    assert math.isclose(sphere.signed_distance(p_inside), -r, abs_tol=1e-3)
    assert math.isclose(sphere.signed_distance(p_surf), 0.0, abs_tol=1e-3)
    assert math.isclose(sphere.signed_distance(p_outside), 15.0, abs_tol=1e-3)
    
    # Gradient test
    grad_surf = sphere.signed_distance_gradient(p_surf)
    assert np.allclose(grad_surf, [1.0, 0.0, 0.0], atol=1e-3)
    
    p_ang = np.array([10.0, 10.0, 30.0])
    grad_ang = sphere.signed_distance_gradient(p_ang)
    assert math.isclose(float(np.linalg.norm(grad_ang)), 1.0, abs_tol=1e-3)
    
    print("[PASS] test_sphere_model_geometry_and_sdf passed.")


def test_cylinder_model_geometry_and_sdf():
    """Verify parametric cylinder generation, signed distance and gradient."""
    r = 15.0
    h = 40.0
    cyl = CylinderModel(radius=r, height=h, segments=32, origin_mode="ground")
    
    p_inside = np.array([0.0, 0.0, 20.0])
    p_side = np.array([15.0, 0.0, 20.0])
    p_top = np.array([0.0, 0.0, 40.0])
    p_out = np.array([25.0, 0.0, 20.0])
    
    assert cyl.signed_distance(p_inside) < 0.0
    assert math.isclose(cyl.signed_distance(p_side), 0.0, abs_tol=1e-3)
    assert math.isclose(cyl.signed_distance(p_top), 0.0, abs_tol=1e-3)
    assert math.isclose(cyl.signed_distance(p_out), 10.0, abs_tol=1e-3)
    
    grad_side = cyl.signed_distance_gradient(p_side)
    assert np.allclose(grad_side, [1.0, 0.0, 0.0], atol=1e-2)
    
    print("[PASS] test_cylinder_model_geometry_and_sdf passed.")


def test_capsule_model_geometry_and_sdf():
    """Verify parametric capsule generation, signed distance and gradient."""
    r = 10.0
    h = 30.0
    capsule = CapsuleModel(radius=r, height=h, cap_rings=8, radial_segments=20, origin_mode="ground")
    
    p_inside = np.array([0.0, 0.0, 25.0])
    p_side = np.array([10.0, 0.0, 25.0])
    p_top_pole = np.array([0.0, 0.0, 50.0])
    p_out = np.array([0.0, 0.0, 60.0])
    
    assert capsule.signed_distance(p_inside) < 0.0
    assert math.isclose(capsule.signed_distance(p_side), 0.0, abs_tol=1e-3)
    assert math.isclose(capsule.signed_distance(p_top_pole), 0.0, abs_tol=1e-3)
    assert math.isclose(capsule.signed_distance(p_out), 10.0, abs_tol=1e-3)
    
    grad_top = capsule.signed_distance_gradient(p_top_pole)
    assert np.allclose(grad_top, [0.0, 0.0, 1.0], atol=1e-3)
    
    print("[PASS] test_capsule_model_geometry_and_sdf passed.")


def test_cone_model_geometry_and_sdf():
    """Verify cone signed distance and gradient."""
    r0 = 20.0
    h = 40.0
    cone = ConeModel(base_radius=r0, top_radius=0.0, height=h, segments=32, origin_mode="ground")
    
    p_inside = np.array([0.0, 0.0, 10.0])
    p_base_rim = np.array([20.0, 0.0, 0.0])
    p_tip = np.array([0.0, 0.0, 40.0])
    p_out = np.array([0.0, 0.0, 50.0])
    
    assert cone.signed_distance(p_inside) < 0.0
    assert math.isclose(cone.signed_distance(p_base_rim), 0.0, abs_tol=1e-3)
    assert math.isclose(cone.signed_distance(p_tip), 0.0, abs_tol=1e-3)
    assert math.isclose(cone.signed_distance(p_out), 10.0, abs_tol=1e-3)
    
    grad_tip = cone.signed_distance_gradient(np.array([0.0, 0.0, 45.0]))
    assert np.allclose(grad_tip, [0.0, 0.0, 1.0], atol=1e-2)
    
    print("[PASS] test_cone_model_geometry_and_sdf passed.")


def test_torus_model_geometry_and_sdf():
    """Verify torus signed distance and gradient."""
    R = 30.0
    r = 8.0
    torus = TorusModel(major_radius=R, tube_radius=r, radial_segments=24, tubular_segments=16, origin_mode="ground")
    
    p_tube_core = np.array([30.0, 0.0, 8.0])  # Inside core of tube -> dist = -8
    p_outer_rim = np.array([38.0, 0.0, 8.0])  # Surface -> dist = 0
    p_outside = np.array([48.0, 0.0, 8.0])    # Outside -> dist = +10
    
    assert math.isclose(torus.signed_distance(p_tube_core), -r, abs_tol=1e-3)
    assert math.isclose(torus.signed_distance(p_outer_rim), 0.0, abs_tol=1e-3)
    assert math.isclose(torus.signed_distance(p_outside), 10.0, abs_tol=1e-3)
    
    grad_outer = torus.signed_distance_gradient(p_outer_rim)
    assert np.allclose(grad_outer, [1.0, 0.0, 0.0], atol=1e-3)
    
    print("[PASS] test_torus_model_geometry_and_sdf passed.")


def test_polyline_model_geometry_and_sdf():
    """Verify parametric polyline core line signed distance, gradient, swept and SDF meshing."""
    # 1. Geometry & Distance to Core Line
    points = [
        [0.0, 0.0, 0.0],
        [20.0, 0.0, 0.0],
        [20.0, 20.0, 0.0],
        [20.0, 20.0, 20.0],
    ]
    r = 3.0
    poly = PolylineModel(
        points=points,
        radius=r,
        closed=False,
        capped="round",
        mesh_mode="sweep",
        origin_mode="raw",
    )

    assert poly.segment_count == 3
    assert math.isclose(poly.total_length, 60.0, rel_tol=1e-3)
    assert poly.vertex_count > 0
    assert poly.face_count > 0

    # Distance to core test
    p_node = np.array([20.0, 0.0, 0.0])
    p_seg = np.array([10.0, 0.0, 0.0])
    p_surf = np.array([10.0, 3.0, 0.0])      # Perpendicular +Y by radius
    p_out = np.array([10.0, 8.0, 0.0])       # Perpendicular +Y by radius + 5
    p_cap_out = np.array([20.0, 20.0, 27.0]) # Past end node along +Z by radius + 4

    assert math.isclose(poly.distance_to_core(p_node), 0.0, abs_tol=1e-5)
    assert math.isclose(poly.distance_to_core(p_seg), 0.0, abs_tol=1e-5)
    assert math.isclose(poly.distance_to_core(p_surf), r, abs_tol=1e-5)
    assert math.isclose(poly.distance_to_core(p_out), 8.0, abs_tol=1e-5)

    # Signed distance test: SDF = dist - radius
    assert math.isclose(poly.signed_distance(p_node), -r, abs_tol=1e-5)
    assert math.isclose(poly.signed_distance(p_seg), -r, abs_tol=1e-5)
    assert math.isclose(poly.signed_distance(p_surf), 0.0, abs_tol=1e-5)
    assert math.isclose(poly.signed_distance(p_out), 5.0, abs_tol=1e-5)
    assert math.isclose(poly.signed_distance(p_cap_out), 4.0, abs_tol=1e-5)

    # Batch distance query
    batch_dists = poly.signed_distance(np.array([p_node, p_surf, p_out]))
    assert len(batch_dists) == 3
    assert math.isclose(batch_dists[0], -r, abs_tol=1e-4)
    assert math.isclose(batch_dists[1], 0.0, abs_tol=1e-4)
    assert math.isclose(batch_dists[2], 5.0, abs_tol=1e-4)

    # Analytical gradient test (= unit outward normal)
    grad_surf = poly.signed_distance_gradient(p_surf)
    assert np.allclose(grad_surf, [0.0, 1.0, 0.0], atol=1e-3)

    grad_cap = poly.signed_distance_gradient(p_cap_out)
    assert np.allclose(grad_cap, [0.0, 0.0, 1.0], atol=1e-3)

    # 2. SDF Meshing Mode
    poly_sdf = PolylineModel(
        points=points,
        radius=r,
        closed=False,
        capped="round",
        mesh_mode="sdf",
        resolution=24,
        origin_mode="center",
    )
    assert poly_sdf.vertex_count > 100
    assert poly_sdf.face_count > 100
    assert len(poly_sdf.vertex_normals) == poly_sdf.vertex_count

    # 3. Closed Loop Topology
    poly_closed = PolylineModel(
        points=[[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]],
        radius=1.5,
        closed=True,
        mesh_mode="sweep",
    )
    assert poly_closed.segment_count == 4
    assert math.isclose(poly_closed.total_length, 40.0, rel_tol=1e-3)

    # 4. CSG Boolean operation with PolylineModel
    box = BoxModel(length=10.0, width=10.0, height=10.0, origin_mode="center")
    csg_merged = merge_to_sdf_group([poly_sdf, box], csg_op="union", grid_res=24)
    assert csg_merged.vertex_count > 0
    assert csg_merged.face_count > 0

    # 5. Flat End Caps (U-bend / spiral non-clipping test)
    poly_flat = PolylineModel(
        points=[[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]],
        radius=2.0,
        closed=False,
        capped="flat",
        mesh_mode="sdf",
        resolution=24,
        origin_mode="raw",
    )
    assert math.isclose(poly_flat.signed_distance([0, 0, 0]), 0.0, abs_tol=1e-4)
    assert math.isclose(poly_flat.signed_distance([0, 10, 0]), 0.0, abs_tol=1e-4)
    assert math.isclose(poly_flat.signed_distance([10, 10, 0]), -2.0, abs_tol=1e-4)
    assert math.isclose(poly_flat.signed_distance([-1.5, 0, 0]), 1.5, abs_tol=1e-4)
    assert poly_flat.vertex_count > 50 and poly_flat.face_count > 50

    print("[PASS] test_polyline_model_geometry_and_sdf passed.")


def test_sdf_mesher_and_sdf_model():
    """Verify SDFMesher Marching Cubes and SDFModel procedural callback object with caching."""
    def ellipsoid_sdf(p):
        p_arr = np.asarray(p, dtype=np.float32)
        rx, ry, rz = 15.0, 10.0, 8.0
        scaled = p_arr / np.array([rx, ry, rz], dtype=np.float32)
        norm_scaled = np.linalg.norm(scaled, axis=-1)
        min_r = min(rx, ry, rz)
        return (norm_scaled - 1.0) * min_r

    bbox = ((-20.0, -15.0, -12.0), (20.0, 15.0, 12.0))
    sdf_obj = SDFModel(sdf_func=ellipsoid_sdf, bounding_box=bbox, resolution=24, name="Ellipsoid")

    assert sdf_obj.vertex_count > 100
    assert sdf_obj.face_count > 100
    assert len(sdf_obj.vertex_normals) == sdf_obj.vertex_count
    assert len(sdf_obj.normals) == sdf_obj.face_count
    assert sdf_obj._mesh_cached is True

    # Check caching
    v_ref = sdf_obj.vertices
    assert np.allclose(sdf_obj.vertices, v_ref)

    # SDF Distance queries on the SDFModel
    assert sdf_obj.signed_distance([0.0, 0.0, 0.0]) < 0.0
    assert math.isclose(sdf_obj.signed_distance([15.0, 0.0, 0.0]), 0.0, abs_tol=1.0)
    assert sdf_obj.signed_distance([30.0, 0.0, 0.0]) > 0.0

    print("[PASS] test_sdf_mesher_and_sdf_model passed.")


def test_sdf_group_and_combiner_functors():
    """Verify SDFGroup container with Union, Difference, Intersection, SmoothUnion, ChamferUnion, and Blend functors."""
    box = BoxModel(length=30.0, width=30.0, height=30.0, origin_mode="center")
    sphere = SphereModel(radius=18.0, origin_mode="center")

    # 1. Smooth Union
    group = SDFGroup(name="CSG_Group", objects=[box, sphere], op=SDFOps.smooth_union(k=6.0), resolution=24)
    assert group.vertex_count > 100
    assert group.face_count > 100

    # 2. Difference (Box cut by Sphere)
    group.set_operation(SDFOps.DIFFERENCE)
    group.construct_mesh(resolution=24)
    assert group.vertex_count > 100

    # Center is inside sphere, so should be outside the cut box
    assert group.signed_distance([0.0, 0.0, 0.0]) > 0.0

    # 3. Intersection (Box INTERSECT Sphere)
    group.set_operation(SDFOps.INTERSECTION)
    group.construct_mesh(resolution=24)
    assert group.vertex_count > 100
    # Center is inside both, so distance < 0
    assert group.signed_distance([0.0, 0.0, 0.0]) < 0.0

    # 4. Chamfer Union
    group.set_operation(SDFOps.chamfer_union(r=4.0))
    group.construct_mesh(resolution=24)
    assert group.vertex_count > 100

    # 5. Blend / Morph
    group.set_operation(SDFOps.blend(factor=0.5))
    group.construct_mesh(resolution=24)
    assert group.vertex_count > 100

    # 6. STL Export of SDFGroup
    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = os.path.join(tmpdir, "csg_group.stl")
        success = STLHelper.save_model(stl_path, group, binary=True)
        assert success is True
        verts, faces = STLHelper.load_stl(stl_path)
        assert len(faces) == group.face_count

    print("[PASS] test_sdf_group_and_combiner_functors passed.")


def test_object_group_container():
    """Verify ObjectGroup / ObjectsGroup composite container, aggregations, transformations, and SDF min union."""
    box = BoxModel(length=20.0, width=20.0, height=20.0, origin_mode="ground")
    sphere = SphereModel(radius=10.0, rings=12, sectors=16, origin_mode="ground")
    sphere.translate(30.0, 0.0, 0.0)

    group = ObjectGroup(name="AssemblyGroup")
    group.add(box, sphere)

    assert len(group) == 2
    assert group.vertex_count == box.vertex_count + sphere.vertex_count
    assert group.face_count == box.face_count + sphere.face_count
    assert len(group.vertices) == group.vertex_count
    assert len(group.faces) == group.face_count
    assert np.max(group.faces) < group.vertex_count

    # Bounding box unification
    min_xyz, max_xyz, size_xyz = group.bounding_box
    assert math.isclose(min_xyz[0], -10.0, abs_tol=1e-2)
    assert math.isclose(max_xyz[0], 40.0, abs_tol=1e-2)
    assert math.isclose(size_xyz[0], 50.0, abs_tol=1e-2)

    # Surface area and volume sums
    assert math.isclose(group.surface_area, box.surface_area + sphere.surface_area, rel_tol=1e-3)
    assert math.isclose(group.volume, box.volume + sphere.volume, rel_tol=1e-3)

    # Signed distance union
    p_inside_box = np.array([0.0, 0.0, 10.0])
    p_inside_sphere = np.array([30.0, 0.0, 10.0])
    p_outside_all = np.array([15.0, 0.0, 10.0])

    assert group.signed_distance(p_inside_box) < 0.0
    assert group.signed_distance(p_inside_sphere) < 0.0
    assert group.signed_distance(p_outside_all) > 0.0

    # Hierarchical group-level spatial transformation propagation
    init_centroid = group.centroid.copy()
    group.position = [50.0, 0.0, 0.0]
    
    # Children preserve their local coordinates
    assert np.allclose(box.position, [0.0, 0.0, 0.0], atol=1e-2)
    assert np.allclose(sphere.position, [30.0, 0.0, 0.0], atol=1e-2)
    
    # World vertices, bounding box, centroid, and SDF are transformed via get_vertices() and inverse transform
    min_xyz, max_xyz, size_xyz = group.bounding_box
    bbox_center = (min_xyz + max_xyz) / 2.0
    assert np.allclose(bbox_center, [65.0, 0.0, 10.0], atol=1e-2)
    assert np.allclose(group.centroid, init_centroid + np.array([50.0, 0.0, 0.0]), atol=1e-2)
    assert group.signed_distance([50.0, 0.0, 10.0]) < 0.0
    assert group.signed_distance([80.0, 0.0, 10.0]) < 0.0
    assert group.signed_distance([0.0, 0.0, 10.0]) > 0.0

    # Hierarchical rotation
    group.rotate_z(90.0)
    # Box was at local [0, 0, 0] in group -> stays at world [50, 0, 0]
    # Sphere was at local [30, 0, 0], rotated 90 deg -> local [0, 30, 0] + group.pos [50, 0, 0] -> world [50, 30, 0]
    assert group.signed_distance([50.0, 0.0, 10.0]) < 0.0
    assert group.signed_distance([50.0, 30.0, 10.0]) < 0.0
    assert group.signed_distance([80.0, 0.0, 10.0]) > 0.0

    # Hierarchical scale
    group.scale_by(2.0)
    # Sphere was at local [0, 30, 0], scaled 2x -> local [0, 60, 0] + group.pos [50, 0, 0] -> world [50, 60, 0]
    assert group.signed_distance([50.0, 60.0, 20.0]) < 0.0

    print("[PASS] test_object_group_container passed.")


def test_stl_helper_all_primitives():
    """Verify binary and ASCII STL serialization with various primitives."""
    with tempfile.TemporaryDirectory() as tmpdir:
        primitives = [
            BoxModel(length=20, width=15, height=10),
            SphereModel(radius=12, rings=10, sectors=14),
            CylinderModel(radius=10, height=25, segments=16),
            CapsuleModel(radius=8, height=15, cap_rings=6, radial_segments=12),
            ConeModel(base_radius=12, top_radius=0, height=20, segments=16),
            TorusModel(major_radius=15, tube_radius=5, radial_segments=12, tubular_segments=8),
            PolylineModel(points=[[0, 0, 0], [10, 0, 0], [10, 10, 0]], radius=2.0, mesh_mode="sweep"),
        ]
        
        for p in primitives:
            stl_path = os.path.join(tmpdir, f"{p.name}.stl")
            success = STLHelper.save_model(stl_path, p, binary=True)
            assert success is True
            assert os.path.exists(stl_path)
            loaded_verts, loaded_faces = STLHelper.load_stl(stl_path)
            assert len(loaded_faces) == p.face_count

        print("[PASS] test_stl_helper_all_primitives passed.")


def test_flying_camera():
    """Verify flying camera transformations, flight movement, and projection."""
    cam = FlyingCamera(
        eye=np.array([100.0, -100.0, 50.0], dtype=np.float32),
        target=np.array([0.0, 0.0, 0.0], dtype=np.float32)
    )
    
    fwd = cam.forward
    right = cam.right
    up = cam.up
    assert math.isclose(float(np.linalg.norm(fwd)), 1.0, rel_tol=1e-4)
    assert math.isclose(float(np.linalg.norm(right)), 1.0, rel_tol=1e-4)
    assert math.isclose(float(np.linalg.norm(up)), 1.0, rel_tol=1e-4)
    
    pts = np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]], dtype=np.float32)
    screen_pts, depths, valid = cam.project_points(pts, view_width=800, view_height=600)
    assert len(screen_pts) == 2
    assert np.all(valid)
    
def test_text_object_sdf_and_mesh():
    """Verify TextObject 2D EDT to 3D extruded SDF, mesh generation, parameter updates, and STL export."""
    from cad.core.primitives.text import TextObject

    text_model = TextObject(
        text="3D",
        font_size=20.0,
        depth=5.0,
        bevel_radius=0.0,
        origin_mode="ground",
        resolution=24
    )

    assert text_model.vertex_count > 50
    assert text_model.face_count > 50
    assert text_model._mesh_cached is True

    # Check 3D signed distance
    # Center of glyph body is inside
    p_center = np.array([0.0, 0.0, 2.5])
    p_far_outside = np.array([100.0, 100.0, 100.0])
    assert text_model.signed_distance(p_far_outside) > 50.0

    # Gradient computation
    grad = text_model.signed_distance_gradient(p_far_outside)
    assert math.isclose(float(np.linalg.norm(grad)), 1.0, rel_tol=1e-2)

    # Dynamic parameter update
    text_model.update_parameters(text="OFFICE", font_size=25.0, depth=8.0, resolution=24)
    assert text_model.vertex_count > 100
    assert text_model.face_count > 100

    # Dynamic anisotropic resolution scaling:
    # 1. Scaling along X when text gets longer
    text_model.update_parameters(text="3D", font_size=20.0, depth=5.0, resolution=24)
    nx_short, ny_short, nz_short = text_model.effective_resolution
    text_model.update_parameters(text="CAD 3D PRINTING", font_size=20.0, depth=5.0, resolution=24)
    nx_long, ny_long, nz_long = text_model.effective_resolution
    assert nx_long > nx_short * 2, f"Expected Nx to scale with text length: {nx_long} vs {nx_short}"
    assert abs(ny_long - ny_short) <= 2, f"Ny should remain consistent for single line: {ny_long} vs {ny_short}"

    # 2. Scaling along Y when text has multiple lines
    text_model.update_parameters(text="CAD\n3D\nPRINT", font_size=20.0, depth=5.0, resolution=24)
    nx_multi, ny_multi, nz_multi = text_model.effective_resolution
    assert ny_multi > ny_short * 2, f"Expected Ny to scale with multiline text: {ny_multi} vs {ny_short}"

    # 3. Explicit tuple resolution backwards-compatibility
    text_model.update_parameters(text="TEST", resolution=(48, 36, 12))
    assert text_model.effective_resolution == (48, 36, 12)

    # STL roundtrip serialization
    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = os.path.join(tmpdir, "text_3d.stl")
        success = STLHelper.save_model(stl_path, text_model, binary=True)
        assert success is True
        verts, faces = STLHelper.load_stl(stl_path)
        assert len(faces) == text_model.face_count

    print("[PASS] test_text_object_sdf_and_mesh passed.")


def test_anisotropic_vector_resolution():
    """Verify SDFMesher with 3D integer vector resolution (nx, ny, nz)."""
    # Create simple box SDF
    box = BoxModel(length=40.0, width=40.0, height=10.0, origin_mode="center")
    
    # Mesh with high XY and low Z: (32, 32, 6)
    mesher = SDFMesher(default_resolution=(32, 32, 6))
    verts, faces, v_norm, f_norm = mesher.mesh(
        sdf_func=box.signed_distance,
        bounding_box=box.bounding_box,
        resolution=(32, 32, 6),
        gradient_func=box.signed_distance_gradient
    )

    assert len(verts) > 50
    assert len(faces) > 50
    assert len(v_norm) == len(verts)
    assert len(f_norm) == len(faces)

    # Verify resolution normalization helper
    from cad.core.sdf.sdf_mesher import normalize_resolution
    assert normalize_resolution(24) == (24, 24, 24)
    assert normalize_resolution((40, 40, 8)) == (40, 40, 8)
    assert normalize_resolution([50, 30, 10]) == (50, 30, 10)

    print("[PASS] test_anisotropic_vector_resolution passed.")


def test_spatial_transformations():
    """Verify position, quaternion, Euler angles, 3x3 rotation matrix, scale, and transform matrix."""
    from cad.core.geometry.transform import (
        quat_to_matrix,
        matrix_to_quat,
        euler_to_matrix,
        matrix_to_euler,
        axis_angle_to_matrix,
        compose_transform_matrix,
    )

    box = BoxModel(length=20.0, width=10.0, height=10.0, origin_mode="center")
    
    # 1. Translation
    box.position = [10.0, 20.0, 30.0]
    assert np.allclose(box.position, [10.0, 20.0, 30.0])
    assert np.allclose(box.centroid, [10.0, 20.0, 30.0])

    # 2. Scale
    box.scale = [2.0, 3.0, 4.0]
    assert np.allclose(box.scale, [2.0, 3.0, 4.0])
    min_xyz, max_xyz, size_xyz = box.bounding_box
    assert np.allclose(size_xyz, [40.0, 30.0, 40.0])

    # 3. Rotation (Euler)
    box.reset_transform()
    box.rotate_z(90.0)
    assert np.allclose(box.euler_angles[2], 90.0, atol=1e-3)
    # Box 20x10 rotated 90 deg around Z becomes 10x20 in X/Y
    _, _, size_rot = box.bounding_box
    assert np.allclose(size_rot, [10.0, 20.0, 10.0], atol=1e-3)

    # 4. Rotation (Quaternion)
    box.reset_transform()
    # 90 deg around Z quaternion: [cos(45), 0, 0, sin(45)] = [0.7071, 0, 0, 0.7071]
    q_z90 = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]
    box.quaternion = q_z90
    _, _, size_q = box.bounding_box
    assert np.allclose(size_q, [10.0, 20.0, 10.0], atol=1e-3)

    # 5. Transform Matrix roundtrip
    M = compose_transform_matrix(position=[5, 10, 15], rotation=[0, 0, 45], scale=[2, 2, 2])
    box.transform_matrix = M
    assert np.allclose(box.position, [5, 10, 15], atol=1e-3)
    assert np.allclose(box.scale, [2, 2, 2], atol=1e-3)

    # 6. Axis-angle and quaternion conversions
    R_axis = axis_angle_to_matrix([1, 0, 0], 90.0)
    q_axis = matrix_to_quat(R_axis)
    R_rec = quat_to_matrix(q_axis)
    assert np.allclose(R_axis, R_rec, atol=1e-5)

    print("[PASS] test_spatial_transformations passed.")


def test_merge_to_sdf_group_and_csg_operation():
    """Verify CSGOperation enum coercion, leaf extraction, and merge_to_sdf_group functionality."""
    # 1. CSGOperation enum tests
    assert CSGOperation.from_value("union") == CSGOperation.UNION
    assert CSGOperation.from_value("smooth_union") == CSGOperation.SMOOTH_UNION
    assert CSGOperation.from_value(CSGOperation.DIFFERENCE) == CSGOperation.DIFFERENCE
    assert CSGOperation.from_value("Chamfer Union") == CSGOperation.CHAMFER_UNION
    assert CSGOperation.from_value("unknown", default=CSGOperation.UNION) == CSGOperation.UNION

    # 2. Extract leaf objects with world transforms
    box = BoxModel(length=20.0, width=20.0, height=20.0, origin_mode="center")
    sphere = SphereModel(radius=12.0, origin_mode="center")
    sphere.position = [15.0, 0.0, 0.0]

    parent_group = ObjectGroup(name="Assembly")
    sub_group = ObjectGroup(name="SubAssembly")
    sub_group.add(sphere)
    sub_group.position = [10.0, 0.0, 0.0]
    parent_group.add(box, sub_group)

    leaves = extract_leaf_objects(parent_group)
    assert len(leaves) == 2
    # The sphere's compound world position should be [10 + 15, 0, 0] = [25, 0, 0]
    sphere_leaf = [l for l in leaves if isinstance(l, SphereModel)][0]
    assert np.allclose(sphere_leaf.position, [25.0, 0.0, 0.0], atol=1e-3)

    # 3. Merge with default Union and voxel_size in mm
    merged_union = merge_to_sdf_group(
        parent_group,
        op=CSGOperation.UNION,
        voxel_size=2.0,
        origin_mode=OriginMode.GROUND,
        simplify=True,
    )
    assert isinstance(merged_union, MeshObject)
    assert merged_union.vertex_count > 50
    assert merged_union.face_count > 50
    # Ground origin check: min Z should be close to 0.0
    min_xyz, max_xyz, size_xyz = merged_union.bounding_box
    assert math.isclose(min_xyz[2], 0.0, abs_tol=2.0)

    # 4. Merge with Difference and smooth union
    merged_diff = merge_to_sdf_group(
        parent_group,
        op="difference",  # String coercion
        voxel_size=2.5,
        simplify=False,
    )
    assert isinstance(merged_diff, MeshObject)
    assert merged_diff.face_count > 50

    merged_smooth = merge_to_sdf_group(
        parent_group,
        op=CSGOperation.SMOOTH_UNION,
        k=4.0,
        voxel_size=2.5,
        simplify=True,
    )
    assert isinstance(merged_smooth, MeshObject)
    assert merged_smooth.face_count > 50

    print("[PASS] test_merge_to_sdf_group_and_csg_operation passed.")


def test_chunked_sdf_mesher():
    """Verify Chunked Domain Decomposition, narrow-band culling, and seamless seam welding in SDFMesher."""
    def sphere_sdf(p):
        p_arr = np.asarray(p, dtype=np.float32)
        return np.linalg.norm(p_arr, axis=-1) - 12.0

    bbox = (np.array([-20.0, -20.0, -20.0]), np.array([20.0, 20.0, 20.0]), np.array([40.0, 40.0, 40.0]))
    mesher = SDFMesher(default_resolution=(48, 48, 48))

    # 1. Dense meshing
    d_verts, d_faces, d_vnorms, d_fnorms = mesher.mesh(
        sdf_func=sphere_sdf,
        bounding_box=bbox,
        resolution=(48, 48, 48),
        chunk_size=None,
    )
    assert len(d_verts) > 100
    assert len(d_faces) > 100

    # 2. Chunked meshing with small chunk size (16 voxels)
    c_verts, c_faces, c_vnorms, c_fnorms = mesher.mesh(
        sdf_func=sphere_sdf,
        bounding_box=bbox,
        resolution=(48, 48, 48),
        chunk_size=16,
        verbose=True,
    )
    assert len(c_verts) > 100
    assert len(c_faces) > 100

    # Vertex count and face count should be identical to dense
    assert len(c_faces) == len(d_faces), f"Faces mismatch: chunked {len(c_faces)} vs dense {len(d_faces)}"
    assert len(c_verts) == len(d_verts), f"Verts mismatch: chunked {len(c_verts)} vs dense {len(d_verts)}"

    # 3. Verify 2-manifold watertightness (0 boundary holes, 0 non-manifold edges)
    edges = np.vstack([
        c_faces[:, [0, 1]],
        c_faces[:, [1, 2]],
        c_faces[:, [2, 0]]
    ])
    sorted_edges = np.sort(edges, axis=1)
    edge_keys = sorted_edges[:, 0].astype(np.int64) * 1_000_000_000 + sorted_edges[:, 1].astype(np.int64)
    _, counts = np.unique(edge_keys, return_counts=True)
    holes = int(np.sum(counts == 1))
    non_manifold = int(np.sum(counts > 2))
    assert holes == 0, f"Chunked mesh has {holes} boundary holes!"
    assert non_manifold == 0, f"Chunked mesh has {non_manifold} non-manifold edges!"

    # 4. Verify merge_to_sdf_group with chunk_size
    box = BoxModel(length=20.0, width=20.0, height=20.0, origin_mode="center")
    merged = merge_to_sdf_group(
        model=box,
        op=CSGOperation.UNION,
        voxel_size=1.0,
        chunk_size=16,
        simplify=False,
    )
    assert isinstance(merged, MeshObject)
    assert merged.face_count > 50

    print("[PASS] test_chunked_sdf_mesher passed.")


def test_progress_manager():
    """Verify ProgressManager lifecycle, stages, callback events, and integration."""
    events = []

    def on_progress(cur, tot, stage, msg):
        events.append((cur, tot, stage, msg))

    # 1. Basic progress with callback
    with ProgressManager(description="Test Pipeline", total=10, enabled=True, use_rich=False, callback=on_progress) as pm:
        assert ProgressManager.get_current() is pm
        pm.update(advance=2, message="Step 1")
        pm.set_stage("Phase 2", total=5)
        pm.update(completed=3, message="Midway")
        pm.finish_task(message="Done phase 2")

    assert len(events) >= 2
    assert ProgressManager.get_current() is None

    # 2. NullProgress
    null_pm = NullProgress()
    null_pm.update(advance=10)
    for item in null_pm.track([1, 2, 3]):
        pass
    null_pm.close()

    # 3. Mesher with ProgressManager
    box = BoxModel(length=20.0, width=20.0, height=20.0, origin_mode="center")
    mesher = SDFMesher(default_resolution=(24, 24, 24))
    with ProgressManager(description="Meshing Test", enabled=True, use_rich=False) as pm:
        verts, faces, _, _ = mesher.mesh(sdf_func=box.signed_distance, progress=pm)
        assert len(verts) > 50

    print("[PASS] test_progress_manager passed.")


def test_opengl_and_preview_renderer():
    """Verify OpenGLOffscreenRenderer hardware Z-buffering and PreviewRenderer integration."""
    import dearpygui.dearpygui as dpg
    from cad.core.rendering.gl_preview import OpenGLOffscreenRenderer, HAS_OPENGL
    from cad.core.rendering.preview import PreviewRenderer
    from cad.core.rendering.camera import FlyingCamera
    from cad.core.primitives import BoxModel, CylinderModel
    from cad.core.geometry.object_group import ObjectGroup

    assert HAS_OPENGL is True, "PyOpenGL and glfw should be available"

    cam = FlyingCamera()
    box = BoxModel(length=10.0, width=10.0, height=10.0)
    cyl = CylinderModel(radius=5.0, height=12.0)
    group = ObjectGroup("TestComposite", [box, cyl])

    # 1. Direct OpenGLOffscreenRenderer tests
    try:
        gl_ren = OpenGLOffscreenRenderer(width=320, height=240)
    except RuntimeError as e:
        if "Failed to create offscreen GLFW dummy window" in str(e):
            pytest.skip(f"Host environment has no OpenGL WGL/GLX driver support: {e}")
        raise
    assert gl_ren.width == 320
    assert gl_ren.height == 240

    for mode in ["Shaded + Wireframe", "Shaded", "Wireframe"]:
        pixels = gl_ren.render(cam, group, render_mode=mode)
        assert isinstance(pixels, np.ndarray)
        assert pixels.dtype == np.float32
        assert len(pixels) == 320 * 240 * 4

    gl_ren.resize(400, 300)
    assert gl_ren.width == 400
    assert gl_ren.height == 300
    pixels_resized = gl_ren.render(cam, box)
    assert len(pixels_resized) == 400 * 300 * 4

    gl_ren.cleanup()
    assert gl_ren.window is None

    # 2. PreviewRenderer mode switching with DPG context
    dpg.create_context()
    try:
        renderer = PreviewRenderer(width=300, height=200)
        if renderer.gl_renderer is not None:
            assert renderer.use_opengl is True

            renderer.set_use_opengl(False)
            assert renderer.use_opengl is False

            renderer.set_use_opengl(True)
            assert renderer.use_opengl is True
        else:
            assert renderer.use_opengl is False

        renderer.cleanup()
    finally:
        dpg.destroy_context()
    print("[PASS] test_opengl_and_preview_renderer passed.")


if __name__ == "__main__":
    test_box_model_geometry_and_sdf()
    test_sphere_model_geometry_and_sdf()
    test_cylinder_model_geometry_and_sdf()
    test_capsule_model_geometry_and_sdf()
    test_cone_model_geometry_and_sdf()
    test_torus_model_geometry_and_sdf()
    test_polyline_model_geometry_and_sdf()
    test_text_object_sdf_and_mesh()
    test_anisotropic_vector_resolution()
    test_spatial_transformations()
    test_sdf_mesher_and_sdf_model()
    test_sdf_group_and_combiner_functors()
    test_object_group_container()
    test_merge_to_sdf_group_and_csg_operation()
    test_chunked_sdf_mesher()
    test_progress_manager()
    test_stl_helper_all_primitives()
    test_flying_camera()
    test_opengl_and_preview_renderer()
    print("\nAll unit tests passed successfully!")
