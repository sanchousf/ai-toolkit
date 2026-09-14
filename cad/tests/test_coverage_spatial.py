"""
Comprehensive Coverage Tests for Spatial Math, SDF Functors & Meshing, Raycasting, Transforms, and STL IO.
Covers:
  - core.sdf.sdf (SDFOperation subclasses, SDFOps, SDFModel, SDFGroup, extract_leaf_objects, merge_to_sdf_group)
  - core.sdf.sdf_mesher (normalize_resolution, SDFMesher dense, chunked, numerical gradient, fallback MC)
  - core.spatial.raycast (ray_triangles_intersection, ray_aabb_intersection, collect_leaf_mesh_objects, raycast_scene_geometry, raycast_camera_plane)
  - core.geometry.transform (quat_to_matrix, matrix_to_quat, euler_to_matrix, matrix_to_euler, axis_angle_to_matrix, compose_transform_matrix, combine_transforms, local_to_world, world_to_local, transform_normals, normalize_vector)
  - core.geometry.stl_helper (compute_normals, save_stl binary/ascii, save_model, load_stl binary/ascii, error handling)
  - core.geometry.enums (OriginMode, SimplifierBackend, DecimateMethod, CSGOperation)
  - core.geometry.object (Transform properties, CADPart, CADAssembly, ObjectGroup SDF gradients)
"""

from __future__ import annotations
import sys
import math
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.geometry.enums import OriginMode, SimplifierBackend, DecimateMethod, CSGOperation
from core.geometry.transform import (
    normalize_vector,
    quat_to_matrix,
    matrix_to_quat,
    euler_to_matrix,
    matrix_to_euler,
    axis_angle_to_matrix,
    compose_transform_matrix,
    combine_transforms,
    local_to_world,
    world_to_local,
    transform_normals,
)
from core.geometry.stl_helper import STLHelper
from core.geometry.object import MeshObject, ObjectGroup, CADPart, CADAssembly
from core.spatial.raycast import (
    ray_triangles_intersection,
    ray_aabb_intersection,
    collect_leaf_mesh_objects,
    raycast_scene_geometry,
    raycast_camera_plane,
)
from core.sdf.sdf_mesher import SDFMesher, normalize_resolution
from core.sdf.sdf import (
    SDFOperation,
    UnionOp,
    IntersectionOp,
    DifferenceOp,
    SmoothUnionOp,
    SmoothIntersectionOp,
    SmoothDifferenceOp,
    AddOp,
    SubtractOp,
    BlendOp,
    XorOp,
    ChamferUnionOp,
    ChamferDifferenceOp,
    ChamferIntersectionOp,
    SDFOps,
    SDFModel,
    SDFGroup,
    extract_leaf_objects,
    merge_to_sdf_group,
)


# ==============================================================================
# 1. Tests for Enums
# ==============================================================================

class TestEnums:
    def test_origin_mode(self):
        assert OriginMode.from_value(OriginMode.GROUND) == OriginMode.GROUND
        assert OriginMode.from_value("ground") == OriginMode.GROUND
        assert OriginMode.from_value("center") == OriginMode.CENTER
        assert OriginMode.from_value("raw") == OriginMode.RAW
        assert OriginMode.from_value("none") == OriginMode.RAW
        assert OriginMode.from_value("identity") == OriginMode.RAW
        assert OriginMode.from_value("invalid_xyz", default=OriginMode.CENTER) == OriginMode.CENTER
        assert OriginMode.from_value("invalid_xyz") == OriginMode.GROUND
        assert str(OriginMode.GROUND) == "ground"

    def test_simplifier_backend(self):
        assert SimplifierBackend.from_value(SimplifierBackend.PYVISTA) == SimplifierBackend.PYVISTA
        assert SimplifierBackend.from_value("pyvista") == SimplifierBackend.PYVISTA
        assert SimplifierBackend.from_value("custom") == SimplifierBackend.CUSTOM
        assert SimplifierBackend.from_value("auto") == SimplifierBackend.AUTO
        assert SimplifierBackend.from_value("unknown", default=SimplifierBackend.CUSTOM) == SimplifierBackend.CUSTOM
        assert SimplifierBackend.from_value("unknown") == SimplifierBackend.PYVISTA
        assert str(SimplifierBackend.CUSTOM) == "custom"

    def test_decimate_method(self):
        assert DecimateMethod.from_value(DecimateMethod.DECIMATE_PRO) == DecimateMethod.DECIMATE_PRO
        assert DecimateMethod.from_value("pro") == DecimateMethod.DECIMATE_PRO
        assert DecimateMethod.from_value("quadric") == DecimateMethod.DECIMATE
        assert DecimateMethod.from_value("decimate") == DecimateMethod.DECIMATE
        assert DecimateMethod.from_value("clean") == DecimateMethod.CLEAN
        assert DecimateMethod.from_value("unknown", default=DecimateMethod.CLEAN) == DecimateMethod.CLEAN
        assert DecimateMethod.from_value("unknown") == DecimateMethod.DECIMATE_PRO
        assert str(DecimateMethod.CLEAN) == "clean"

    def test_csg_operation(self):
        assert CSGOperation.from_value(CSGOperation.UNION) == CSGOperation.UNION
        assert CSGOperation.from_value("smooth_union") == CSGOperation.SMOOTH_UNION
        assert CSGOperation.from_value("smin") == CSGOperation.SMOOTH_UNION
        assert CSGOperation.from_value("smooth_inter") == CSGOperation.SMOOTH_INTERSECTION
        assert CSGOperation.from_value("smax") == CSGOperation.SMOOTH_INTERSECTION
        assert CSGOperation.from_value("smooth_diff") == CSGOperation.SMOOTH_DIFFERENCE
        assert CSGOperation.from_value("ssub") == CSGOperation.SMOOTH_DIFFERENCE
        assert CSGOperation.from_value("chamfer_union") == CSGOperation.CHAMFER_UNION
        assert CSGOperation.from_value("chamfer_diff") == CSGOperation.CHAMFER_DIFFERENCE
        assert CSGOperation.from_value("chamfer_inter") == CSGOperation.CHAMFER_INTERSECTION
        assert CSGOperation.from_value("cut") == CSGOperation.DIFFERENCE
        assert CSGOperation.from_value("inter") == CSGOperation.INTERSECTION
        assert CSGOperation.from_value("bool") == CSGOperation.UNION
        assert CSGOperation.from_value("blend") == CSGOperation.BLEND
        assert CSGOperation.from_value("morph") == CSGOperation.BLEND
        assert CSGOperation.from_value("xor") == CSGOperation.XOR
        assert CSGOperation.from_value("add") == CSGOperation.ADD
        assert CSGOperation.from_value("unknown", default=CSGOperation.SUBTRACT) == CSGOperation.SUBTRACT
        assert CSGOperation.from_value("unknown") == CSGOperation.UNION
        assert str(CSGOperation.UNION) == "union"


# ==============================================================================
# 2. Tests for Transforms & Spatial Math
# ==============================================================================

class TestTransformMath:
    def test_normalize_vector(self):
        v = np.array([3.0, 4.0, 0.0])
        normed = normalize_vector(v)
        assert np.isclose(np.linalg.norm(normed), 1.0)
        assert np.isclose(normed[0], 0.6)

        # Zero vector handling
        zero_v = np.array([0.0, 0.0, 0.0])
        normed_zero = normalize_vector(zero_v)
        assert np.allclose(normed_zero, 0.0)

    def test_quat_to_matrix(self):
        # Zero norm
        m_ident = quat_to_matrix([0.0, 0.0, 0.0, 0.0])
        assert np.allclose(m_ident, np.eye(3))

        # Identity quat
        m_id = quat_to_matrix([1.0, 0.0, 0.0, 0.0])
        assert np.allclose(m_id, np.eye(3))

        # 90 deg around Z: w=cos(45)=0.7071, z=sin(45)=0.7071
        q_z90 = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]
        R = quat_to_matrix(q_z90)
        p = np.array([1.0, 0.0, 0.0])
        rotated = R @ p
        assert np.allclose(rotated, [0.0, 1.0, 0.0], atol=1e-5)

    def test_matrix_to_quat_all_branches(self):
        # Branch 1: trace > 0 (identity or small rotation)
        R_ident = np.eye(3, dtype=np.float32)
        q1 = matrix_to_quat(R_ident)
        assert np.allclose(q1, [1.0, 0.0, 0.0, 0.0], atol=1e-5)

        # Branch 2: r[0,0] > r[1,1] and r[0,0] > r[2,2] (180 deg around X: diag(1, -1, -1))
        R_x180 = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        q2 = matrix_to_quat(R_x180)
        assert np.isclose(abs(q2[1]), 1.0, atol=1e-5)  # x should be ~1

        # Branch 3: r[1,1] > r[2,2] (180 deg around Y: diag(-1, 1, -1))
        R_y180 = np.diag([-1.0, 1.0, -1.0]).astype(np.float32)
        q3 = matrix_to_quat(R_y180)
        assert np.isclose(abs(q3[2]), 1.0, atol=1e-5)  # y should be ~1

        # Branch 4: else (180 deg around Z: diag(-1, -1, 1))
        R_z180 = np.diag([-1.0, -1.0, 1.0]).astype(np.float32)
        q4 = matrix_to_quat(R_z180)
        assert np.isclose(abs(q4[3]), 1.0, atol=1e-5)  # z should be ~1

        # Zero matrix fallback
        R_zero = np.zeros((3, 3), dtype=np.float32)
        q_zero = matrix_to_quat(R_zero)
        assert len(q_zero) == 4
        assert np.isclose(np.linalg.norm(q_zero), 1.0)

    def test_euler_to_matrix_and_matrix_to_euler(self):
        R = euler_to_matrix(30.0, 45.0, 60.0, degrees=True)
        angles = matrix_to_euler(R, degrees=True)
        assert np.allclose(angles, [30.0, 45.0, 60.0], atol=1e-4)

        # In radians
        R_rad = euler_to_matrix(0.5, 0.2, 0.8, degrees=False)
        angles_rad = matrix_to_euler(R_rad, degrees=False)
        assert np.allclose(angles_rad, [0.5, 0.2, 0.8], atol=1e-4)

        # Gimbal lock singularity (Pitch = +90 degrees -> sy ~ 0)
        R_gimbal = euler_to_matrix(20.0, 90.0, 0.0, degrees=True)
        angles_gimbal = matrix_to_euler(R_gimbal, degrees=True)
        assert np.isclose(angles_gimbal[1], 90.0, atol=1e-4)

    def test_axis_angle_to_matrix(self):
        # 0 angle
        R0 = axis_angle_to_matrix([0.0, 0.0, 1.0], 0.0)
        assert np.allclose(R0, np.eye(3))

        # 0 norm axis
        R_zero = axis_angle_to_matrix([0.0, 0.0, 0.0], 45.0)
        assert np.allclose(R_zero, np.eye(3))

        # 90 deg around X
        Rx = axis_angle_to_matrix([1.0, 0.0, 0.0], 90.0)
        v = np.array([0.0, 1.0, 0.0])
        assert np.allclose(Rx @ v, [0.0, 0.0, 1.0], atol=1e-5)

    def test_compose_transform_matrix(self):
        # None rotation, float scale
        M1 = compose_transform_matrix(position=(1.0, 2.0, 3.0), rotation=None, scale=2.0)
        assert np.allclose(M1[:3, 3], [1.0, 2.0, 3.0])
        assert np.allclose(M1[0, 0], 2.0)

        # 3x3 rotation, sequence scale
        R = np.eye(3, dtype=np.float32)
        M2 = compose_transform_matrix(position=(0.0, 0.0, 0.0), rotation=R, scale=(1.0, 2.0, 3.0))
        assert M2[1, 1] == 2.0
        assert M2[2, 2] == 3.0

        # Quaternion rotation (4,)
        M3 = compose_transform_matrix(position=(0.0, 0.0, 0.0), rotation=(1.0, 0.0, 0.0, 0.0))
        assert np.allclose(M3[:3, :3], np.eye(3))

        # Euler angles rotation (3,)
        M4 = compose_transform_matrix(position=(0.0, 0.0, 0.0), rotation=(0.0, 90.0, 0.0))
        assert M4.shape == (4, 4)

        # Invalid rotation shape fallback
        M5 = compose_transform_matrix(position=(0.0, 0.0, 0.0), rotation=[1.0, 2.0])
        assert np.allclose(M5[:3, :3], np.eye(3))

    def test_combine_transforms(self):
        local = compose_transform_matrix(position=(1.0, 0.0, 0.0))
        # None parent
        assert np.allclose(combine_transforms(None, local), local)
        # Identity parent
        assert np.allclose(combine_transforms(np.eye(4), local), local)
        # Non-identity parent
        parent = compose_transform_matrix(position=(0.0, 2.0, 0.0))
        comb = combine_transforms(parent, local)
        assert np.allclose(comb[:3, 3], [1.0, 2.0, 0.0])

    def test_local_to_world_and_world_to_local(self):
        # Empty array
        assert len(local_to_world([], np.eye(4))) == 0
        assert len(world_to_local([], np.eye(4))) == 0

        # Identity
        p = np.array([5.0, 6.0, 7.0])
        assert np.allclose(local_to_world(p, np.eye(4)), p)
        assert np.allclose(world_to_local(p, np.eye(4)), p)

        # Single point with translation
        M = compose_transform_matrix(position=(10.0, 20.0, 30.0), scale=2.0)
        p_world = local_to_world(p, M)
        assert np.allclose(p_world, [20.0, 32.0, 44.0])

        p_back = world_to_local(p_world, M)
        assert np.allclose(p_back, p, atol=1e-5)

        # Array of points
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        pts_w = local_to_world(pts, M)
        assert pts_w.shape == (2, 3)
        pts_loc = world_to_local(pts_w, M)
        assert np.allclose(pts_loc, pts, atol=1e-5)

        # Singular matrix in world_to_local
        M_singular = np.zeros((4, 4), dtype=np.float32)
        res_sing = world_to_local(p, M_singular)
        assert res_sing.shape == (3,)

    def test_transform_normals(self):
        # Empty normals
        assert len(transform_normals([], np.eye(4))) == 0

        # Identity
        n = np.array([0.0, 0.0, 1.0])
        assert np.allclose(transform_normals(n, np.eye(4)), n)

        # Rotation 90 deg around Z
        R = euler_to_matrix(0.0, 0.0, 90.0, degrees=True)
        M = compose_transform_matrix(rotation=R, scale=(1.0, 2.0, 1.0))
        n_x = np.array([1.0, 0.0, 0.0])
        n_rot = transform_normals(n_x, M)
        assert np.isclose(np.linalg.norm(n_rot), 1.0)

        # Array of normals
        normals = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        trans_arr = transform_normals(normals, M)
        assert trans_arr.shape == (2, 3)

        # Singular matrix in transform_normals
        M_sing = np.zeros((4, 4), dtype=np.float32)
        res_sing = transform_normals(n, M_sing)
        assert res_sing.shape == (3,)


# ==============================================================================
# 3. Tests for STLHelper
# ==============================================================================

class TestSTLHelper:
    def test_compute_normals(self):
        verts = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0], # Degenerate triangle vertices
        ], dtype=np.float32)
        faces = np.array([
            [0, 1, 2],
            [0, 0, 0], # Degenerate face
        ], dtype=np.int32)
        norms = STLHelper.compute_normals(verts, faces)
        assert norms.shape == (2, 3)
        assert np.allclose(norms[0], [0.0, 0.0, 1.0])
        assert np.allclose(norms[1], [0.0, 0.0, 0.0])

    def test_save_and_load_stl_binary_and_ascii(self):
        verts = np.array([
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [10.0, 10.0, 0.0],
        ], dtype=np.float32)
        faces = np.array([
            [0, 1, 2],
            [1, 3, 2],
        ], dtype=np.int32)

        with tempfile.TemporaryDirectory() as tmpdir:
            bin_path = Path(tmpdir) / "test_bin.stl"
            asc_path = Path(tmpdir) / "test_asc.stl"

            # Test empty mesh error
            with pytest.raises(ValueError, match="Cannot save an empty mesh"):
                STLHelper.save_stl(bin_path, verts, np.empty((0, 3), dtype=np.int32))

            # Test binary save & load
            assert STLHelper.save_stl(bin_path, verts, faces, solid_name="TestBin", binary=True)
            loaded_verts_b, loaded_faces_b = STLHelper.load_stl(bin_path)
            assert len(loaded_verts_b) == 4
            assert len(loaded_faces_b) == 2

            # Test save_model convenience
            model = MeshObject(name="ModelSTL", vertices=verts, faces=faces)
            model_path = Path(tmpdir) / "test_model.stl"
            assert STLHelper.save_model(model_path, model, binary=True)
            assert model_path.exists()

            # Test ASCII save & load
            assert STLHelper.save_stl(asc_path, verts, faces, solid_name="TestAsc", binary=False)
            loaded_verts_a, loaded_faces_a = STLHelper.load_stl(asc_path)
            assert len(loaded_verts_a) == 4
            assert len(loaded_faces_a) == 2

            # Test file not found error
            with pytest.raises(FileNotFoundError):
                STLHelper.load_stl(Path(tmpdir) / "nonexistent.stl")

            # Test file too small error (<84 bytes)
            small_path = Path(tmpdir) / "small.stl"
            small_path.write_bytes(b"too small")
            with pytest.raises(ValueError, match="too small"):
                STLHelper.load_stl(small_path)

            # Test corrupt ASCII STL error
            corrupt_path = Path(tmpdir) / "corrupt_asc.stl"
            corrupt_path.write_bytes(b"solid Corrupt\nvertex 1 2 3\nendsolid\n" + b" " * 80)
            with pytest.raises(ValueError, match="Invalid or corrupted ASCII STL"):
                STLHelper.load_stl(corrupt_path)


# ==============================================================================
# 4. Tests for Spatial Raycasting
# ==============================================================================

class TestRaycast:
    def test_ray_triangles_intersection(self):
        # Empty triangles
        hit_empty = ray_triangles_intersection(
            np.zeros(3), np.array([0.0, 0.0, 1.0]),
            np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3))
        )
        assert len(hit_empty) == 0

        v0 = np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 5.0], [0.0, 0.0, -5.0]])
        v1 = np.array([[10.0, 0.0, 5.0], [10.0, 0.0, 5.0], [10.0, 0.0, -5.0]])
        v2 = np.array([[0.0, 10.0, 5.0], [0.0, 10.0, 5.0], [0.0, 10.0, -5.0]])

        ray_orig = np.array([1.0, 1.0, 0.0], dtype=np.float32)
        ray_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        hits = ray_triangles_intersection(ray_orig, ray_dir, v0, v1, v2)
        assert len(hits) == 3
        # Triangle 0 is hit at distance t = 5.0
        assert np.isclose(hits[0], 5.0, atol=1e-4)
        # Triangle 2 is behind ray origin (t = -5.0), so it should be inf
        assert np.isinf(hits[2])

        # Parallel ray (ray along X)
        ray_parallel = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        hits_par = ray_triangles_intersection(ray_orig, ray_parallel, v0, v1, v2)
        assert np.all(np.isinf(hits_par))

    def test_ray_aabb_intersection(self):
        min_xyz = np.array([-5.0, -5.0, 10.0], dtype=np.float32)
        max_xyz = np.array([5.0, 5.0, 20.0], dtype=np.float32)

        # Hit ray pointing along +Z
        ray_orig = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        ray_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        assert ray_aabb_intersection(ray_orig, ray_dir, min_xyz, max_xyz)

        # Miss ray pointing along -Z
        ray_dir_miss = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        assert not ray_aabb_intersection(ray_orig, ray_dir_miss, min_xyz, max_xyz)

    def test_collect_leaf_mesh_objects(self):
        assert collect_leaf_mesh_objects(None) == []

        # MeshObject with vertices
        m1 = MeshObject(
            name="M1",
            vertices=np.array([[0,0,0],[1,0,0],[0,1,0]], dtype=np.float32),
            faces=np.array([[0,1,2]], dtype=np.int32)
        )
        m2 = MeshObject(
            name="M2",
            vertices=np.array([[0,0,0],[1,0,0],[0,1,0]], dtype=np.float32),
            faces=np.array([[0,1,2]], dtype=np.int32)
        )
        group = ObjectGroup(name="Grp", objects=[m1, m2])
        leaves = collect_leaf_mesh_objects(group)
        assert len(leaves) == 2
        assert leaves[0][0].name == "M1"
        assert leaves[1][0].name == "M2"

    def test_raycast_scene_geometry(self):
        assert raycast_scene_geometry(np.zeros(3), np.array([0,0,1]), None) is None

        # Empty group
        grp_empty = ObjectGroup("Empty")
        assert raycast_scene_geometry(np.zeros(3), np.array([0,0,1]), grp_empty) is None

        # Object in front of ray
        obj = MeshObject(
            name="Target",
            vertices=np.array([[-5,-5,10],[5,-5,10],[0,5,10]], dtype=np.float32),
            faces=np.array([[0,1,2]], dtype=np.int32)
        )
        hit = raycast_scene_geometry(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), obj)
        assert hit is not None
        dist, pt, hit_obj = hit
        assert np.isclose(dist, 10.0, atol=1e-3)
        assert np.allclose(pt, [0.0, 0.0, 10.0], atol=1e-3)
        assert hit_obj.name == "Target"

        # Ray missing object
        miss = raycast_scene_geometry(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), obj)
        assert miss is None

    def test_raycast_camera_plane(self):
        cam = MagicMock()
        cam.eye = np.array([0.0, 0.0, -10.0], dtype=np.float32)
        cam.forward = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        cam.target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        cam.near_clip = 1.0

        ray_orig = np.array([2.0, 3.0, -10.0], dtype=np.float32)
        ray_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        # Ref point None -> passes through target (Z=0)
        pt = raycast_camera_plane(ray_orig, ray_dir, cam, ref_point=None)
        assert np.allclose(pt, [2.0, 3.0, 0.0], atol=1e-4)

        # Ref point provided (Z=5.0)
        pt_ref = raycast_camera_plane(ray_orig, ray_dir, cam, ref_point=np.array([0.0, 0.0, 5.0]))
        assert np.allclose(pt_ref, [2.0, 3.0, 5.0], atol=1e-4)

        # Plane behind camera (Z = -20.0) -> shifted forward to near_clip + min_offset
        pt_behind = raycast_camera_plane(ray_orig, ray_dir, cam, ref_point=np.array([0.0, 0.0, -20.0]))
        assert pt_behind[2] > cam.eye[2]

        # Perpendicular ray to forward (denom == 0)
        ray_perp = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        pt_perp = raycast_camera_plane(ray_orig, ray_perp, cam, ref_point=np.array([5.0, 5.0, 5.0]))
        assert np.allclose(pt_perp, [5.0, 5.0, 5.0])

        # Zero length forward fallback
        cam.forward = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        pt_zero_fwd = raycast_camera_plane(ray_orig, ray_dir, cam)
        assert pt_zero_fwd.shape == (3,)

    def test_raycast_edge_cases(self):
        # Camera anchor is None
        cam = MagicMock()
        cam.eye = np.array([0.0, 0.0, -10.0], dtype=np.float32)
        cam.forward = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        cam.target = None
        cam.anchor = None
        cam.near_clip = 1.0

        pt = raycast_camera_plane(np.zeros(3), np.array([0.0, 0.0, 1.0]), cam, ref_point=None)
        assert pt.shape == (3,)

        # Object with 0 vertices / 0 faces skipped in raycast_scene_geometry
        dummy = MeshObject("DummyEmpty")
        dummy._mesh_cached = True
        dummy._vertices = np.empty((0, 3), dtype=np.float32)
        dummy._faces = np.empty((0, 3), dtype=np.int32)
        grp = ObjectGroup("DummyGrp", objects=[dummy])
        hit = raycast_scene_geometry(np.zeros(3), np.array([0.0, 0.0, 1.0]), grp)
        assert hit is None


# ==============================================================================
# 5. Tests for SDF Operations & SDFOps Factory
# ==============================================================================

class TestSDFOperations:
    def test_union_op(self):
        op = UnionOp()
        assert op([]) == float("inf")
        assert op([3.0, 1.5, 4.0]) == 1.5
        arr1 = np.array([2.0, 5.0])
        arr2 = np.array([3.0, 1.0])
        assert np.allclose(op([arr1, arr2]), [2.0, 1.0])

    def test_intersection_op(self):
        op = IntersectionOp()
        assert op([]) == float("-inf")
        assert op([3.0, 1.5, 4.0]) == 4.0
        arr1 = np.array([2.0, 5.0])
        arr2 = np.array([3.0, 1.0])
        assert np.allclose(op([arr1, arr2]), [3.0, 5.0])

    def test_difference_op(self):
        op = DifferenceOp()
        assert op([]) == float("inf")
        assert op([5.0]) == 5.0
        # d = max(d0, -d1)
        assert op([5.0, 2.0]) == 5.0
        assert op([1.0, -3.0]) == 3.0
        arr1 = np.array([1.0, 2.0])
        arr2 = np.array([-4.0, 3.0])
        assert np.allclose(op([arr1, arr2]), [4.0, 2.0])

    def test_smooth_union_op(self):
        op = SmoothUnionOp(k=2.0)
        assert op([]) == float("inf")
        res_scalar = op([1.0, 2.0])
        assert res_scalar < 1.0  # Smooth min is always <= min(d0, d1)
        arr1 = np.array([1.0, 2.0])
        arr2 = np.array([1.5, 1.0])
        res_arr = op([arr1, arr2])
        assert res_arr.shape == (2,)

    def test_smooth_intersection_op(self):
        op = SmoothIntersectionOp(k=2.0)
        assert op([]) == float("-inf")
        res_scalar = op([1.0, 2.0])
        assert res_scalar > 2.0  # Smooth max is always >= max(d0, d1)
        arr1 = np.array([1.0, 2.0])
        arr2 = np.array([1.5, 1.0])
        res_arr = op([arr1, arr2])
        assert res_arr.shape == (2,)

    def test_smooth_difference_op(self):
        op = SmoothDifferenceOp(k=2.0)
        assert op([]) == float("inf")
        assert op([5.0]) == 5.0
        res_scalar = op([2.0, -2.0])
        assert isinstance(res_scalar, (float, np.floating, np.ndarray))

    def test_add_op_and_subtract_op(self):
        add = AddOp()
        assert add([]) == 0.0
        assert add([1.0, 2.0, 3.0]) == 6.0

        sub = SubtractOp()
        assert sub([]) == 0.0
        assert sub([10.0, 2.0, 3.0]) == 5.0

    def test_blend_op(self):
        blend = BlendOp(factor=0.25)
        assert blend([]) == float("inf")
        assert blend([10.0]) == 10.0
        # d0 * 0.75 + d1 * 0.25
        assert np.isclose(blend([0.0, 10.0]), 2.5)

    def test_xor_op(self):
        xor = XorOp()
        assert xor([]) == float("inf")
        assert xor([5.0]) == 5.0
        # max(min(d0, d1), -max(d0, d1))
        res = xor([2.0, -3.0])
        assert np.isclose(res, max(min(2.0, -3.0), -max(2.0, -3.0)))
        arr1 = np.array([1.0, -2.0])
        arr2 = np.array([2.0, 3.0])
        assert xor([arr1, arr2]).shape == (2,)

    def test_chamfer_ops(self):
        cu = ChamferUnionOp(r=2.0)
        assert cu([]) == float("inf")
        res_cu = cu([1.0, 1.0])
        assert isinstance(res_cu, (float, np.floating, np.ndarray))

        cd = ChamferDifferenceOp(r=2.0)
        assert cd([]) == float("inf")
        assert cd([5.0]) == 5.0
        res_cd = cd([1.0, -1.0])
        assert isinstance(res_cd, (float, np.floating, np.ndarray))

        ci = ChamferIntersectionOp(r=2.0)
        assert ci([]) == float("-inf")
        res_ci = ci([1.0, 1.0])
        assert isinstance(res_ci, (float, np.floating, np.ndarray))

    def test_sdfops_registry(self):
        ops = [
            "union", "min", "intersection", "max", "difference", "subtraction", "subtract",
            "smooth_union", "smin", "smooth_intersection", "smax", "smooth_difference", "ssub",
            "add", "blend", "morph", "xor", "chamfer_union", "chamfer_difference", "chamfer_intersection",
            "nonexistent_fallback"
        ]
        for name in ops:
            functor = SDFOps.from_name(name, k=3.0, r=3.0, factor=0.5)
            assert callable(functor)

        assert callable(SDFOps.from_name(CSGOperation.UNION))
        assert isinstance(SDFOps.union(), UnionOp)
        assert isinstance(SDFOps.intersection(), IntersectionOp)
        assert isinstance(SDFOps.difference(), DifferenceOp)
        assert isinstance(SDFOps.smooth_union(2.0), SmoothUnionOp)
        assert isinstance(SDFOps.smooth_intersection(2.0), SmoothIntersectionOp)
        assert isinstance(SDFOps.smooth_difference(2.0), SmoothDifferenceOp)
        assert isinstance(SDFOps.blend(0.5), BlendOp)
        assert isinstance(SDFOps.chamfer_union(2.0), ChamferUnionOp)
        assert isinstance(SDFOps.chamfer_difference(2.0), ChamferDifferenceOp)
        assert isinstance(SDFOps.chamfer_intersection(2.0), ChamferIntersectionOp)


# ==============================================================================
# 6. Tests for SDFMesher (Dense, Chunked, Fallback)
# ==============================================================================

class TestSDFMesher:
    def test_normalize_resolution(self):
        assert normalize_resolution(None, (32, 32, 32)) == (32, 32, 32)
        assert normalize_resolution(16) == (16, 16, 16)
        assert normalize_resolution((10, 20, 30)) == (10, 20, 30)
        assert normalize_resolution([24]) == (24, 24, 24)
        assert normalize_resolution([12, 14], default=(32, 32, 40)) == (12, 14, 40)
        assert normalize_resolution("invalid", (8, 8, 8)) == (8, 8, 8)

    def test_dense_mesher_sphere(self):
        # Sphere SDF: length(p) - r
        def sphere_sdf(p):
            return np.linalg.norm(p, axis=-1) - 10.0

        mesher = SDFMesher(default_resolution=16)
        bbox = (np.array([-15,-15,-15], dtype=np.float32), np.array([15,15,15], dtype=np.float32), np.array([30,30,30], dtype=np.float32))
        verts, faces, v_norms, f_norms = mesher.mesh(
            sdf_func=sphere_sdf,
            bounding_box=bbox,
            resolution=16
        )
        assert len(verts) > 0
        assert len(faces) > 0
        assert len(v_norms) == len(verts)
        assert len(f_norms) == len(faces)

    def test_dense_mesher_empty_isosurface(self):
        # Always positive -> no surface
        def positive_sdf(p):
            return np.full(len(p) if p.ndim > 1 else 1, 100.0, dtype=np.float32)

        mesher = SDFMesher(default_resolution=8)
        verts, faces, _, _ = mesher.mesh(sdf_func=positive_sdf, resolution=8)
        assert len(verts) == 0
        assert len(faces) == 0

    def test_chunked_mesher(self):
        def box_sdf(p):
            q = np.abs(p) - np.array([5.0, 5.0, 5.0])
            return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.maximum(q[..., 0], np.maximum(q[..., 1], q[..., 2])), 0.0)

        mesher = SDFMesher(default_resolution=16, chunk_size=(8, 8, 8))
        bbox = (np.array([-10,-10,-10], dtype=np.float32), np.array([10,10,10], dtype=np.float32), np.array([20,20,20], dtype=np.float32))

        # Test single-worker chunk mesher
        verts1, faces1, _, _ = mesher.mesh(sdf_func=box_sdf, bounding_box=bbox, resolution=16, chunk_size=8, workers=1)
        assert len(verts1) > 0
        assert len(faces1) > 0

        # Test multi-worker chunk mesher
        verts2, faces2, _, _ = mesher.mesh(sdf_func=box_sdf, bounding_box=bbox, resolution=16, chunk_size=8, workers=2)
        assert len(verts2) > 0
        assert len(faces2) > 0

    def test_fallback_marching_cubes_and_numerical_gradient(self):
        mesher = SDFMesher(default_resolution=8)

        # Numerical gradient test
        def dist_func(p):
            return p[..., 0] ** 2 + p[..., 1] ** 2 + p[..., 2] ** 2 - 25.0

        pts = np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0]], dtype=np.float32)
        grads = mesher._compute_numerical_gradient(dist_func, pts)
        assert np.allclose(grads[0], [1.0, 0.0, 0.0], atol=1e-3)
        assert np.allclose(grads[1], [0.0, 1.0, 0.0], atol=1e-3)

        # Empty pts
        assert len(mesher._compute_numerical_gradient(dist_func, np.empty((0, 3)))) == 0

        # Fallback Marching Cubes test
        vol = np.ones((4, 4, 4), dtype=np.float32)
        vol[1:3, 1:3, 1:3] = -1.0 # Negative inside, 1.0 outside
        fb_verts, fb_faces = mesher._fallback_marching_cubes(
            vol, min_p=np.array([0.0, 0.0, 0.0]), spacing=(1.0, 1.0, 1.0), level=0.0
        )
        assert len(fb_verts) > 0
        assert len(fb_faces) > 0


# ==============================================================================
# 7. Tests for SDFModel, SDFGroup, and Merging
# ==============================================================================

class TestSDFModelAndGroup:
    def test_sdf_model_basic_and_ground_mode(self):
        def sphere_sdf(p):
            return np.linalg.norm(p, axis=-1) - 5.0

        model = SDFModel(
            sdf_func=sphere_sdf,
            bounding_box=((-8, -8, -8), (8, 8, 8)),
            resolution=12,
            name="SDFSphere",
            origin_mode=OriginMode.CENTER,
            simplify=False,
        )
        assert model.vertex_count > 0
        assert model.face_count > 0
        assert model.signed_distance_local(np.array([0.0, 0.0, 0.0])) < 0.0
        grad = model.signed_distance_gradient_local(np.array([5.0, 0.0, 0.0]))
        assert np.isclose(np.linalg.norm(grad), 1.0)

        # Change origin mode to GROUND
        model.origin_mode = OriginMode.GROUND
        assert model.origin_mode == OriginMode.GROUND
        assert np.isclose(np.min(model.vertices[:, 2]), 0.0, atol=1e-3)
        assert model.signed_distance_local(np.array([0.0, 0.0, 5.0])) < 1.0

    def test_sdf_group_combinations(self):
        from core.primitives.primitives import SphereModel

        s1 = SphereModel(radius=8.0, rings=8, sectors=8)
        s2 = SphereModel(radius=8.0, rings=8, sectors=8)
        s2.translate(6.0, 0.0, 0.0)

        group = SDFGroup(
            name="TestGroup",
            objects=[s1, s2],
            op=CSGOperation.SMOOTH_UNION,
            resolution=12,
            origin_mode=OriginMode.CENTER,
            k=3.0,
            simplify=False,
        )
        assert group.vertex_count > 0
        assert group.face_count > 0
        assert group.bounding_box[2][0] > 10.0 # X span is elongated
        assert group.centroid.shape == (3,)
        assert group.surface_area > 0.0
        assert group.volume > 0.0
        assert len(group.face_colors) == group.face_count

        # Test signed distance world query
        d_center = group.signed_distance(np.array([0.0, 0.0, 0.0]))
        assert d_center < 0.0

        # Test gradient evaluation
        grad_single = group.signed_distance_gradient_local(np.array([12.0, 0.0, 0.0]))
        assert grad_single.shape == (3,)
        grad_batch = group.signed_distance_gradient_local(np.array([[12.0, 0.0, 0.0], [0.0, 12.0, 0.0]]))
        assert grad_batch.shape == (2, 3)

        # Update parameters
        group.update_parameters(resolution=10, op="difference", simplify=False)
        assert group.mesh_resolution == 10

        # Export to MeshObject
        mesh_obj = group.to_mesh_object("ExportedMesh")
        assert isinstance(mesh_obj, MeshObject)
        assert mesh_obj.name == "ExportedMesh"
        assert len(mesh_obj.vertices) == group.vertex_count

    def test_extract_leaf_objects_and_merge_to_sdf_group(self):
        from core.primitives.primitives import SphereModel, BoxModel

        b = BoxModel(length=10.0, width=10.0, height=10.0)
        s = SphereModel(radius=6.0, rings=8, sectors=8)
        s.translate(0.0, 0.0, 5.0)
        parent_grp = ObjectGroup("Assembly", objects=[b, s])

        leaves = extract_leaf_objects(parent_grp)
        assert len(leaves) == 2

        # Merge to single SDFGroup
        merged = merge_to_sdf_group(
            parent_grp,
            op=CSGOperation.UNION,
            voxel_size=2.0,
            origin_mode=OriginMode.GROUND,
            simplify=False,
            verbose=True,
        )
        assert isinstance(merged, SDFGroup)
        assert merged.vertex_count > 0
        assert merged.face_count > 0
        assert np.isclose(np.min(merged.vertices[:, 2]), 0.0, atol=1e-3)


# ==============================================================================
# 8. Tests for CADPart, CADAssembly & Object Properties
# ==============================================================================

class TestCADPartAndAssembly:
    def test_object_properties_and_transforms(self):
        obj = MeshObject(
            name="TestProp",
            vertices=np.array([[0,0,0],[2,0,0],[0,2,0]], dtype=np.float32),
            faces=np.array([[0,1,2]], dtype=np.int32)
        )
        # user_data and object_type
        obj.user_data = {"meta": 123}
        assert obj.user_data["meta"] == 123
        obj.object_type = "CustomPart"
        assert obj.object_type == "CustomPart"

        # Position
        obj.position = 5.0 # Scalar sets [5, 5, 5]
        assert np.allclose(obj.position, [5.0, 5.0, 5.0])
        obj.set_position(1.0, 2.0, 3.0)
        assert np.allclose(obj.position, [1.0, 2.0, 3.0])

        # Rotation setters
        obj.rotate_x(90.0)
        obj.rotate_y(45.0)
        obj.rotate_z(30.0)
        obj.rotate_axis_angle([0, 1, 0], 15.0)
        obj.rotate_quaternion([1.0, 0.0, 0.0, 0.0])
        assert obj.rotation.shape == (3, 3)

        # Quaternion & Euler properties
        q = obj.quaternion
        assert len(q) == 4
        obj.rotation_quaternion = [1.0, 0.0, 0.0, 0.0]
        assert np.allclose(obj.rotation, np.eye(3))

        obj.euler_angles = [0.0, 90.0, 0.0]
        assert np.isclose(obj.euler_angles[1], 90.0, atol=1e-4)

        # Scale setters
        obj.set_scale(2.0)
        assert np.allclose(obj.scale, [2.0, 2.0, 2.0])
        obj.scale_by(1.5, 2.0, 0.5)
        assert np.allclose(obj.scale, [3.0, 4.0, 1.0])

        # Invalid rotation setter exception
        with pytest.raises(ValueError):
            obj.rotation = [1.0, 2.0]

    def test_cad_part_lifecycle(self):
        base = MeshObject(
            name="BoxBase",
            vertices=np.array([[0,0,0],[10,0,0],[10,10,0],[0,10,0],[0,0,10],[10,0,10],[10,10,10],[0,10,10]], dtype=np.float32),
            faces=np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,5,1],[0,4,5],[2,6,7],[2,7,3],[0,7,4],[0,3,7],[1,5,6],[1,6,2]], dtype=np.int32)
        )
        part = CADPart(name="MechanicalPart", base_mesh=base, material="Aluminum")
        assert part.material == "Aluminum"
        assert part.base_mesh is not None
        assert len(part.feature_tree) >= 1

        # Parametric Hole
        part.add_hole(size="M3", hole_type="clearance", depth=5.0, position=(5.0, 5.0, 10.0))
        assert len(part.feature_tree) >= 2

        # Parametric Shell
        part.shell(thickness=1.0)
        assert len(part.feature_tree) >= 3

        # Parameter modification & rebuild
        assert part.set_feature_param("InwardShell", "thickness", 1.5, rebuild=True)

        # CADAssembly
        asm = CADAssembly("MainAssembly", objects=[part])
        assert len(asm.children) == 1

    def test_sdf_extended_coverage(self):
        # 1. Custom gradient func in SDFModel
        def my_sdf(p):
            return np.linalg.norm(p, axis=-1) - 4.0

        def my_grad(p):
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)

        m = SDFModel(
            sdf_func=my_sdf,
            bounding_box=((-5, -5, -5), (5, 5, 5)),
            gradient_func=my_grad,
            resolution=10,
            simplify=True,
        )
        assert np.allclose(m.signed_distance_gradient_local(np.array([1.0, 0.0, 0.0])), [0.0, 1.0, 0.0])

        # 2. Empty SDFGroup signed distance & mesh construction
        empty_grp = SDFGroup("EmptyGroup")
        assert np.isinf(empty_grp.signed_distance_local(np.array([0.0, 0.0, 0.0])))
        assert len(empty_grp.face_colors) == 0
        empty_grp.construct_mesh()
        assert empty_grp.vertex_count == 0
        assert empty_grp.bounding_box[0][0] == 0.0

        # 3. Ground mode child transform and z ground offset
        from core.primitives.primitives import SphereModel
        s1 = SphereModel(radius=5.0, rings=8, sectors=8, origin_mode=OriginMode.GROUND)
        grp_ground = SDFGroup("GroundGrp", objects=[s1], origin_mode=OriginMode.GROUND, resolution=10)
        M_child = grp_ground.get_child_transform()
        assert M_child.shape == (4, 4)

        # 4. update_parameters coverage
        grp_ground.update_parameters(
            mesh_resolution=12,
            simplify_enabled=True,
            origin_mode="center",
            op="union"
        )
        assert grp_ground.origin_mode == OriginMode.CENTER
        assert callable(grp_ground.operation)

        # set_operation with invalid object
        grp_ground.set_operation(12345)
        assert isinstance(grp_ground.operation, UnionOp)

        # 5. SDFGroup get_normals, get_vertex_normals, get_faces
        assert len(grp_ground.get_normals()) == grp_ground.face_count
        assert len(grp_ground.get_vertex_normals()) == grp_ground.vertex_count
        assert len(grp_ground.get_faces()) == grp_ground.face_count

        # 6. SDFGroupChunkEvaluator with >4 children and chunk_bbox
        spheres = [SphereModel(radius=2.0, rings=6, sectors=6) for _ in range(6)]
        for i, s in enumerate(spheres):
            s.translate(i * 5.0, 0.0, 0.0)
        multi_grp = SDFGroup("MultiGrp", objects=spheres, resolution=16, chunk_size=8, workers=1, simplify=True)
        assert multi_grp.vertex_count > 0

        # 7. merge_to_sdf_group edge cases
        # Callable op, unknown origin mode resolution, list of leaves
        def custom_op(dists):
            if not dists:
                return float("inf")
            if isinstance(dists[0], np.ndarray):
                return np.minimum.reduce(dists)
            return min(dists)
        merged_custom = merge_to_sdf_group([spheres[0], spheres[1]], op=custom_op, resolution=10, simplify=False, verbose=False)
        assert isinstance(merged_custom, SDFGroup)

    def test_object_group_and_cad_part_gradients_and_features(self):
        """Test ObjectGroup vertex normals, numerical gradients, and CADPart feature integration."""
        from core.primitives.primitives import BoxModel, SphereModel
        from core.geometry.object import ObjectGroup, CADPart

        box = BoxModel(10.0, 10.0, 10.0)
        sph = SphereModel(radius=5.0, rings=8, sectors=8)
        grp = ObjectGroup("GradGroup", objects=[box, sph])

        # 1. ObjectGroup vertex normals
        v_norms = grp.get_vertex_normals()
        assert len(v_norms) == grp.vertex_count
        # Cached copy
        v_norms_cached = grp.get_vertex_normals()
        assert len(v_norms_cached) == len(v_norms)

        # 2. ObjectGroup local gradient (single point and batch)
        single_grad = grp.signed_distance_gradient_local(np.array([10.0, 0.0, 0.0]))
        assert single_grad.shape == (3,)
        assert np.isclose(np.linalg.norm(single_grad), 1.0)

        batch_grad = grp.signed_distance_gradient_local(np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]))
        assert batch_grad.shape == (2, 3)

        # 3. CADPart gradients with object group and base mesh
        part = CADPart("PartWithGroup")
        part.object_group = grp
        p_grad1 = part.signed_distance_gradient_local(np.array([10.0, 0.0, 0.0]))
        assert p_grad1.shape == (3,)

        part_base = CADPart("PartWithBase")
        part_base.base_mesh = box
        p_grad2 = part_base.signed_distance_gradient_local(np.array([10.0, 0.0, 0.0]))
        assert p_grad2.shape == (3,)

        # 4. construct_mesh with simplify=True
        part.construct_mesh(simplify=True, resolution=10)
        assert part.vertex_count >= 0

