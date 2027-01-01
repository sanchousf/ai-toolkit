"""
Tests for Bone rigging and skeletal hierarchy.
Verifies ObjectGroup inheritance, leaf bone filtering, mesh/SDF isolation,
transform propagation, Maya-style gizmo wireframe, and skeleton overlay rendering.
"""

from __future__ import annotations
import math
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from cad.core.geometry import MeshObject, ObjectGroup, Bone
from cad.core.primitives import BoxModel, CylinderModel


class TestBoneHierarchyAndNavigation:
    """Test skeletal hierarchy construction, parent transforms, and leaf bone extraction."""

    def test_single_bone_properties(self):
        root = Bone(name="Root", length=15.0, radius=3.0)
        assert root.name == "Root"
        assert root.length == 15.0
        assert root.radius == 3.0
        assert root.is_leaf is True
        assert root.parent_bone is None
        assert root.root_bone is root
        assert len(root.child_bones) == 0
        assert len(root.child_meshes) == 0
        assert root.leaf_bones == [root]
        assert root.skeleton_bones == [root]
        assert root.show_gizmo is True

    def test_gizmo_visibility_toggle(self):
        bone = Bone("Arm", show_gizmo=True)
        assert bone.show_gizmo is True
        assert bone.gizmo_visible is True

        bone.show_gizmo = False
        assert bone.show_gizmo is False
        assert bone.gizmo_visible is False

        bone.gizmo_visible = True
        assert bone.show_gizmo is True
        assert bone.gizmo_visible is True

    def test_branching_skeleton_and_leaf_bone_filtering(self):
        """
        Build a branching skeleton:
        Pelvis
          ├── Spine
          │    ├── Neck
          │    │    └── Head (leaf)
          │    │         └── Hat_Mesh (MeshObject)
          │    ├── Clavicle_L
          │    │    └── Hand_L (leaf)
          │    └── Clavicle_R
          │         └── Hand_R (leaf)
          └── Armor_Mesh (MeshObject)
        """
        pelvis = Bone("Pelvis", length=10.0)
        spine = Bone("Spine", length=20.0)
        neck = Bone("Neck", length=8.0)
        head = Bone("Head", length=12.0)
        clav_l = Bone("Clavicle_L", length=15.0)
        hand_l = Bone("Hand_L", length=10.0)
        clav_r = Bone("Clavicle_R", length=15.0)
        hand_r = Bone("Hand_R", length=10.0)

        # Attach meshes
        armor = BoxModel(length=10, width=10, height=10, name="ArmorMesh")
        hat = CylinderModel(radius=5, height=5, name="HatMesh")

        # Build hierarchy
        pelvis.add(spine)
        pelvis.add(armor)  # Non-bone child

        spine.add(neck)
        spine.add(clav_l)
        spine.add(clav_r)

        neck.add(head)
        head.add(hat)  # Non-bone child attached to leaf bone

        clav_l.add(hand_l)
        clav_r.add(hand_r)

        # Verify parent bone navigation
        assert head.parent_bone is neck
        assert neck.parent_bone is spine
        assert spine.parent_bone is pelvis
        assert pelvis.parent_bone is None

        # Verify root bone navigation from any descendant
        assert head.root_bone is pelvis
        assert hand_l.root_bone is pelvis
        assert hand_r.root_bone is pelvis
        assert pelvis.root_bone is pelvis

        # Verify leaf bones: MUST filter out armor and hat meshes!
        leaves = pelvis.leaf_bones
        assert len(leaves) == 3
        leaf_names = {b.name for b in leaves}
        assert leaf_names == {"Head", "Hand_L", "Hand_R"}

        # Verify leaf status
        assert head.is_leaf is True
        assert hand_l.is_leaf is True
        assert hand_r.is_leaf is True
        assert neck.is_leaf is False
        assert spine.is_leaf is False
        assert pelvis.is_leaf is False

        # Verify child meshes separation
        assert pelvis.child_meshes == [armor]
        assert head.child_meshes == [hat]
        assert neck.child_meshes == []

        # Verify skeleton bones count
        all_bones = pelvis.skeleton_bones
        assert len(all_bones) == 8
        assert set(b.name for b in all_bones) == {
            "Pelvis", "Spine", "Neck", "Head", "Clavicle_L", "Hand_L", "Clavicle_R", "Hand_R"
        }

    def test_belongs_to_skeleton(self):
        root = Bone("Root")
        child_bone = Bone("ChildBone")
        leaf_bone = Bone("LeafBone")
        root.add_child_bone(child_bone)
        child_bone.add_child_bone(leaf_bone)

        attached_mesh = BoxModel(length=5, width=5, height=5, name="AttachedMesh")
        leaf_bone.attach_mesh(attached_mesh)

        unrelated_mesh = BoxModel(length=5, width=5, height=5, name="UnrelatedMesh")
        unrelated_bone = Bone("OtherRig")

        assert root.belongs_to_skeleton(root) is True
        assert root.belongs_to_skeleton(child_bone) is True
        assert root.belongs_to_skeleton(leaf_bone) is True
        assert root.belongs_to_skeleton(attached_mesh) is True

        assert root.belongs_to_skeleton(unrelated_mesh) is False
        assert root.belongs_to_skeleton(unrelated_bone) is False
        assert root.belongs_to_skeleton(None) is False


class TestBoneMeshAndSDFIsolation:
    """Verify Bone's own gizmo geometry is completely isolated from the standard geometry pipeline."""

    def test_empty_bone_geometry_and_counts(self):
        bone = Bone("EmptyBone")
        # Own geometry must be empty
        assert bone.vertex_count == 0
        assert bone.face_count == 0
        assert len(bone.vertices) == 0
        assert len(bone.faces) == 0
        assert len(bone.get_vertices()) == 0
        assert len(bone.get_faces()) == 0
        assert len(bone.get_normals()) == 0
        assert len(bone.get_vertex_normals()) == 0

    def test_empty_bone_signed_distance_isolation(self):
        bone = Bone("EmptyBone")
        # Empty bone does not contribute to SDF solid queries
        pt = np.array([0.0, 0.0, 0.0])
        dist = bone.signed_distance_local(pt)
        assert math.isinf(dist) and dist > 0

        batch_pts = np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]])
        b_dist = bone.signed_distance_local(batch_pts)
        assert np.all(np.isinf(b_dist))

    def test_mesh_attachment_geometry_and_transform_pass(self):
        bone = Bone("ParentBone")
        box = BoxModel(length=10.0, width=10.0, height=10.0)
        bone.attach_mesh(box)

        # Bone passes child's geometry without adding any gizmo vertices
        assert bone.vertex_count == box.vertex_count
        assert bone.face_count == box.face_count
        assert len(bone.get_vertices()) == len(box.get_vertices())

        # SDF evaluates child mesh
        # Point inside box center
        p_center = np.array([0.0, 0.0, 5.0])
        assert bone.signed_distance(p_center) < 0.0

        # Point outside box
        p_out = np.array([50.0, 50.0, 50.0])
        assert bone.signed_distance(p_out) > 0.0

    def test_bone_transform_propagates_to_child_mesh(self):
        root = Bone("Root")
        child_bone = Bone("Arm", length=20.0)
        child_bone.position = np.array([0.0, 0.0, 30.0], dtype=np.float32)
        root.add(child_bone)

        box = BoxModel(length=4.0, width=4.0, height=4.0)
        child_bone.attach_mesh(box)

        # Moving child bone moves attached mesh vertices in world space
        v_world = root.get_vertices()
        assert len(v_world) == len(box.get_vertices())
        # Centroid z of box should be shifted by bone translation (30.0 + box offset)
        assert np.mean(v_world[:, 2]) > 25.0


class TestMayaBoneGizmoGeometry:
    """Verify procedural generation of Maya-style octahedral bone diamonds and wireframe edges."""

    def test_leaf_bone_wireframe_segments(self):
        bone = Bone("LeafBone", length=20.0, radius=4.0)
        segs = bone.get_wireframe_segments(world_space=False)
        # Maya bone diamond has 12 edges:
        # 4 head-to-mid, 4 mid ring, 4 mid-to-tail
        assert len(segs) == 12

        # Check endpoints: head is at (0, 0, 0), tail is along Z at (0, 0, 20)
        pts = np.vstack([np.array([s[0], s[1]]) for s in segs])
        assert np.isclose(np.min(pts[:, 2]), 0.0)
        assert np.isclose(np.max(pts[:, 2]), 20.0)

    def test_connected_bone_wireframe(self):
        b1 = Bone("B1", length=10.0)
        b2 = Bone("B2", length=15.0)
        b2.position = np.array([10.0, 0.0, 0.0], dtype=np.float32)
        b1.add_child_bone(b2)

        # B1 connects directly to B2's position at (10, 0, 0)
        segs = b1.get_wireframe_segments(world_space=False)
        assert len(segs) == 12

        # Entire skeleton wireframe has 2 bones = 24 segments
        skel_segs = b1.get_skeleton_wireframe_segments(world_space=True)
        assert len(skel_segs) == 24

    def test_gizmo_mesh_generation(self):
        bone = Bone("ArmBone", length=30.0, radius=5.0)
        mesh = bone.get_gizmo_mesh(world_space=False)
        assert isinstance(mesh, MeshObject)
        # 6 vertices for octahedron (Head, M0..M3, Tail)
        assert len(mesh.vertices) == 6
        # 8 triangular faces
        assert len(mesh.faces) == 8

        # Skeleton mesh for multi-bone chain
        child = Bone("HandBone", length=10.0)
        bone.add_child_bone(child)
        skel_mesh = bone.get_skeleton_mesh(world_space=True)
        assert len(skel_mesh.vertices) == 12
        assert len(skel_mesh.faces) == 16


class TestSkeletonOverlayRendering:
    """Verify DearPyGui projection and render_skeleton_overlay execution."""

    def test_render_skeleton_overlay_without_dpg_safety(self):
        root = Bone("Root")
        child = Bone("Child")
        root.add_child_bone(child)

        camera_mock = MagicMock()
        # Must execute cleanly without error even if DPG is None or uninitialized
        root.render_skeleton_overlay(
            camera=camera_mock,
            view_width=800,
            view_height=600,
            drawlist_tag="non_existent_drawlist",
            selected_object=child
        )

    def test_render_skeleton_overlay_with_mocked_dpg(self):
        root = Bone("Root")
        child = Bone("Child")
        mesh = BoxModel(10, 10, 10)
        root.add_child_bone(child)
        child.attach_mesh(mesh)

        camera_mock = MagicMock()
        def mock_project(pts, **kwargs):
            n = len(pts)
            return (
                np.full((n, 2), 100.0, dtype=np.float32),
                np.ones(n, dtype=np.float32),
                np.ones(n, dtype=bool),
            )
        camera_mock.project_points.side_effect = mock_project

        with patch("cad.core.geometry.bone.dpg") as mock_dpg:
            mock_dpg.does_item_exist.return_value = True

            # 1. Selected object belongs to skeleton (attached mesh) -> renders skeleton
            root.render_skeleton_overlay(
                camera=camera_mock,
                view_width=800,
                view_height=600,
                drawlist_tag="viewport_drawlist",
                selected_object=mesh
            )
            assert mock_dpg.draw_line.called
            assert mock_dpg.draw_circle.called

            # 2. Selected object is completely unrelated -> does NOT render
            mock_dpg.reset_mock()
            unrelated = BoxModel(5, 5, 5)
            root.render_skeleton_overlay(
                camera=camera_mock,
                view_width=800,
                view_height=600,
                drawlist_tag="viewport_drawlist",
                selected_object=unrelated
            )
            assert not mock_dpg.draw_line.called

            # 3. Gizmo disabled -> does NOT render
            mock_dpg.reset_mock()
            root.show_gizmo = False
            root.render_skeleton_overlay(
                camera=camera_mock,
                view_width=800,
                view_height=600,
                drawlist_tag="viewport_drawlist",
                selected_object=child
            )
            assert not mock_dpg.draw_line.called

    def test_preview_renderer_skeleton_overlay_integration(self):
        """Verify PreviewRenderer.render_skeleton_overlay handles bone detection and call routing."""
        from cad.core.rendering.preview import PreviewRenderer

        renderer = PreviewRenderer(width=800, height=600, drawlist_tag="viewport_drawlist")
        root = Bone("RigRoot")
        child = Bone("RigChild")
        part = BoxModel(10, 10, 10)
        root.add_child_bone(child)
        child.attach_mesh(part)

        renderer.selected_object = part

        with patch("cad.core.rendering.preview.dpg") as mock_dpg:
            mock_dpg.does_item_exist.return_value = True
            with patch.object(root, "render_skeleton_overlay") as mock_render:
                renderer.render_skeleton_overlay(model=root)
                assert mock_render.called

    def test_mesh_object_and_object_group_draw_gizmos(self):
        """Verify virtual draw_gizmos on MeshObject and propagation in ObjectGroup."""
        obj = MeshObject("SoloObj")
        cam = MagicMock()
        # MeshObject.draw_gizmos is a virtual no-op
        obj.draw_gizmos(camera=cam, view_width=800, view_height=600)

        child1 = MeshObject("Child1")
        child2 = MeshObject("Child2")
        group = ObjectGroup("Group", objects=[child1, child2])

        with patch.object(child1, "draw_gizmos") as mock_c1,              patch.object(child2, "draw_gizmos") as mock_c2:
            group.draw_gizmos(camera=cam, view_width=800, view_height=600)
            assert mock_c1.called
            assert mock_c2.called

    def test_bone_draw_gizmos_hierarchy_and_single_render(self):
        """Verify Bone.draw_gizmos determines hierarchy membership and renders once per root."""
        root = Bone("Root")
        child = Bone("Child")
        part = BoxModel(10, 10, 10)
        root.add_child_bone(child)
        child.attach_mesh(part)

        cam = MagicMock()
        unrelated = BoxModel(5, 5, 5)

        # 1. Unrelated selected object -> no render
        with patch.object(root, "render_skeleton_overlay") as mock_render:
            root.draw_gizmos(camera=cam, view_width=800, view_height=600, selected_object=unrelated)
            assert not mock_render.called

        # 2. Part belonging to skeleton -> renders exactly once for the skeleton
        with patch.object(root, "render_skeleton_overlay") as mock_render:
            root.draw_gizmos(camera=cam, view_width=800, view_height=600, selected_object=part)
            assert mock_render.call_count == 1

        # 3. None selected -> renders exactly once for the skeleton
        with patch.object(root, "render_skeleton_overlay") as mock_render:
            root.draw_gizmos(camera=cam, view_width=800, view_height=600, selected_object=None)
            assert mock_render.call_count == 1

    def test_preview_renderer_draw_gizmos_dispatch(self):
        """Verify PreviewRenderer.draw_gizmos dispatches to scene objects."""
        from cad.core.rendering.preview import PreviewRenderer

        renderer = PreviewRenderer(width=800, height=600, drawlist_tag="viewport_drawlist")
        mock_model = MagicMock(spec=MeshObject)

        with patch("cad.core.rendering.preview.dpg") as mock_dpg:
            mock_dpg.does_item_exist.return_value = True
            renderer.draw_gizmos(model=mock_model)
            assert mock_model.draw_gizmos.called

    def test_selected_child_draw_gizmos_called_only_once(self):
        """Verify that when selected_object is a child of model, its draw_gizmos is called only once."""
        from cad.core.rendering.preview import PreviewRenderer

        renderer = PreviewRenderer(width=800, height=600, drawlist_tag="viewport_drawlist")
        child = MeshObject("Child")
        parent = ObjectGroup("Parent", objects=[child])
        renderer.selected_object = child

        with patch("cad.core.rendering.preview.dpg") as mock_dpg:
            mock_dpg.does_item_exist.return_value = True
            with patch.object(child, "draw_gizmos", wraps=child.draw_gizmos) as mock_child_draw:
                renderer.draw_gizmos(model=parent)
                assert mock_child_draw.call_count == 1


class TestBoneWorldPlacementAndPoseOffsets:
    """Tests for Bone.from_points, add_child_bone_world, set_pose_offset, and reset_pose."""

    def test_from_points_and_add_child_bone_world_chain(self):
        """A multi-level diagonal A-pose chain built from world points matches exact head/tail coords."""
        pelvis_h, pelvis_t = [0.0, 0.0, 95.0], [0.0, 0.0, 115.0]
        shoulder_h, elbow_h = [18.0, 2.0, 140.0], [42.0, -3.0, 116.0]
        wrist_h, hand_t = [62.0, -10.0, 96.0], [70.0, -12.0, 88.0]
        finger_t = [76.0, -14.0, 82.0]

        pelvis = Bone.from_points("Pelvis", pelvis_h, pelvis_t, radius=4.0)
        upper_arm = Bone.from_points("UpperArm_L", shoulder_h, elbow_h, radius=3.0, parent=pelvis, roll=15.0)
        forearm = upper_arm.add_child_bone_world("Forearm_L", elbow_h, wrist_h, radius=2.5)
        hand_obj = Bone("Hand_L", length=1.0, radius=2.0)
        hand = forearm.add_child_bone_world(hand_obj, wrist_h, hand_t)
        finger = hand.add_child_bone_world("Index_01_L", hand_t, finger_t, radius=0.8)

        for bone, exp_h, exp_t in [
            (pelvis, pelvis_h, pelvis_t),
            (upper_arm, shoulder_h, elbow_h),
            (forearm, elbow_h, wrist_h),
            (hand, wrist_h, hand_t),
            (finger, hand_t, finger_t),
        ]:
            np.testing.assert_allclose(bone.world_head, exp_h, atol=1e-3)
            np.testing.assert_allclose(bone.world_tail, exp_t, atol=1e-3)
            assert abs(bone.length - float(np.linalg.norm(np.array(exp_t) - np.array(exp_h)))) < 1e-3

        assert upper_arm.parent_bone is pelvis
        assert forearm.parent_bone is upper_arm
        assert hand is hand_obj
        assert hand.parent_bone is forearm
        assert finger.parent_bone is hand

    def test_set_pose_offset_and_reset_pose_on_skinned_mesh(self):
        """set_pose_offset applies non-cumulative offsets relative to rest_transform; reset_pose restores."""
        from cad.core.primitives import CylinderModel

        root = Bone.from_points("Shoulder", [0.0, 0.0, 0.0], [20.0, 0.0, 20.0], radius=2.5)
        elbow = root.add_child_bone_world("Elbow", [20.0, 0.0, 20.0], [40.0, 0.0, 20.0], radius=2.0)

        mesh = CylinderModel(radius=4.0, height=40.0, segments=16, name="ArmMesh").rotate_y(65.0)
        rest_verts = mesh.get_vertices().copy()
        root.skin(mesh, skin_method="dual_quaternion")

        rest_elbow_tail = elbow.world_tail.copy()

        # Apply pose offset twice with same value -> must be idempotent (relative to rest_transform)
        elbow.set_pose_offset(45.0, 0.0, 0.0)
        posed_tail_1 = elbow.world_tail.copy()
        posed_verts_1 = mesh.get_vertices().copy()
        assert not np.allclose(posed_tail_1, rest_elbow_tail, atol=1.0)
        assert not np.allclose(posed_verts_1, rest_verts, atol=0.5)

        elbow.set_pose_offset([45.0, 0.0, 0.0])
        np.testing.assert_allclose(elbow.world_tail, posed_tail_1, atol=1e-4)

        # Optional translation offset relative to rest position
        root.set_pose_offset(0.0, 0.0, 0.0, translation=[0.0, 5.0, 0.0])
        np.testing.assert_allclose(root.world_head, [0.0, 5.0, 0.0], atol=1e-4)

        # reset_pose restores entire skeleton and skinned mesh back to rest pose
        root.reset_pose()
        np.testing.assert_allclose(root.world_head, [0.0, 0.0, 0.0], atol=1e-4)
        np.testing.assert_allclose(elbow.world_tail, rest_elbow_tail, atol=1e-3)
        np.testing.assert_allclose(mesh.get_vertices(), rest_verts, atol=1e-3)

    def test_skin_auto_captures_rest_pose_for_manual_bones(self):
        """Manual Bone(...) instances without explicit capture_rest_pose auto-capture on skin()."""
        root = Bone("Root", length=15.0)
        child = Bone("Child", length=15.0)
        child.rotation_euler = [0.0, 30.0, 0.0]
        root.add_child_bone(child, position=[0.0, 0.0, 15.0])

        box = BoxModel(8.0, 8.0, 30.0)
        root.skin(box)
        assert root.rest_transform is not None
        assert child.rest_transform is not None

        orig_tail = child.world_tail.copy()
        child.set_pose_offset(0.0, 25.0, 0.0)
        assert not np.allclose(child.world_tail, orig_tail, atol=1.0)

        root.reset_pose()
        np.testing.assert_allclose(child.world_tail, orig_tail, atol=1e-3)


class TestBoneDistanceCulling:
    """Verify Bone.distance_to_point, distance-based skeleton culling, and PreviewRenderer forwarding."""

    def test_distance_to_point_head_mid_tail_and_offset(self):
        bone = Bone.from_points("Seg", [0.0, 0.0, 0.0], [0.0, 0.0, 20.0])
        assert bone.distance_to_point([0.0, 0.0, 0.0]) == pytest.approx(0.0, abs=1e-5)
        assert bone.distance_to_point([0.0, 0.0, 10.0]) == pytest.approx(0.0, abs=1e-5)
        assert bone.distance_to_point([0.0, 0.0, 20.0]) == pytest.approx(0.0, abs=1e-5)
        # Perpendicular 5 mm from midpoint
        assert bone.distance_to_point([3.0, 4.0, 10.0]) == pytest.approx(5.0, abs=1e-5)
        # Beyond tail by 10 mm
        assert bone.distance_to_point([0.0, 0.0, 30.0]) == pytest.approx(10.0, abs=1e-5)
        # Before head by 7 mm
        assert bone.distance_to_point([0.0, 0.0, -7.0]) == pytest.approx(7.0, abs=1e-5)

    def test_render_skeleton_overlay_culls_far_bones_and_keeps_selected(self):
        near_bone = Bone.from_points("NearBone", [0.0, 0.0, 10.0], [0.0, 0.0, 20.0])
        far_bone = near_bone.add_child_bone_world("FarBone", [0.0, 0.0, 120.0], [0.0, 0.0, 140.0])

        mock_cam = MagicMock()
        mock_cam.eye = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        def fake_project(pts, view_width, view_height, origin_x=0.0, origin_y=0.0):
            pts_arr = np.asarray(pts, dtype=np.float32)
            # Encode Z into screen Y so we can identify which bone was drawn!
            screen = np.column_stack([pts_arr[:, 0] + 100.0, pts_arr[:, 2]])
            depth = pts_arr[:, 2]
            valid = np.ones(len(pts_arr), dtype=bool)
            return screen, depth, valid

        mock_cam.project_points.side_effect = fake_project

        mock_dpg = MagicMock()
        mock_dpg.does_item_exist.return_value = True

        with patch("cad.core.geometry.bone.dpg", mock_dpg):
            # 1) max_distance=50 -> only NearBone (at z=10..20) should draw joint circle; FarBone (z=120) culled
            near_bone.render_skeleton_overlay(mock_cam, 800, 600, max_distance=50.0)
            circle_ys = [call.args[0][1] for call in mock_dpg.draw_circle.call_args_list]
            assert 10.0 in circle_ys
            assert 120.0 not in circle_ys

            # 2) max_distance=0.0 -> show all bones (FarBone drawn before NearBone due to back-to-front sort!)
            mock_dpg.reset_mock()
            near_bone.render_skeleton_overlay(mock_cam, 800, 600, max_distance=0.0)
            circle_ys = [call.args[0][1] for call in mock_dpg.draw_circle.call_args_list]
            assert 10.0 in circle_ys
            assert 120.0 in circle_ys
            assert circle_ys.index(120.0) < circle_ys.index(10.0)

            # 3) max_distance=50 with selected_object=far_bone -> FarBone is still drawn (and on top!)
            mock_dpg.reset_mock()
            near_bone.render_skeleton_overlay(
                mock_cam, 800, 600, selected_object=far_bone, max_distance=50.0
            )
            circle_ys = [call.args[0][1] for call in mock_dpg.draw_circle.call_args_list]
            assert 10.0 in circle_ys
            assert 120.0 in circle_ys
            # Selected bone drawn last (on top)
            assert circle_ys[-1] == 120.0

    def test_preview_renderer_forwards_bone_max_distance(self):
        from cad.core.rendering.preview import PreviewRenderer

        renderer = PreviewRenderer(use_opengl=False)
        assert renderer.bone_max_distance == 0.0

        mock_model = MagicMock()
        mock_dpg = MagicMock()
        mock_dpg.does_item_exist.return_value = True

        with patch("cad.core.rendering.preview.dpg", mock_dpg):
            # Default 0.0 forwards max_distance=None
            renderer.draw_gizmos(model=mock_model)
            assert mock_model.draw_gizmos.call_args.kwargs["max_distance"] is None

            # Positive value forwards float distance
            mock_model.reset_mock()
            renderer.set_bone_max_distance(75.0)
            assert renderer.bone_max_distance == 75.0
            renderer.draw_gizmos(model=mock_model)
            assert mock_model.draw_gizmos.call_args.kwargs["max_distance"] == 75.0

            # Negative clamps to 0.0 -> None
            mock_model.reset_mock()
            renderer.set_bone_max_distance(-10.0)
            assert renderer.bone_max_distance == 0.0
            renderer.draw_gizmos(model=mock_model)
            assert mock_model.draw_gizmos.call_args.kwargs["max_distance"] is None


class TestBoneMouseSelectionAndManipulation:
    """Verify viewport mouse picking of Bone gizmos and TransformGizmo manipulation."""

    def test_bone_head_tail_aliases_and_skinned_mesh_belongs_to_skeleton(self):
        root = Bone.from_points("Root", [0.0, 0.0, 0.0], [0.0, 0.0, 20.0])
        child = root.add_child_bone_world("Child", [0.0, 0.0, 20.0], [0.0, 0.0, 40.0])
        np.testing.assert_allclose(root.head, root.world_head, atol=1e-5)
        np.testing.assert_allclose(child.tail, child.world_tail, atol=1e-5)

        # Sibling mesh skinned to skeleton (not parented under any bone)
        body = CylinderModel(radius=5.0, height=40.0, segments=12, name="Body")
        root.skin(body)
        scene = ObjectGroup(objects=[body, root], name="RigScene")
        assert scene is not None
        assert root.belongs_to_skeleton(body) is True
        unrelated = BoxModel(5.0, 5.0, 5.0, name="Prop")
        assert root.belongs_to_skeleton(unrelated) is False

    def test_pick_at_screen_selects_bones_respects_distance_and_cycles_to_mesh(self):
        from cad.core.rendering.preview import PreviewRenderer
        from cad.core.rendering.camera import FlyingCamera

        cam = FlyingCamera(eye=np.array([0.0, -120.0, 20.0], dtype=np.float32), target=np.array([0.0, 0.0, 20.0], dtype=np.float32))
        renderer = PreviewRenderer(camera=cam, width=800, height=600, use_opengl=False)

        pelvis = Bone.from_points("Pelvis", [0.0, 0.0, 0.0], [0.0, 0.0, 20.0], radius=2.5)
        spine = pelvis.add_child_bone_world("Spine", [0.0, 0.0, 20.0], [0.0, 0.0, 40.0], radius=2.5)
        body = BoxModel(length=20.0, width=20.0, height=40.0, name="Torso").translate(0.0, 0.0, 20.0)
        pelvis.skin(body)
        scene = ObjectGroup(objects=[body, pelvis], name="Character")
        renderer._current_model = scene

        # Project Spine's joint (shared with Pelvis tail) to screen
        sc_spine, _, val = cam.project_points(spine.world_head.reshape(1, 3), 800, 600)
        assert bool(val[0])
        sx, sy = float(sc_spine[0][0]), float(sc_spine[0][1])

        # 1st click at Spine joint picks Spine (joint priority over Pelvis segment & Torso mesh!)
        picked1 = renderer.pick_at_screen(sx, sy)
        assert picked1 is spine
        assert renderer.selected_object is spine

        # Clicking repeatedly cycles through overlapping candidates (Pelvis / Torso)
        seen = {picked1}
        for _ in range(3):
            seen.add(renderer.pick_at_screen(sx, sy))
        assert body in seen

        # Distance culling hides far bones from picking too
        renderer.deselect()
        renderer.set_bone_max_distance(50.0)  # camera is ~120 mm away -> bones culled
        picked_culled = renderer.pick_at_screen(sx, sy)
        assert picked_culled is body

        # Disabling skeleton gizmos prevents bone picking
        renderer.deselect()
        renderer.set_bone_max_distance(0.0)
        renderer.show_skeleton_gizmos = False
        picked_hidden = renderer.pick_at_screen(sx, sy)
        assert picked_hidden is body

    def test_gizmo_translate_and_local_rotate_bone_deforms_skinned_mesh(self):
        from cad.core.rendering.gizmo import TransformGizmo, GizmoMode, GizmoSpace
        from cad.core.rendering.camera import FlyingCamera

        cam = FlyingCamera(eye=np.array([0.0, -100.0, 20.0], dtype=np.float32), target=np.array([0.0, 0.0, 20.0], dtype=np.float32))

        root = Bone.from_points("Shoulder", [0.0, 0.0, 0.0], [0.0, 0.0, 20.0], radius=2.5)
        elbow = root.add_child_bone_world("Elbow", [0.0, 0.0, 20.0], [0.0, 0.0, 40.0], radius=2.0)
        arm_mesh = CylinderModel(radius=4.0, height=40.0, segments=16, name="Arm").translate(0.0, 0.0, 20.0)
        root.skin(arm_mesh, skin_method="dual_quaternion")
        rest_verts = arm_mesh.get_vertices().copy()

        # 1) LOCAL rotation drag across multiple frames must rotate smoothly & monotonically (no axis feedback bug)
        gizmo = TransformGizmo(mode=GizmoMode.ROTATE, space=GizmoSpace.LOCAL)
        center = gizmo.get_target_world_position(elbow)
        world_len = gizmo.compute_world_scale(center, cam, 800, 600)
        ux, uy, uz = gizmo.get_axes(elbow)
        ring_r = world_len * 0.85

        # Grab rot_y ring (in uz-ux plane) at angle = 0 -> point = center + uz * ring_r
        p0_3d = center + uz * ring_r
        p1_3d = center + (uz * math.cos(math.radians(20.0)) + ux * math.sin(math.radians(20.0))) * ring_r
        p2_3d = center + (uz * math.cos(math.radians(40.0)) + ux * math.sin(math.radians(40.0))) * ring_r
        pts_sc, _, valid = cam.project_points(np.vstack([p0_3d, p1_3d, p2_3d]), 800, 600)
        assert np.all(valid)

        grabbed = gizmo.on_mouse_down(tuple(pts_sc[0]), elbow, cam, 800, 600)
        assert grabbed is True
        assert gizmo.active_handle == "rot_y"

        fb1 = gizmo.on_mouse_drag(tuple(pts_sc[1]), elbow, cam, 800, 600)
        fb2 = gizmo.on_mouse_drag(tuple(pts_sc[2]), elbow, cam, 800, 600)
        gizmo.on_mouse_up()

        assert fb1 is not None and fb2 is not None
        assert fb1["delta_deg"] == pytest.approx(20.0, abs=2.0)
        assert fb2["delta_deg"] == pytest.approx(40.0, abs=2.0)

        # Reactive skinning must have deformed the arm mesh vertices!
        deformed_verts = arm_mesh.get_vertices()
        assert np.max(np.linalg.norm(deformed_verts - rest_verts, axis=1)) > 2.0

        # 2) TRANSLATE drag moves elbow cleanly in parent-local coordinates
        gizmo_t = TransformGizmo(mode=GizmoMode.TRANSLATE, space=GizmoSpace.WORLD)
        c_t = gizmo_t.get_target_world_position(elbow)
        wlen_t = gizmo_t.compute_world_scale(c_t, cam, 800, 600)
        start_x = c_t + np.array([wlen_t * 0.5, 0.0, 0.0], dtype=np.float32)
        end_x = start_x + np.array([15.0, 0.0, 0.0], dtype=np.float32)
        sc_t, _, val_t = cam.project_points(np.vstack([start_x, end_x]), 800, 600)
        assert np.all(val_t)

        assert gizmo_t.on_mouse_down(tuple(sc_t[0]), elbow, cam, 800, 600) is True
        assert gizmo_t.active_handle == "x"
        gizmo_t.on_mouse_drag(tuple(sc_t[1]), elbow, cam, 800, 600)
        gizmo_t.on_mouse_up()

        np.testing.assert_allclose(elbow.world_head[0], c_t[0] + 15.0, atol=1.0)

    def test_dynamic_properties_ui_uses_actual_enum_values_for_euler_order(self):
        """Enum properties like EulerOrder must populate their real enum options, not ['ground', 'center']."""
        from cad.core.geometry.enums import EulerOrder
        from cad.view import SceneViewerApp

        box = BoxModel(10.0, 10.0, 10.0, name="TestBox")
        app = SceneViewerApp.__new__(SceneViewerApp)
        app.renderer = MagicMock()
        app.renderer.selected_object = box
        app.active_scene = None
        app.on_model_modified = MagicMock()
        app._update_selected_info_labels = MagicMock()

        mock_dpg = MagicMock()
        mock_dpg.does_item_exist.return_value = True

        with patch("cad.view.dpg", mock_dpg):
            app._build_dynamic_properties_ui(box)

        euler_combo_calls = [
            c for c in mock_dpg.add_combo.call_args_list
            if c.kwargs.get("label") == "Euler Order"
        ]
        assert len(euler_combo_calls) == 1
        items = euler_combo_calls[0].kwargs["items"]
        assert items == [m.value for m in EulerOrder]
        assert "ground" not in items and "center" not in items
        assert euler_combo_calls[0].kwargs["default_value"] == "XYZ"

        # Changing the combo updates box.euler_order to EulerOrder.ZYX
        user_data = euler_combo_calls[0].kwargs["user_data"]
        with patch("cad.view.dpg", mock_dpg):
            app._on_dynamic_prop_changed(None, "ZYX", user_data)
        assert box.euler_order == EulerOrder.ZYX


class TestRigEditModeAndMirroring:
    """Verify Rig Edit Mode (freeze mesh while editing bones) and bilateral L<->R bone mirroring."""

    def test_rig_edit_mode_freezes_skinned_mesh_and_rebinds_on_exit(self):
        from cad.core.rendering.preview import PreviewRenderer

        pelvis = Bone.from_points("Pelvis", [0.0, 0.0, 0.0], [0.0, 0.0, 20.0])
        spine = pelvis.add_child_bone_world("Spine", [0.0, 0.0, 20.0], [0.0, 0.0, 40.0])
        mesh = CylinderModel(radius=5.0, height=40.0, segments=14, name="Body").translate(0.0, 0.0, 20.0)
        pelvis.skin(mesh, skin_method="dual_quaternion")
        scene = ObjectGroup(objects=[mesh, pelvis], name="RigScene")

        renderer = PreviewRenderer(use_opengl=False)
        renderer._current_model = scene
        rest_verts = mesh.get_vertices().copy()

        # 1. Enter Rig Edit Mode -> moving & rotating bones MUST NOT deform the mesh!
        renderer.set_rig_edit_mode(True)
        assert pelvis.rig_edit_mode is True
        assert mesh._skin_binding.paused is True

        spine.position = spine.position + np.array([6.0, 0.0, 2.0], dtype=np.float32)
        spine.rotation_euler = [0.0, 30.0, 0.0]
        np.testing.assert_allclose(mesh.get_vertices(), rest_verts, atol=1e-5)

        # 2. Exit Rig Edit Mode -> recaptures bind pose cleanly so mesh STILL stays at rest without jumping!
        renderer.set_rig_edit_mode(False, apply_bind_pose=True)
        assert pelvis.rig_edit_mode is False
        assert mesh._skin_binding.paused is False
        np.testing.assert_allclose(mesh.get_vertices(), rest_verts, atol=1e-4)

        # 3. Subsequent pose rotation NOW deforms mesh relative to the NEW edited bind pose!
        spine.set_pose_offset(0.0, 35.0, 0.0)
        deformed_verts = mesh.get_vertices()
        assert np.max(np.linalg.norm(deformed_verts - rest_verts, axis=1)) > 2.0

        # Reset pose returns to the newly edited bind pose, not the old pre-edit pose!
        pelvis.reset_pose()
        np.testing.assert_allclose(mesh.get_vertices(), rest_verts, atol=1e-3)

    def test_rig_edit_mode_after_posing_preserves_deformed_mesh_without_snapback(self):
        from cad.core.rendering.preview import PreviewRenderer

        pelvis = Bone.from_points("Pelvis", [0.0, 0.0, 0.0], [0.0, 0.0, 20.0])
        spine = pelvis.add_child_bone_world("Spine", [0.0, 0.0, 20.0], [0.0, 0.0, 40.0])
        mesh = CylinderModel(radius=5.0, height=40.0, segments=14, name="Body").translate(0.0, 0.0, 20.0)
        accessory = BoxModel(4.0, 4.0, 4.0, name="Badge").translate(0.0, 0.0, 35.0)
        pelvis.skin(mesh, skin_method="dual_quaternion")
        pelvis.skin(accessory, transform_weights=[0.0, 1.0], skin_method="dual_quaternion")
        scene = ObjectGroup(objects=[mesh, accessory, pelvis], name="PosedRigScene")

        renderer = PreviewRenderer(use_opengl=False)
        renderer._current_model = scene
        initial_verts = mesh.get_vertices().copy()
        initial_acc_pos = accessory.world_position.copy()

        # 1. Pose the skeleton BEFORE entering Rig Edit Mode -> mesh & accessory deform!
        spine.set_pose_offset(0.0, 50.0, 0.0)
        posed_verts = mesh.get_vertices().copy()
        posed_acc_pos = accessory.world_position.copy()
        assert np.max(np.linalg.norm(posed_verts - initial_verts, axis=1)) > 5.0
        assert np.linalg.norm(posed_acc_pos - initial_acc_pos) > 5.0

        # 2. Enter Rig Edit Mode and reposition/rotate the bone -> mesh stays frozen at posed_verts!
        renderer.set_rig_edit_mode(True)
        spine.position = spine.position + np.array([3.0, 0.0, 1.5], dtype=np.float32)
        spine.rotation_euler = [10.0, 40.0, 0.0]
        np.testing.assert_allclose(mesh.get_vertices(), posed_verts, atol=1e-4)
        np.testing.assert_allclose(accessory.world_position, posed_acc_pos, atol=1e-4)

        # 3. Exit Rig Edit Mode -> binds edited skeleton to the CURRENT deformed mesh shape!
        renderer.set_rig_edit_mode(False, apply_bind_pose=True)
        np.testing.assert_allclose(mesh.get_vertices(), posed_verts, atol=1e-4)
        np.testing.assert_allclose(accessory.world_position, posed_acc_pos, atol=1e-4)

        # 4. Tiny follow-up pose nudge MUST stay right next to posed_verts (NEVER snap back to initial_verts!)
        spine.set_pose_offset(0.0, 0.5, 0.0)
        nudged_verts = mesh.get_vertices().copy()
        nudged_acc_pos = accessory.world_position.copy()
        assert np.max(np.linalg.norm(nudged_verts - posed_verts, axis=1)) < 0.5
        assert np.max(np.linalg.norm(nudged_verts - initial_verts, axis=1)) > 5.0
        assert np.linalg.norm(nudged_acc_pos - posed_acc_pos) < 0.5

        # Larger follow-up bend deforms smoothly from posed_verts and resets cleanly to posed_verts
        spine.set_pose_offset(0.0, 25.0, 0.0)
        further_verts = mesh.get_vertices().copy()
        assert np.max(np.linalg.norm(further_verts - posed_verts, axis=1)) > 2.0
        pelvis.reset_pose()
        np.testing.assert_allclose(mesh.get_vertices(), posed_verts, atol=1e-3)
        np.testing.assert_allclose(accessory.world_position, posed_acc_pos, atol=1e-3)

    def test_mirror_bone_and_limb_preserves_right_handed_frame_and_supports_undo(self):
        from cad.core.rendering.preview import PreviewRenderer

        pelvis = Bone.from_points("Pelvis", [0.0, 0.0, 90.0], [0.0, 0.0, 110.0])
        arm_l = pelvis.add_child_bone_world("UpperArm_L", [15.0, 0.0, 110.0], [35.0, -4.0, 92.0], radius=3.0)
        fore_l = arm_l.add_child_bone_world("Forearm_L", [35.0, -4.0, 92.0], [52.0, -12.0, 78.0], radius=2.5)
        arm_r = pelvis.add_child_bone_world("UpperArm_R", [-10.0, 0.0, 108.0], [-25.0, 0.0, 95.0], radius=3.0)
        fore_r = arm_r.add_child_bone_world("Forearm_R", [-25.0, 0.0, 95.0], [-40.0, 0.0, 85.0], radius=2.5)

        assert arm_l.find_mirror_bone() is arm_r
        assert fore_r.find_mirror_bone() is fore_l
        assert pelvis.find_mirror_bone() is None

        renderer = PreviewRenderer(use_opengl=False)
        renderer._current_model = pelvis

        orig_arm_r_head = arm_r.world_head.copy()
        orig_fore_r_tail = fore_r.world_tail.copy()

        # Mirror entire Left arm limb branch onto Right arm
        mirrored = renderer.mirror_bone(arm_l, recursive=True, axis=0, center=0.0)
        assert mirrored == [arm_r, fore_r]

        # Heads & tails must mirror across X=0 exactly
        np.testing.assert_allclose(arm_r.world_head, [-15.0, 0.0, 110.0], atol=1e-3)
        np.testing.assert_allclose(arm_r.world_tail, [-35.0, -4.0, 92.0], atol=1e-3)
        np.testing.assert_allclose(fore_r.world_head, [-35.0, -4.0, 92.0], atol=1e-3)
        np.testing.assert_allclose(fore_r.world_tail, [-52.0, -12.0, 78.0], atol=1e-3)

        # Mirrored rotation matrices must remain proper right-handed rotations (det == +1)
        for bn in (arm_r, fore_r):
            R = bn.world_rotation_matrix
            assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-4)
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-4)

        # Global Undo reverts the entire mirrored limb atomically!
        assert renderer.undo() == "Mirror Limb UpperArm_L"
        np.testing.assert_allclose(arm_r.world_head, orig_arm_r_head, atol=1e-3)
        np.testing.assert_allclose(fore_r.world_tail, orig_fore_r_tail, atol=1e-3)

        # Global Redo re-applies the mirror!
        assert renderer.redo() == "Mirror Limb UpperArm_L"
        np.testing.assert_allclose(fore_r.world_tail, [-52.0, -12.0, 78.0], atol=1e-3)


class TestBoneHingeOrientationAndValidation:
    """Verify explicit bend_axis/bend_direction, roll alignment, hand digit orientation, axis rendering, and verify_rig hinge checks."""

    def test_from_points_bend_axis_and_bend_direction_curl_accurately(self):
        # Diagonal A-pose finger shaft pointing out-and-down
        head = np.array([50.0, -5.0, 80.0], dtype=np.float64)
        shaft_dir = np.array([0.7, -0.2, -0.7], dtype=np.float64)
        shaft_dir /= np.linalg.norm(shaft_dir)
        tail = head + shaft_dir * 12.0

        # Desired palm-ward curl direction (perpendicular to shaft_dir)
        raw_curl = np.array([-0.7, -0.1, -0.7], dtype=np.float64)
        curl_dir = raw_curl - np.dot(raw_curl, shaft_dir) * shaft_dir
        curl_dir /= np.linalg.norm(curl_dir)
        # Desired hinge axis = shaft_dir x curl_dir
        expected_hinge = np.cross(shaft_dir, curl_dir)
        expected_hinge /= np.linalg.norm(expected_hinge)

        b_curl = Bone.from_points("Finger_Curl", head, tail, bend_direction=curl_dir)
        b_axis = Bone.from_points("Finger_Axis", head, tail, bend_axis=expected_hinge)

        # Local +X aligns with expected hinge and +Y aligns with -curl_dir (dorsal)
        np.testing.assert_allclose(b_curl.world_rotation_matrix[:, 0], expected_hinge, atol=1e-4)
        np.testing.assert_allclose(b_axis.world_rotation_matrix[:, 0], expected_hinge, atol=1e-4)
        np.testing.assert_allclose(b_curl.world_rotation_matrix[:, 1], -curl_dir, atol=1e-4)

        # Rotating +60 deg around local X curls the tip purely toward curl_dir (zero sideways drift!)
        b_curl.set_pose_offset(60.0, 0.0, 0.0)
        new_dir = b_curl.world_tail - b_curl.world_head
        new_dir /= np.linalg.norm(new_dir)
        # Sideways component along hinge axis must be ~0, and projection onto curl_dir must be +sin(60 deg)
        assert abs(float(np.dot(new_dir, expected_hinge))) < 1e-4
        assert float(np.dot(new_dir, curl_dir)) == pytest.approx(np.sin(np.radians(60.0)), abs=1e-4)

    def test_align_roll_to_axis_preserves_child_world_positions(self):
        parent = Bone.from_points("UpperArm_L", [15.0, 0.0, 120.0], [35.0, -5.0, 100.0])
        child = parent.add_child_bone_world("Forearm_L", [35.0, -5.0, 100.0], [52.0, -14.0, 84.0])
        grand = child.add_child_bone_world("Hand_L", [52.0, -14.0, 84.0], [60.0, -16.0, 76.0])

        orig_child_head = child.world_head.copy()
        orig_child_tail = child.world_tail.copy()
        orig_child_rot = child.world_rotation_matrix.copy()
        orig_grand_tail = grand.world_tail.copy()

        target_hinge = np.array([0.0, 1.0, 0.3], dtype=np.float64)
        delta_deg = parent.align_roll_to_axis(target_hinge, local_axis="X", preserve_children=True)
        assert abs(delta_deg) > 1.0

        # Parent +X now matches projected target_hinge
        z_p = parent.world_rotation_matrix[:, 2]
        exp_x = target_hinge - np.dot(target_hinge, z_p) * z_p
        exp_x /= np.linalg.norm(exp_x)
        np.testing.assert_allclose(parent.world_rotation_matrix[:, 0], exp_x, atol=1e-4)

        # Child & grandchild world placements did NOT shift at all!
        np.testing.assert_allclose(child.world_head, orig_child_head, atol=1e-4)
        np.testing.assert_allclose(child.world_tail, orig_child_tail, atol=1e-4)
        np.testing.assert_allclose(child.world_rotation_matrix, orig_child_rot, atol=1e-4)
        np.testing.assert_allclose(grand.world_tail, orig_grand_tail, atol=1e-4)

    def test_orient_hand_digits_fixes_diagonal_a_pose_fingers_and_passes_verify_rig(self):
        from cad.core.analysis.anatomy import verify_rig
        from cad.core.rendering.preview import PreviewRenderer

        # Build a realistic tilted A-pose Left Hand where the palm is angled ~45 deg down-out and slightly rotated:
        # Finger direction f_dir = [0.65, -0.30, -0.70] (normalized)
        # Knuckle spread (Index -> Pinky) runs diagonally across Y and Z/X so default hint_up=(0,1,0) twists fingers diagonally!
        f_dir = np.array([0.65, -0.30, -0.70], dtype=np.float64)
        f_dir /= np.linalg.norm(f_dir)
        spread = np.array([-0.25, 0.85, -0.46], dtype=np.float64)
        spread = spread - np.dot(spread, f_dir) * f_dir
        spread /= np.linalg.norm(spread)
        # Palm-ward curl direction: perpendicular to both f_dir and spread
        palm_curl = np.cross(spread, f_dir)
        palm_curl /= np.linalg.norm(palm_curl)

        wrist = np.array([58.0, -8.0, 92.0], dtype=np.float64)
        palm_ctr = wrist + f_dir * 10.0
        hand_l = Bone.from_points("Hand_L", wrist, palm_ctr, radius=2.0)

        # Construct 4x 3-phalanx fingers with NAIVE default hint_up=(0,1,0) -> reproduces diagonal hinges!
        finger_names = ("Index", "Middle", "Ring", "Pinky")
        offsets = (-4.5, -1.5, 1.5, 4.5)
        fingers = {}
        orig_positions = {}
        for fname, off in zip(finger_names, offsets):
            p0 = palm_ctr + spread * off
            p1 = p0 + f_dir * 4.0
            p2 = p1 + f_dir * 3.0
            p3 = p2 + f_dir * 2.5
            b1 = hand_l.add_child_bone_world(f"{fname}_01_L", p0, p1, radius=0.8)
            b2 = b1.add_child_bone_world(f"{fname}_02_L", p1, p2, radius=0.7)
            b3 = b2.add_child_bone_world(f"{fname}_03_L", p2, p3, radius=0.6)
            fingers[fname] = (b1, b2, b3)
            for b in (b1, b2, b3):
                orig_positions[b.name] = (b.world_head.copy(), b.world_tail.copy())

        # Also add a thumb
        t0 = wrist + f_dir * 4.0 - spread * 4.5 + palm_curl * 2.0
        t_dir = (0.7 * f_dir - 0.6 * spread + 0.3 * palm_curl)
        t_dir /= np.linalg.norm(t_dir)
        t1 = t0 + t_dir * 3.5
        t2 = t1 + t_dir * 3.0
        th1 = hand_l.add_child_bone_world("Thumb_01_L", t0, t1, radius=0.9)
        th2 = th1.add_child_bone_world("Thumb_02_L", t1, t2, radius=0.8)

        # 1. BEFORE auto-orientation: verify_rig MUST detect the diagonal digit hinges!
        rep_before = verify_rig(hand_l, bones=hand_l.get_all_bones())
        assert len(rep_before.hinge_warnings) > 0
        assert any("Index_01_L" in w for w in rep_before.hinge_warnings)

        # 2. Run Bone.orient_hand_digits(hand_l, bend_direction=palm_curl)
        deltas = Bone.orient_hand_digits(hand_l, bend_direction=palm_curl)
        assert len(deltas) >= 12

        # All joint world heads & tails MUST be preserved exactly!
        for fname in finger_names:
            for b in fingers[fname]:
                exp_h, exp_t = orig_positions[b.name]
                np.testing.assert_allclose(b.world_head, exp_h, atol=1e-3)
                np.testing.assert_allclose(b.world_tail, exp_t, atol=1e-3)

        # 3. AFTER auto-orientation: verify_rig has ZERO hinge warnings!
        rep_after = verify_rig(hand_l, bones=hand_l.get_all_bones())
        assert rep_after.hinge_warnings == []

        # 4. Pure local +X rotation curls EVERY finger cleanly into the palm (0 deg sideways drift!)
        for fname in finger_names:
            b1 = fingers[fname][0]
            b1.set_pose_offset(60.0, 0.0, 0.0)
            curled_dir = b1.world_tail - b1.world_head
            curled_dir /= np.linalg.norm(curled_dir)
            # Zero sideways/diagonal component along knuckle spread!
            assert abs(float(np.dot(curled_dir, spread))) < 1e-3
            # Positive projection directly into palm_curl!
            assert float(np.dot(curled_dir, palm_curl)) == pytest.approx(np.sin(np.radians(60.0)), abs=1e-3)
        hand_l.reset_pose()

        # 5. PreviewRenderer.align_bone_hinges supports atomic Global Undo/Redo
        # Perturb Index_01_L roll and verify align_bone_hinges + undo/redo
        fingers["Index"][0].align_roll_to_axis(palm_curl, local_axis="X")
        bad_x = fingers["Index"][0].world_rotation_matrix[:, 0].copy()
        renderer = PreviewRenderer(use_opengl=False)
        renderer._current_model = hand_l
        renderer.align_bone_hinges(hand_l)
        fixed_x = fingers["Index"][0].world_rotation_matrix[:, 0].copy()
        assert abs(float(np.dot(fixed_x, spread))) > 0.99
        assert renderer.undo() == "Align Hand Hinges Hand_L"
        np.testing.assert_allclose(fingers["Index"][0].world_rotation_matrix[:, 0], bad_x, atol=1e-4)
        assert renderer.redo() == "Align Hand Hinges Hand_L"
        np.testing.assert_allclose(fingers["Index"][0].world_rotation_matrix[:, 0], fixed_x, atol=1e-4)

    def test_verify_rig_catches_serial_chain_twist_jump_and_orient_chain_hinges_fixes_it(self):
        from cad.core.analysis.anatomy import verify_rig

        b1 = Bone.from_points("Seg_01", [0.0, 0.0, 0.0], [0.0, 0.0, 10.0], roll=0.0)
        b2 = b1.add_child_bone_world("Seg_02", [0.0, 0.0, 10.0], [0.0, -2.0, 20.0], roll=75.0)
        b3 = b2.add_child_bone_world("Seg_03", [0.0, -2.0, 20.0], [0.0, -6.0, 29.0], roll=0.0)

        rep_bad = verify_rig(b1, bones=[b1, b2, b3])
        assert any("twist jump" in w.lower() for w in rep_bad.hinge_warnings)

        Bone.orient_chain_hinges([b1, b2, b3])
        rep_good = verify_rig(b1, bones=[b1, b2, b3])
        assert rep_good.hinge_warnings == []

    def test_local_bone_axes_rendering_in_viewport_and_headless_image(self):
        from cad.core.rendering.camera import FlyingCamera
        from cad.core.rendering.image_renderer import render_scene_to_image

        root = Bone.from_points("Root", [0.0, 0.0, 0.0], [0.0, 0.0, 20.0], radius=2.5)
        child = root.add_child_bone_world("Child", [0.0, 0.0, 20.0], [10.0, 0.0, 30.0], radius=2.0)

        cam = FlyingCamera(eye=[0.0, -60.0, 15.0], target=[5.0, 0.0, 15.0])
        mock_dpg = MagicMock()
        mock_dpg.does_item_exist.return_value = True

        with patch("cad.core.geometry.bone.dpg", mock_dpg):
            root.render_skeleton_overlay(
                camera=cam, view_width=640, view_height=480,
                drawlist_tag="vp", selected_object=None, show_axes=False,
            )
            calls_no_axes = mock_dpg.draw_line.call_count
            mock_dpg.draw_line.reset_mock()

            root.render_skeleton_overlay(
                camera=cam, view_width=640, view_height=480,
                drawlist_tag="vp", selected_object=None, show_axes=True,
            )
            calls_with_axes = mock_dpg.draw_line.call_count

        # 2 bones x 3 RGB axes x 2 lines (shadow + colored) = +12 draw_line calls
        assert calls_with_axes == calls_no_axes + 12

        # Headless image renderer with bone_axes=True draws RGB axis ticks visibly over bone gizmo
        img_plain = render_scene_to_image(root, width=180, height=180, show_bones=True, bone_axes=False)
        img_axes = render_scene_to_image(root, width=180, height=180, show_bones=True, bone_axes=True)
        diff = np.abs(np.asarray(img_axes, dtype=np.int16) - np.asarray(img_plain, dtype=np.int16))
        assert int(np.sum(diff > 10)) > 20


def test_bone_hinge_orientation_mirror_pose_and_rebind():
    from cad.core.primitives import BoxModel

    b0 = Bone.from_points("B0", [0.0, 0.0, 2.0], [0.0, 0.0, 20.0], radius=2.0)
    b1 = b0.add_child_bone_world("B1", [0.0, 0.0, 20.0], [0.0, 0.0, 38.0], radius=1.8)
    b0.align_roll_to_axis([0.0, 1.0, 0.0], local_axis="Y", preserve_children=True)
    b0.align_roll_to_axis([1.0, 0.0, 0.0], local_axis="X", preserve_children=False)
    Bone.orient_chain_hinges([b0, b1])

    with pytest.raises(ValueError):
        b0.set_pose_offset([1.0, 2.0])
    b0.set_pose_offset([10.0, 20.0, 30.0], translation=[1.0, 2.0, 3.0])

    hand = Bone.from_points("Hand_L", [0, 0, 0], [8, 0, 0], radius=1.5)
    for y_i, nm in [(-2.0, "Index"), (0.0, "Middle"), (2.0, "Ring")]:
        p1 = hand.add_child_bone_world(f"{nm}1_L", [8, y_i, 0], [12, y_i, 0], radius=0.5)
        p2 = p1.add_child_bone_world(f"{nm}2_L", [12, y_i, 0], [15, y_i, 0], radius=0.4)
        p2.add_child_bone_world(f"{nm}3_L", [15, y_i, 0], [17, y_i, 0], radius=0.3)
    Bone.orient_hand_digits(hand)
    assert hand.get_barycentric_coordinate([4.0, 0.0, 0.0]) == pytest.approx(0.5, abs=0.1)
    assert 0.0 <= hand.get_skeleton_barycentric_coordinate([4.0, 0.0, 0.0]) <= 1.0
    hand.set_rig_edit_mode(True)
    hand.set_rig_edit_mode(False)

    c_mesh = BoxModel(2, 2, 2, name="RigAccessory")
    hand.attach_mesh(c_mesh)
    assert c_mesh in hand.child_meshes
    assert len(hand.leaf_bones) >= 3
    assert hand.world_rotation_matrix.shape == (3, 3)
    hand.reset_pose(recursive=True)
    assert hand.find_mirror_bone() is None

    assert Bone._mirror_bone_name("") is None
    assert Bone._mirror_bone_name("LeftHand") == "RightHand"
    assert Bone._mirror_bone_name("RightHand") == "LeftHand"
    assert Bone._mirror_bone_name("L_Arm") == "R_Arm"

    root_m = Bone.from_points("Pelvis", [0, 0, 0], [0, 0, 10], radius=2.0)
    bl_ci = root_m.add_child_bone_world("Arm_L", [5, 0, 10], [15, 0, 10], radius=1.5)
    root_m.add_child_bone_world("arm_r", [-5, 0, 10], [-15, 0, 10], radius=1.5)
    assert bl_ci.find_mirror_bone() is not None
    m_sk = BoxModel(20, 6, 12, name="RebindMesh").translate(0, 0, 6)
    root_m.skin(m_sk)
    assert root_m.rebind_skinned_targets(recompute_weights=False) == 1

    z_bone = Bone.from_points("ZeroBone", [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], radius=1.0)
    assert z_bone.is_leaf is True
