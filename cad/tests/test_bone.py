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
