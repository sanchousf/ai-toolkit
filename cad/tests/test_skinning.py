"""
Tests for SkinnedMesh, SkinBinding, and Linear Blend Skinning (LBS).
"""

import math
import numpy as np
import pytest

from cad.core.geometry.bone import Bone
from cad.core.geometry.skinning import (
    SkinBinding,
    SkinMethod,
    SkinnedMesh,
    heatmap_color,
)
from cad.scenes.skinning_demo import create_skinned_cylinder
from cad.core.geometry.object import MeshObject


class TestSkinBindingBasics:
    """Verify bind poses, inverse bind matrices, and weight normalization."""

    def test_skin_binding_identity_at_rest_pose(self):
        b0 = Bone("Root", length=20.0)
        b1 = Bone("Arm", length=20.0)
        b0.add_child_bone(b1, position=[0.0, 0.0, 20.0])

        # Simple rest vertices
        verts = np.array([
            [0.0, 0.0, 5.0],
            [2.0, 0.0, 10.0],
            [0.0, 2.0, 25.0],
            [0.0, 0.0, 35.0],
        ], dtype=np.float32)

        binding = SkinBinding([b0, b1], rest_vertices=verts)

        # In bind pose, deformation must be an exact identity
        deformed = binding.deform_vertices(world_space=True)
        assert np.allclose(deformed, verts, atol=1e-5)

    def test_weight_normalization(self):
        b0 = Bone("B0", length=10.0)
        b1 = Bone("B1", length=10.0)
        b0.add_child_bone(b1, position=[0.0, 0.0, 10.0])

        verts = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 10.0],
            [0.0, 0.0, 15.0],
            [0.0, 0.0, 20.0],
        ], dtype=np.float32)

        # Explicit non-normalized weights
        raw_weights = np.array([
            [5.0, 0.0],
            [4.0, 1.0],
            [2.0, 2.0],
            [1.0, 4.0],
            [0.0, 3.0],
        ], dtype=np.float32)

        binding = SkinBinding([b0, b1], rest_vertices=verts, weights=raw_weights)

        # Every row must sum to 1.0
        row_sums = np.sum(binding.weights, axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-6)
        assert np.isclose(binding.weights[0, 0], 1.0)
        assert np.isclose(binding.weights[4, 1], 1.0)

    def test_auto_distance_weights(self):
        b0 = Bone("Base", length=20.0, radius=3.0)
        b1 = Bone("Top", length=20.0, radius=3.0)
        b0.add_child_bone(b1, position=[0.0, 0.0, 20.0])

        verts = np.array([
            [0.0, 0.0, 2.0],   # Close to Bone 0
            [0.0, 0.0, 38.0],  # Close to Bone 1
        ], dtype=np.float32)

        binding = SkinBinding([b0, b1], rest_vertices=verts)
        w = binding.weights

        assert np.allclose(np.sum(w, axis=1), 1.0)
        # First vertex should be dominated by Bone 0
        assert w[0, 0] > 0.8
        # Second vertex should be dominated by Bone 1
        assert w[1, 1] > 0.8


class TestLinearBlendSkinningDeformation:
    """Verify that bone transformations flex and deform vertices correctly."""

    def test_single_bone_rotation_deformation(self):
        b0 = Bone("Base", length=20.0)
        b1 = Bone("Arm", length=20.0)
        b0.add_child_bone(b1, position=[0.0, 0.0, 20.0])

        verts = np.array([
            [0.0, 0.0, 5.0],   # Rigidly on Bone 0
            [0.0, 0.0, 30.0],  # Rigidly on Bone 1 (local Z=+10 from joint)
        ], dtype=np.float32)

        weights = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
        ], dtype=np.float32)

        mesh = SkinnedMesh(name="TestArm", vertices=verts, bones=[b0, b1], weights=weights)

        # Rotate Bone 1 by 90 degrees around X axis
        b1.rotation_euler = [90.0, 0.0, 0.0]
        mesh.update_skin(world_space=True)

        deformed = mesh.vertices
        # Vertex 0 on Base bone must stay at (0, 0, 5)
        assert np.allclose(deformed[0], [0.0, 0.0, 5.0], atol=1e-4)

        # Vertex 1 was at (0, 0, 30) -> 10 units along +Z from joint (0, 0, 20).
        # Rotated 90 deg around X: Z vector rotates to -Y vector!
        # Expected position: (0, -10, 20)
        assert np.allclose(deformed[1], [0.0, -10.0, 20.0], atol=1e-4)

    def test_smooth_blend_between_joints(self):
        b0 = Bone("B0", length=20.0)
        b1 = Bone("B1", length=20.0)
        b0.add_child_bone(b1, position=[0.0, 0.0, 20.0])

        # Vertex exactly at the joint with 50/50 blend
        verts = np.array([
            [0.0, 0.0, 20.0],  # Joint vertex
            [0.0, 0.0, 30.0],  # Upper arm vertex
        ], dtype=np.float32)

        weights = np.array([
            [0.5, 0.5],
            [0.0, 1.0],
        ], dtype=np.float32)

        mesh = SkinnedMesh(name="Blended", vertices=verts, bones=[b0, b1], weights=weights)

        # Rotate b1 by 90 deg around X
        b1.rotation_euler = [90.0, 0.0, 0.0]
        mesh.update_skin(world_space=True)

        # Joint vertex should be at (0, 0, 20) since it is at the pivot point of b1
        assert np.allclose(mesh.vertices[0], [0.0, 0.0, 20.0], atol=1e-4)
        # Upper vertex rotated to (0, -10, 20)
        assert np.allclose(mesh.vertices[1], [0.0, -10.0, 20.0], atol=1e-4)


class TestWeightVisualization:
    """Verify heatmap and multi-bone vertex/face color calculations."""

    def test_heatmap_color_endpoints(self):
        # 0.0 is pure blue
        assert heatmap_color(0.0) == (0, 0, 255)
        # 1.0 is pure red
        assert heatmap_color(1.0) == (255, 0, 0)
        # 0.5 is green
        assert heatmap_color(0.5)[1] == 255

    def test_face_colors_toggle(self):
        skinned, root_b, bones = create_skinned_cylinder(
            length=30.0, radius=5.0, num_bones=2, radial_segments=8, height_segments=10
        )

        # Default: diffuse material color
        assert not skinned.show_weights
        default_colors = skinned.face_colors
        assert len(default_colors) == len(skinned.faces)

        # Enable weight heatmap
        skinned.show_weights = True
        weight_colors = skinned.face_colors
        assert len(weight_colors) == len(skinned.faces)
        assert weight_colors.shape[1] == 4  # RGBA

        # Changing active bone index updates colors
        skinned.weight_bone_index = 0
        bone0_colors = skinned.face_colors
        skinned.weight_bone_index = 1
        bone1_colors = skinned.face_colors
        # Different bones must produce different heatmaps
        assert not np.array_equal(bone0_colors, bone1_colors)


class TestSkinnedCylinderGenerator:
    """Verify procedural generation of skinned cylindrical limbs."""

    def test_create_skinned_cylinder_properties(self):
        length = 60.0
        radius = 5.0
        num_bones = 3
        mesh, root, bones = create_skinned_cylinder(
            length=length, radius=radius, num_bones=num_bones, radial_segments=12, height_segments=18
        )

        assert isinstance(mesh, SkinnedMesh)
        assert len(bones) == 3
        assert len(mesh.vertices) > 0
        assert len(mesh.faces) > 0
        assert mesh.weights.shape == (len(mesh.vertices), 3)

        # Flex middle bone and verify mesh bounds change
        orig_bounds = np.max(mesh.vertices, axis=0) - np.min(mesh.vertices, axis=0)
        bones[1].rotation_euler = [45.0, 0.0, 0.0]
        mesh.update_skin(world_space=True)
        flexed_bounds = np.max(mesh.vertices, axis=0) - np.min(mesh.vertices, axis=0)

        # Bending the arm increases Y extent
        assert flexed_bounds[1] > orig_bounds[1]


class TestSkinningDemoScene:
    """Verify skinning demo scene construction, accessories, and posing."""

    def test_skinning_demo_accessories_attached(self):
        from cad.scenes.skinning_demo import BoneSkinningDemoScene
        scene = BoneSkinningDemoScene()

        assert scene.shoulder_ring is not None
        assert scene.wrist_band is not None
        assert scene.shoulder_ring in scene.root_bone.children
        # Wrist band is skinned across Wrist_Bone and Hand_Bone in the tentacle section
        assert scene.wrist_band in scene.root_group.children
        assert scene.wrist_band.skin_binding is not None

        # Verify initial model has vertices for accessories + arm + pedestal
        model = scene.get_model()
        v_count_with_acc = len(model.get_vertices())
        assert v_count_with_acc > 1500

        # Toggle accessories off
        scene.show_accessories = False
        scene.construct_model()
        v_count_without_acc = len(scene.get_model().get_vertices())
        assert v_count_without_acc < v_count_with_acc

        # Toggle back on
        scene.show_accessories = True
        scene.construct_model()
        assert len(scene.get_model().get_vertices()) == v_count_with_acc


class TestLambdaSkinningAndBarycentrics:
    """Verify lambda-based vertex and transform skinning and barycentric coordinates."""

    def test_bone_barycentric_coordinates(self):
        root = Bone("Root", length=20.0)
        mid = Bone("Mid", length=30.0)
        root.add_child_bone(mid, position=[0.0, 0.0, 20.0])

        # Test local bone barycentric coordinates on Root (Z from 0 to 20)
        assert np.isclose(root.get_barycentric_coordinate(np.array([0.0, 0.0, 0.0])), 0.0)
        assert np.isclose(root.get_barycentric_coordinate(np.array([0.0, 0.0, 10.0])), 0.5)
        assert np.isclose(root.get_barycentric_coordinate(np.array([0.0, 0.0, 20.0])), 1.0)

        # Test local bone barycentric coordinates on Mid (Z from 20 to 50 in world)
        assert np.isclose(mid.get_barycentric_coordinate(np.array([0.0, 0.0, 20.0])), 0.0)
        assert np.isclose(mid.get_barycentric_coordinate(np.array([0.0, 0.0, 35.0])), 0.5)
        assert np.isclose(mid.get_barycentric_coordinate(np.array([0.0, 0.0, 50.0])), 1.0)

        # Test skeleton barycentric coordinate u across total length 50 (20 + 30)
        assert np.isclose(root.get_skeleton_barycentric_coordinate(np.array([0.0, 0.0, 0.0])), 0.0)
        assert np.isclose(root.get_skeleton_barycentric_coordinate(np.array([0.0, 0.0, 20.0])), 20.0 / 50.0)
        assert np.isclose(root.get_skeleton_barycentric_coordinate(np.array([0.0, 0.0, 35.0])), 35.0 / 50.0)
        assert np.isclose(root.get_skeleton_barycentric_coordinate(np.array([0.0, 0.0, 50.0])), 1.0)

    def test_vertex_skinning_with_3arg_lambda(self):
        b0 = Bone("B0", length=20.0)
        b1 = Bone("B1", length=20.0)
        b0.add_child_bone(b1, position=[0.0, 0.0, 20.0])

        verts = np.array([
            [0.0, 0.0, 5.0],   # Bone 0 domain
            [0.0, 0.0, 35.0],  # Bone 1 domain
        ], dtype=np.float32)

        mesh = MeshObject("TestMesh", vertices=verts)
        # Lambda taking (idx, pos, bone)
        b0.skin(
            mesh,
            bones=[b0, b1],
            weight_fn=lambda idx, pos, bone: 1.0 if (pos[2] < 20.0 and bone.name == "B0") or (pos[2] >= 20.0 and bone.name == "B1") else 0.0
        )

        assert mesh.weights is not None
        assert np.allclose(mesh.weights[0], [1.0, 0.0])
        assert np.allclose(mesh.weights[1], [0.0, 1.0])

        # Rotate b1 by 90 deg around X and deform
        b1.rotation_euler = [90.0, 0.0, 0.0]
        mesh.update_skin(world_space=True)

        assert np.allclose(mesh.vertices[0], [0.0, 0.0, 5.0], atol=1e-4)
        # Vertex 1 at Z=35 is 15 units above pivot (0,0,20), rotated 90 deg -> (0, -15, 20)
        assert np.allclose(mesh.vertices[1], [0.0, -15.0, 20.0], atol=1e-4)

    def test_vertex_skinning_with_barycentric_lambda(self):
        b0 = Bone("Root", length=50.0)
        b1 = Bone("Tip", length=50.0)
        b0.add_child_bone(b1, position=[0.0, 0.0, 50.0])

        verts = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 50.0],
            [0.0, 0.0, 100.0],
        ], dtype=np.float32)

        mesh = MeshObject("BarycentricMesh", vertices=verts)

        # Lambda using barycentric coordinate along each bone
        b0.skin(
            mesh,
            bones=[b0, b1],
            weight_fn=lambda idx, pos, bone, barycentric: (
                max(0.0, 1.0 - barycentric) if bone.name == "Root" else max(0.0, barycentric)
            )
        )

        assert mesh.weights is not None
        # Vertex 0 at root head has barycentric=0 on Root -> 1.0 on Root
        assert mesh.weights[0, 0] > 0.9
        # Vertex 2 at tip tail has barycentric=1 on Tip -> 1.0 on Tip
        assert mesh.weights[2, 1] > 0.9

    def test_transform_skinning_with_lambda(self):
        b0 = Bone("Shoulder", length=25.0)
        b1 = Bone("Elbow", length=25.0)
        b0.add_child_bone(b1, position=[0.0, 0.0, 25.0])

        # Accessory placed rigidly at the elbow
        accessory = MeshObject("Pauldron")
        accessory.position = [0.0, 0.0, 25.0]

        # Transform skinning lambda: follows Elbow bone 100%
        b0.skin(
            accessory,
            bones=[b0, b1],
            transform_fn=lambda bone, object_pos, barycentric: 1.0 if bone.name == "Elbow" else 0.0
        )

        assert accessory.skin_binding.transform_weights is not None
        assert np.allclose(accessory.skin_binding.transform_weights, [0.0, 1.0])

        # Rotate shoulder by 90 deg around X
        b0.rotation_euler = [90.0, 0.0, 0.0]
        accessory.update_skin()

        # Elbow pivot (0, 0, 25) rotates around origin to (0, -25, 0)
        assert np.allclose(accessory.world_transform_matrix[:3, 3], [0.0, -25.0, 0.0], atol=1e-4)

    def test_skinned_mesh_backward_compatibility(self):
        from cad.core.geometry.skinning import SkinnedMesh
        assert SkinnedMesh is MeshObject

        b0 = Bone("B0", length=10.0)
        # Verify direct mesh.skin() method
        mesh = MeshObject("DirectSkin", vertices=np.array([[0.0, 0.0, 5.0]]))
        binding = mesh.skin(b0, weight_fn=lambda bone: 1.0)
        assert mesh.skin_binding is binding
        assert mesh.weights.shape == (1, 1)

        # Reset pose
        mesh.reset_pose()
        assert np.allclose(mesh.vertices, [[0.0, 0.0, 5.0]])

    def test_automatic_reactive_deformation_on_get_vertices(self):
        """Verify that posing bones automatically deforms vertices on query without manual update_skin calls."""
        from cad.core.primitives import CylinderModel
        b0 = Bone('Root', length=20.0)
        b1 = Bone('Mid', length=20.0)
        b0.add_child_bone(b1, position=[0.0, 0.0, 20.0])

        cyl = CylinderModel(radius=5.0, height=40.0)
        b0.attach_mesh(cyl)
        b0.skin(cyl)

        # In rest pose: Z spans [0, 40], Y spans [-5, 5]
        v0 = cyl.get_vertices(b0.world_transform_matrix)
        assert np.isclose(v0[:, 2].min(), 0.0)
        assert np.isclose(v0[:, 2].max(), 40.0)

        # Pose bone Mid by 90 deg around X: vertices must automatically deform on query
        b1.rotation_euler = [90.0, 0.0, 0.0]
        v1 = cyl.get_vertices(b0.world_transform_matrix)
        assert v1[:, 1].min() < -15.0
        assert v1[:, 2].max() < 30.0


class TestCommonSkinningVisualizationSettings:
    """Verify common Visualization settings: skeleton gizmos toggle and skinning heatmap mode."""

    def test_preview_renderer_show_skeleton_gizmos(self):
        from cad.core.rendering.preview import PreviewRenderer
        renderer = PreviewRenderer(width=300, height=200)
        assert hasattr(renderer, "show_skeleton_gizmos")
        assert renderer.show_skeleton_gizmos is True

        b = Bone("TestBone", length=25.0)
        # When show_skeleton_gizmos is False, draw_gizmos skips cleanly
        renderer.show_skeleton_gizmos = False
        renderer.draw_gizmos(b)
        renderer.show_skeleton_gizmos = True

    def test_global_skinning_heatmap_render_mode(self):
        from unittest.mock import patch, MagicMock
        from cad.core.rendering.preview import PreviewRenderer
        from cad.core.geometry.object_group import ObjectGroup

        b0 = Bone("RootBone", length=20.0)
        b1 = Bone("TipBone", length=20.0)
        b0.add_child_bone(b1, position=[0.0, 0.0, 20.0])

        verts = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,20],[1,0,20],[0,1,20]], dtype=np.float32)
        faces = np.array([[0,1,2],[3,4,5]], dtype=np.int32)
        mesh = MeshObject("SkinnedSubject", vertices=verts, faces=faces)
        b0.skin(mesh, bones=[b0, b1])

        group = ObjectGroup("World")
        group.add(b0)
        group.add(mesh)

        renderer = PreviewRenderer(width=300, height=200)
        renderer.gizmo.enabled = False
        renderer.show_grid = False
        with patch("cad.core.rendering.preview.dpg") as mock_dpg:
            mock_dpg.does_item_exist.return_value = False
            mock_dpg.get_mouse_pos.return_value = (0.0, 0.0)
            mock_dpg.is_mouse_button_down.return_value = False
            mock_dpg.is_dearpygui_running.return_value = True
            renderer.render_mode = "Shaded + Wireframe"
            renderer.update_and_render(group)
            assert mesh.show_weights is False

            # Switch to Skinning Heatmap
            renderer.render_mode = "Skinning Heatmap"
            renderer.update_and_render(group)
            assert mesh.show_weights is True
            assert mesh.weight_bone_index is None

            # Select TipBone: should automatically visualize TipBone's heatmap (index 1)
            renderer.selected_object = b1
            renderer.update_and_render(group)
            assert mesh.show_weights is True
            assert mesh.weight_bone_index == 1

            # Select RootBone: should visualize RootBone's heatmap (index 0)
            renderer.selected_object = b0
            renderer.update_and_render(group)
            assert mesh.show_weights is True
            assert mesh.weight_bone_index == 0

            # Clear selection: reverts to multi-bone blend
            renderer.selected_object = None
            renderer.update_and_render(group)
            assert mesh.show_weights is True
            assert mesh.weight_bone_index is None

            # Switch back to Shaded: weights should deactivate
            renderer.render_mode = "Shaded + Wireframe"
            renderer.update_and_render(group)
            assert mesh.show_weights is False

    def test_demo_scene_default_render_mode(self):
        from cad.scenes.skinning_demo import BoneSkinningDemoScene
        scene = BoneSkinningDemoScene()
        assert getattr(scene, "default_render_mode", "") == "Skinning Heatmap"


class TestSkinningDemoAnimationAndSelection:
    """Verify animation stability, tree node click persistence, and bounding box accuracy."""

    def test_skinning_demo_model_reuse_during_animation(self):
        from cad.scenes.skinning_demo import BoneSkinningDemoScene
        from cad.core.geometry.object_group import ObjectGroup

        scene = BoneSkinningDemoScene()
        initial_model = scene.get_model()
        initial_id = id(initial_model)
        initial_version = initial_model.structure_version

        scene.animate_rig = True
        for _ in range(5):
            m = scene.get_model()
            assert id(m) == initial_id
            assert len(m.children) == 6
            assert scene.skinned_arm in m.children
            assert scene.elbow_flex_guard in m.children
            assert scene.wrist_band in m.children
            assert scene.tentacle_watch in m.children

        # Root structure version must not continuously increment on animation frames
        assert initial_model.structure_version == initial_version

    def test_bone_bounding_box_and_head_position(self):
        b = Bone("Shoulder", length=25.0, radius=2.5)
        min_xyz, max_xyz, size_xyz = b.bounding_box
        assert not np.all(size_xyz == 0.0)
        assert size_xyz[2] >= 25.0
        assert hasattr(b, "head_world_position")
        assert np.allclose(b.head_world_position, [0.0, 0.0, 0.0])

    def test_skinned_arm_bounding_box_animates(self):
        from cad.scenes.skinning_demo import BoneSkinningDemoScene

        scene = BoneSkinningDemoScene()
        scene.animate_rig = False
        
        # Test across two distinct poses
        scene.elbow_bend = 0.0
        scene.shoulder_pitch = 0.0
        scene.shoulder_yaw = 0.0
        scene.wrist_pitch = 0.0
        scene.construct_model()
        bbox_straight = scene.skinned_arm.bounding_box

        scene.elbow_bend = 90.0
        scene.construct_model()
        bbox_bent = scene.skinned_arm.bounding_box

        # Straight arm has higher max Z and less negative Y
        assert bbox_straight[1][2] > bbox_bent[1][2]
        assert bbox_bent[0][1] < bbox_straight[0][1]

    def test_elbow_flex_guard_skinning_and_deformation(self):
        """Verify the accessory flex guard is skinned across the elbow and flexes with the arm."""
        from cad.scenes.skinning_demo import BoneSkinningDemoScene

        scene = BoneSkinningDemoScene()
        guard = scene.elbow_flex_guard
        assert guard is not None
        assert guard.skin_binding is not None
        assert guard.name == "Elbow_Flex_Guard"

        # Must be blended between Shoulder_Bone and Elbow_Bone
        w = guard.skin_binding.weights
        assert np.any(w[:, 0] > 0.05), "Shoulder_Bone should influence the lower guard vertices"
        assert np.any(w[:, 1] > 0.05), "Elbow_Bone should influence the upper guard vertices"
        assert np.allclose(np.sum(w, axis=1), 1.0), "Guard weights must be normalized to 1.0"

        # Straight pose
        scene.elbow_bend = 0.0
        scene.shoulder_pitch = 0.0
        scene.shoulder_yaw = 0.0
        scene.wrist_pitch = 0.0
        scene.construct_model()
        v_straight = guard.get_vertices().copy()
        bbox_straight = guard.bounding_box

        # Flexed pose
        scene.elbow_bend = 60.0
        scene.construct_model()
        v_flexed = guard.get_vertices().copy()
        bbox_flexed = guard.bounding_box

        # Vertices and bounding box must deform when the elbow bends
        disp = np.linalg.norm(v_flexed - v_straight, axis=1)
        assert np.mean(disp) > 1.0, "Guard mesh must visibly deform with the flexing elbow"
        assert bbox_straight[1][2] != bbox_flexed[1][2]

        # Visibility toggle test
        scene.show_accessories = False
        scene.construct_model()
        assert guard.visible is False
        scene.show_accessories = True
        scene.construct_model()
        assert guard.visible is True

    def test_tentacle_watch_transform_skinning(self):
        """Verify the rigid watch box uses transform skinning (no vertex deformation) across the tentacle."""
        from cad.scenes.skinning_demo import BoneSkinningDemoScene

        scene = BoneSkinningDemoScene()
        watch = scene.tentacle_watch
        assert watch is not None
        assert watch.name == "Tentacle_Watch_Module"
        assert watch.skin_binding is not None

        # Must have transform_weights, but NO vertex weights (strictly rigid geometry)
        assert watch.skin_binding.transform_weights is not None
        assert watch.skin_binding.weights is None
        tw = watch.skin_binding.transform_weights
        assert tw[2] > 0.3, "Wrist_Bone must influence the watch module"
        assert tw[3] > 0.3, "Hand_Bone must influence the watch module"
        assert np.isclose(np.sum(tw), 1.0), "Transform weights must sum to 1.0"

        # In Rest Pose
        scene.set_pose_preset("Rest Pose")
        scene.construct_model()
        watch.update_skin()
        p0 = watch.position.copy()
        r0 = watch.rotation_euler.copy()

        # Bend tentacle (Wrist & Hand)
        scene.wrist_pitch = 30.0
        scene.hand_pitch = 45.0
        scene.hand_yaw = -25.0
        scene.construct_model()
        watch.update_skin()
        p1 = watch.position.copy()
        r1 = watch.rotation_euler.copy()

        # Position and rotation must change dynamically
        assert not np.allclose(p0, p1, atol=1.0), "Watch position must follow tentacle motion"
        assert not np.allclose(r0, r1, atol=1.0), "Watch rotation must follow tentacle curvature"

        # Verify geometry remains strictly rigid: local rest vertices never deformed
        assert np.allclose(watch._vertices, watch.rest_vertices)

        # Visibility toggle test
        scene.show_accessories = False
        scene.construct_model()
        assert watch.visible is False
        scene.show_accessories = True
        scene.construct_model()
        assert watch.visible is True

    def test_wrist_energy_band_accounts_for_hand_movement(self):
        """Verify Wrist_Energy_Band deforms when Hand_Bone rotates, proving it is not rigidly locked to Wrist_Bone."""
        from cad.scenes.skinning_demo import BoneSkinningDemoScene

        scene = BoneSkinningDemoScene()
        band = scene.wrist_band
        assert band is not None
        assert band.skin_binding is not None
        assert band.name == "Wrist_Energy_Band"

        # In Rest Pose
        scene.set_pose_preset("Rest Pose")
        scene.construct_model()
        v_rest = band.get_vertices().copy()

        # Rotate ONLY Hand_Bone (wrist remains at 0)
        scene.hand_pitch = 45.0
        scene.hand_yaw = 30.0
        scene.construct_model()
        v_moved = band.get_vertices().copy()

        # Displacement must be non-zero since wrist band is skinned at z=55 where Hand_Bone has influence
        disp = np.linalg.norm(v_moved - v_rest, axis=1)
        assert np.max(disp) > 0.5, f"Wrist energy band must deform when hand moves, max disp={np.max(disp)}"

    def test_tentacle_watch_parallel_to_mesh_surface(self):
        """Verify Tentacle_Watch_Module's local normal strictly aligns with the deforming mesh surface normal."""
        from cad.scenes.skinning_demo import BoneSkinningDemoScene

        scene = BoneSkinningDemoScene()
        watch = scene.tentacle_watch
        assert watch is not None

        # Test across multiple poses including extreme tentacle bends
        for preset in ["Rest Pose", "S-Curve Wave", "Curled Arm (120°)"]:
            scene.set_pose_preset(preset)
            scene.construct_model()

            # Normal vector of the watch module (column 0 of transform_matrix)
            watch_normal = watch.transform_matrix[:3, 0]
            assert np.isclose(np.linalg.norm(watch_normal), 1.0, atol=1e-3)

            # Reconstruct mesh surface normal at the attachment ring
            v_arm = scene.skinned_arm.get_vertices()
            h = 33
            ri = 0
            rad_segs = 24
            idx_c = h * rad_segs + ri
            idx_next_z = (h + 1) * rad_segs + ri
            idx_prev_z = (h - 1) * rad_segs + ri
            idx_next_th = h * rad_segs + (ri + 1) % rad_segs
            idx_prev_th = h * rad_segs + (ri - 1) % rad_segs

            t_spine = v_arm[idx_next_z] - v_arm[idx_prev_z]
            t_spine /= np.linalg.norm(t_spine)
            b_circ = v_arm[idx_next_th] - v_arm[idx_prev_th]
            b_circ /= np.linalg.norm(b_circ)
            n_surf = np.cross(b_circ, t_spine)
            n_surf /= np.linalg.norm(n_surf)

            alignment = float(np.dot(watch_normal, n_surf))
            assert alignment > 0.99, f"Watch normal must stay strictly parallel to mesh surface normal, got {alignment}"

    def test_skinning_deform_transform_nlerp_and_slerp(self):
        """Verify deform_transform produces pure rotations with det=1.0 and no scale distortion using NLERP and SLERP."""
        from cad.core.geometry.bone import Bone
        from cad.core.primitives import BoxModel

        b0 = Bone("Bone0", length=20.0)
        b1 = Bone("Bone1", length=20.0)
        b0.add_child_bone(b1, position=[0.0, 0.0, 20.0])

        box = BoxModel(2.0, 2.0, 2.0)
        box.position = np.array([0.0, 0.0, 10.0], dtype=np.float32)

        # Bind box with 50% bone0 and 50% bone1 weights
        binding = b0.skin(box, transform_weights=[0.5, 0.5])

        # Rotate Bone1 by 60 deg around X and 45 deg around Y
        b1.rotation_euler = [60.0, 45.0, 0.0]

        mat_nlerp = binding.deform_transform(box, method="nlerp")
        mat_slerp = binding.deform_transform(box, method="slerp")

        # Both must produce valid 4x4 matrices with pure SO(3) rotations
        for mat in [mat_nlerp, mat_slerp]:
            R = mat[:3, :3]
            det = float(np.linalg.det(R))
            assert np.isclose(det, 1.0, atol=1e-4), f"Determinant must be 1.0, got {det}"
            # Columns must be unit length and orthogonal
            scales = np.linalg.norm(R, axis=0)
            np.testing.assert_allclose(scales, [1.0, 1.0, 1.0], atol=1e-4)
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-4)

        # NLERP and SLERP should closely match for 2-bone interpolation
        np.testing.assert_allclose(mat_nlerp, mat_slerp, atol=1e-2)

    def test_dual_quaternion_skinning_prevents_candy_wrapper_collapse(self):
        """Verify DQS preserves 100% volume during 180° twist, while classic linear LBS collapses."""
        from cad.core.geometry.bone import Bone
        from cad.core.geometry.skinning import SkinBinding, SkinMethod
        from cad.core.geometry.object import MeshObject

        # Create a ring of vertices in XY plane at radius 5.0
        angles = np.linspace(0, 2 * math.pi, 24, endpoint=False)
        ring_verts = np.column_stack([5.0 * np.cos(angles), 5.0 * np.sin(angles), np.zeros(24)]).astype(np.float32)

        mesh = MeshObject(vertices=ring_verts)

        b0 = Bone("Base", length=20.0)
        b1 = Bone("Tip", length=20.0)
        b0.add_child_bone(b1, position=[0.0, 0.0, 20.0])

        # 50/50 blend between base and tip
        weights = np.column_stack([np.full(24, 0.5), np.full(24, 0.5)]).astype(np.float32)
        binding = SkinBinding(bones=[b0, b1], target_mesh=mesh, weights=weights)

        # Twist Tip bone by 180° around Z
        b1.rotation_euler = [0.0, 0.0, 180.0]

        # 1. Dual Quaternion Skinning (DQS)
        v_dqs = binding.deform_vertices(method=SkinMethod.DUAL_QUATERNION)
        radius_dqs = float(np.mean(np.linalg.norm(v_dqs[:, :2], axis=1)))

        # 2. Classic Linear Blend Skinning (LBS)
        v_lbs = binding.deform_vertices(method=SkinMethod.CLASSIC_LINEAR)
        radius_lbs = float(np.mean(np.linalg.norm(v_lbs[:, :2], axis=1)))

        # DQS must preserve 100% radius (5.0 mm), while LBS collapses to near 0
        assert np.isclose(radius_dqs, 5.0, atol=1e-3), f"DQS radius must be 5.0 mm, got {radius_dqs}"
        assert radius_lbs < 0.01, f"LBS must collapse under 180° twist, got {radius_lbs}"


class TestAutomaticSkinningOnBoneMoveAndObjectGroupPropagation:
    """Verify automatic reactive skinning on bone movement and ObjectGroup propagation."""

    def test_bone_movement_automatically_updates_vertex_skinning(self):
        from cad.core.geometry.bone import Bone
        from cad.core.geometry.object import MeshObject

        b0 = Bone("Bone0", length=20.0)
        b1 = Bone("Bone1", length=20.0)
        b0.add_child_bone(b1, position=[0.0, 0.0, 20.0])

        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 20], [1, 0, 20], [0, 1, 20]], dtype=np.float32)
        faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
        mesh = MeshObject("SkinnedMesh", vertices=verts, faces=faces)

        b0.skin(mesh, bones=[b0, b1])
        v_rest = mesh.vertices.copy()

        # Rotate b1 without calling update_skin()
        b1.rotation_euler = [90.0, 0.0, 0.0]

        # mesh.vertices must have updated automatically
        v_deformed = mesh.vertices
        assert not np.allclose(v_rest, v_deformed), "mesh.vertices must update automatically when bone moves"

    def test_bone_movement_automatically_updates_transform_skinning(self):
        from cad.core.geometry.bone import Bone
        from cad.core.primitives import BoxModel

        b0 = Bone("Bone0", length=20.0)
        b1 = Bone("Bone1", length=20.0)
        b0.add_child_bone(b1, position=[0.0, 0.0, 20.0])

        box = BoxModel(2.0, 2.0, 2.0)
        box.position = np.array([0.0, 0.0, 10.0], dtype=np.float32)
        b0.skin(box, transform_weights=[0.5, 0.5])
        p_rest = box.position.copy()

        # Rotate b1 without calling update_skin()
        b1.rotation_euler = [90.0, 0.0, 0.0]

        # box.position must have updated automatically
        p_deformed = box.position
        assert not np.allclose(p_rest, p_deformed), "box.position must update automatically when bone moves"

    def test_parent_bone_movement_propagates_to_descendant_skinned_targets(self):
        from cad.core.geometry.bone import Bone
        from cad.core.geometry.object import MeshObject

        b0 = Bone("Root", length=15.0)
        b1 = Bone("Mid", length=15.0)
        b2 = Bone("End", length=15.0)
        b0.add_child_bone(b1, position=[0.0, 0.0, 15.0])
        b1.add_child_bone(b2, position=[0.0, 0.0, 15.0])

        verts = np.array([[0, 0, 30], [2, 0, 30], [0, 2, 30]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        mesh = MeshObject("TipMesh", vertices=verts, faces=faces)

        # Skinned strictly to leaf bone b2
        b0.skin(mesh, bones=[b2], weights=np.ones((3, 1), dtype=np.float32))
        v_rest = mesh.vertices.copy()

        # Rotate root bone b0
        b0.rotation_euler = [45.0, 0.0, 0.0]

        # Tip mesh must automatically deform because b0 moved b2 in world space
        v_deformed = mesh.vertices
        assert not np.allclose(v_rest, v_deformed), "Parent bone motion must update targets skinned to descendant bones"

    def test_object_group_update_skin_propagates_to_all_children(self):
        from cad.core.geometry.bone import Bone
        from cad.core.geometry.object import MeshObject
        from cad.core.geometry.object_group import ObjectGroup

        b0 = Bone("Bone0", length=20.0)
        b1 = Bone("Bone1", length=20.0)
        b0.add_child_bone(b1, position=[0.0, 0.0, 20.0])

        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        mesh1 = MeshObject("Mesh1", vertices=verts.copy(), faces=faces.copy())
        mesh2 = MeshObject("Mesh2", vertices=verts.copy(), faces=faces.copy())

        b0.skin(mesh1, bones=[b0, b1])
        b0.skin(mesh2, bones=[b0, b1])

        subgroup = ObjectGroup("SubGroup")
        subgroup.add(mesh2)

        root_group = ObjectGroup("RootGroup")
        root_group.add(mesh1)
        root_group.add(subgroup)

        # Calling update_skin on root_group propagates to mesh1 and mesh2 (in subgroup)
        root_group.update_skin()
        assert mesh1._vertices is not None
        assert mesh2._vertices is not None

    def test_object_group_reset_pose_propagates_to_all_children(self):
        from cad.core.geometry.bone import Bone
        from cad.core.geometry.object import MeshObject
        from cad.core.geometry.object_group import ObjectGroup

        b0 = Bone("Bone0", length=20.0)
        b1 = Bone("Bone1", length=20.0)
        b0.add_child_bone(b1, position=[0.0, 0.0, 20.0])

        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        mesh = MeshObject("Mesh", vertices=verts, faces=faces)
        b0.skin(mesh, bones=[b0, b1])

        v_rest = mesh.rest_vertices.copy()
        b1.rotation_euler = [90.0, 0.0, 0.0]
        assert not np.allclose(mesh.vertices, v_rest)

        group = ObjectGroup("Group")
        group.add(mesh)

        # reset_pose on group must reset mesh to rest pose
        group.reset_pose()
        assert np.allclose(mesh.vertices, v_rest), "ObjectGroup.reset_pose must propagate to children"


class TestComputeBoneWeights:
    """Tests for vectorized anatomical & geodesic compute_bone_weights helper."""

    def test_distance_weights_side_isolation_and_max_influences(self):
        """isolate_sides prevents _L/_R weight bleeding across symmetry plane and respects max_influences."""
        from cad.core.geometry.bone import Bone
        from cad.core.geometry.skinning import compute_bone_weights

        spine = Bone.from_points("Spine", [0.0, 0.0, 0.0], [0.0, 0.0, 40.0])
        arm_l = Bone.from_points("Arm_L", [5.0, 0.0, 35.0], [20.0, 0.0, 15.0], parent=spine)
        arm_r = Bone.from_points("Arm_R", [-5.0, 0.0, 35.0], [-20.0, 0.0, 15.0], parent=spine)
        leg_l = Bone.from_points("Leg_L", [5.0, 0.0, 0.0], [5.0, 0.0, -30.0], parent=spine)
        leg_r = Bone.from_points("Leg_R", [-5.0, 0.0, 0.0], [-5.0, 0.0, -30.0], parent=spine)
        bones = [spine, arm_l, arm_r, leg_l, leg_r]

        # Test vertices strictly on right side (-X), left side (+X), and midline
        pts = np.array([
            [18.0, 0.0, 20.0],   # Left arm
            [-18.0, 0.0, 20.0],  # Right arm
            [5.0, 0.0, -20.0],   # Left leg
            [-5.0, 0.0, -20.0],  # Right leg
            [0.0, 0.0, 20.0],    # Midline spine
        ], dtype=np.float32)

        W = compute_bone_weights(pts, bones, method="distance", power=4.0, max_influences=2, isolate_sides=True)
        assert W.shape == (5, 5)
        assert W.dtype == np.float32
        np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1e-5)
        assert np.all((W > 0).sum(axis=1) <= 2)

        # Left-side vertices must have zero weight on _R bones (indices 2, 4)
        assert W[0, 2] == 0.0 and W[0, 4] == 0.0
        assert W[2, 2] == 0.0 and W[2, 4] == 0.0
        # Right-side vertices must have zero weight on _L bones (indices 1, 3)
        assert W[1, 1] == 0.0 and W[1, 3] == 0.0
        assert W[3, 1] == 0.0 and W[3, 3] == 0.0
        # Dominant bone matches each vertex's region
        assert int(np.argmax(W[0])) == 1  # Arm_L
        assert int(np.argmax(W[1])) == 2  # Arm_R
        assert int(np.argmax(W[4])) == 0  # Spine

    def test_geodesic_weights_prevent_cross_finger_bleed(self):
        """Geodesic surface distance prevents adjacent fingers separated by a narrow gap from bleeding."""
        from cad.core.geometry.bone import Bone
        from cad.core.geometry.object import MeshObject
        from cad.core.geometry.skinning import compute_bone_weights

        # Build a U-shaped two-finger strip mesh:
        # Finger A runs along X=-2 from Z=0..30, Finger B runs along X=+2 from Z=0..30,
        # connected ONLY across the bottom palm edge at Z=0 (air gap = 4mm vs geodesic path ~64mm).
        n_steps = 16
        zs = np.linspace(0.0, 30.0, n_steps)
        verts = []
        # Finger A strip (y=0 and y=1): indices 0..2*n_steps-1
        for z in zs:
            verts.append([-2.0, 0.0, z])
            verts.append([-2.0, 1.0, z])
        # Finger B strip (y=0 and y=1): indices 2*n_steps..4*n_steps-1
        off_b = 2 * n_steps
        for z in zs:
            verts.append([2.0, 0.0, z])
            verts.append([2.0, 1.0, z])

        faces = []
        for i in range(n_steps - 1):
            a0, a1, a2, a3 = 2 * i, 2 * i + 1, 2 * (i + 1), 2 * (i + 1) + 1
            faces.extend([[a0, a1, a2], [a1, a3, a2]])
            b0, b1, b2, b3 = off_b + 2 * i, off_b + 2 * i + 1, off_b + 2 * (i + 1), off_b + 2 * (i + 1) + 1
            faces.extend([[b0, b1, b2], [b1, b3, b2]])
        # Connect palm bridge only at Z=0 (indices 0,1 <-> off_b, off_b+1)
        faces.extend([[0, 1, off_b], [1, off_b + 1, off_b]])

        hand_mesh = MeshObject(
            "TwoFingers",
            vertices=np.array(verts, dtype=np.float32),
            faces=np.array(faces, dtype=np.int32),
        )
        finger_a = Bone.from_points("Index_L", [-2.0, 0.5, 2.0], [-2.0, 0.5, 28.0], radius=1.0)
        finger_b = Bone.from_points("Middle_L", [2.0, 0.5, 2.0], [2.0, 0.5, 28.0], radius=1.0)

        W_euclid = compute_bone_weights(
            hand_mesh, [finger_a, finger_b], method="distance", power=2.0, isolate_sides=False
        )
        W_geo = compute_bone_weights(
            hand_mesh, [finger_a, finger_b], method="geodesic", power=2.0, isolate_sides=False, smooth_iters=1
        )

        # At tip of Finger A (index 2*(n_steps-1)), geodesic must have FAR less bleed from Finger B than Euclidean
        tip_a = 2 * (n_steps - 1)
        assert W_geo[tip_a, 0] > 0.98
        assert W_geo[tip_a, 1] < 0.02
        assert W_geo[tip_a, 1] < W_euclid[tip_a, 1]

    def test_region_masks_and_bone_radii_with_skin_binding(self):
        """region_masks and bone_radii restrict weights cleanly and bind with dual_quaternion."""
        from cad.scene import Bone, BoxModel, compute_bone_weights

        head = Bone.from_points("Head", [0.0, 0.0, 0.0], [0.0, 0.0, 20.0])
        eye = head.add_child_bone_world("Eye_L", [4.0, -8.0, 12.0], [4.0, -11.0, 12.0], radius=2.0)

        mesh = BoxModel(20.0, 20.0, 20.0)
        verts = mesh.get_vertices()
        eye_mask = (verts[:, 0] > 0.0) & (verts[:, 1] < 0.0) & (verts[:, 2] > 5.0)

        W = compute_bone_weights(
            mesh,
            [head, eye],
            method="distance",
            isolate_sides=False,
            region_masks={"Eye_L": eye_mask},
            bone_radii={"Eye_L": 25.0},
        )
        # Vertices outside eye_mask must have strictly 0 weight on Eye_L
        assert np.all(W[~eye_mask, 1] == 0.0)
        assert np.all(W[eye_mask, 1] > 0.0)

        binding = head.skin(mesh, bones=[head, eye], weights=W, skin_method="dual_quaternion")
        assert binding.weights.shape == (len(verts), 2)
        eye.set_pose_offset(20.0, 0.0, 0.0)
        deformed = mesh.get_vertices()
        np.testing.assert_allclose(deformed[~eye_mask], verts[~eye_mask], atol=1e-4)


def test_skinning_linear_axis_weights_lambdas_and_fallbacks():
    from cad.core.geometry.bone import Bone
    from cad.core.geometry.object import MeshObject
    from cad.core.geometry.skinning import (
        SkinBinding,
        SkinMethod,
        compile_transform_lambda,
        compile_weight_lambda,
        compute_bone_weights,
    )
    from cad.core.primitives import BoxModel, CylinderModel

    cyl = CylinderModel(radius=4.0, height=30.0)
    b1 = Bone(name="B1", length=15.0)
    b2 = Bone(name="B2", length=15.0)
    b2.position = [0.0, 0.0, 15.0]
    b1.add(b2)
    binding = SkinBinding(bones=[b1, b2], target_mesh=cyl)

    w = binding.auto_compute_axis_weights(axis=2, joint_positions=[0.0, 15.0])
    assert w.shape == (len(cyl.local_vertices), 2)
    assert np.allclose(np.sum(w, axis=1), 1.0, atol=1e-4)
    with pytest.raises(ValueError):
        binding.auto_compute_axis_weights(axis=2, joint_positions=[0.0])

    bm = binding.bind_matrices
    assert len(bm) == 2
    binding.bind_matrices = bm
    assert len(binding.inverse_bind_matrices) == 2
    assert binding.mesh_bind_matrix.shape == (4, 4)

    # Region masks, bone_radii, smoothing, LBS, rebind_pose, empty mesh
    mesh = CylinderModel(radius=6.0, height=40.0, name="Limb").translate(0.0, 0.0, 20.0)
    b0 = Bone.from_points("B0", [0.0, 0.0, 2.0], [0.0, 0.0, 20.0], radius=2.0)
    b1c = b0.add_child_bone_world("B1c", [0.0, 0.0, 20.0], [0.0, 0.0, 38.0], radius=1.8)
    v = mesh.get_vertices()
    masks = {"B0": v[:, 2] <= 22.0, "B1c": v[:, 2] >= 18.0}
    w2 = compute_bone_weights(
        mesh, [b0, b1c], method="geodesic", bone_radii={"B0": 8.0, "B1c": 6.0},
        region_masks=masks, smooth_iters=2,
    )
    assert w2.shape == (len(v), 2)
    binding2 = b0.skin(mesh, bones=[b0, b1c], weights=w2, skin_method=SkinMethod.CLASSIC_LINEAR)
    b1c.set_pose_offset(20.0, 0.0, 0.0)
    assert len(mesh.get_vertices()) == len(v)
    binding2.rebind_pose(recompute_weights=True, capture_current_mesh=True)

    empty = MeshObject(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3)), name="Empty")
    assert compute_bone_weights(empty, [b0], method="distance").shape == (0, 1)
    with pytest.raises(ValueError):
        compute_bone_weights(mesh, [], method="distance")

    for fn in (
        lambda **kw: 1.0,
        lambda a: 1.0,
        lambda a, b: 1.0,
        lambda a, b, c: 1.0,
        lambda a, b, c, d: 1.0,
        lambda a, b, c, d, e: 1.0,
        lambda a, b, c, d=0, e=0, f=0: 1.0,
    ):
        caller = compile_weight_lambda(fn)
        assert caller(0, np.zeros(3), np.zeros(3), np.zeros(3), b0, 0, 0.5, 0.5, 1.0, mesh) == 1.0

    for fn in (
        lambda **kw: 1.0,
        lambda a: 1.0,
        lambda a, b: 1.0,
        lambda a, b, c: 1.0,
        lambda a, b=0, c=0, d=0: 1.0,
    ):
        tcaller = compile_transform_lambda(fn)
        assert tcaller(b0, 0, np.zeros(3), np.zeros(3), 0.5, 0.5, 1.0, mesh) == 1.0

    # Point-cloud distance fallback for geodesic & heat, plus rigid transform_weights / weight_fn / transform_fn
    pts_cloud = np.array([[0.0, 0.0, 2.0], [10.0, 0.0, 10.0], [-10.0, 0.0, 10.0]], dtype=np.float32)
    assert compute_bone_weights(pts_cloud, [b0, b1c], method="geodesic").shape == (3, 2)
    assert compute_bone_weights(pts_cloud, [b0, b1c], method="heat").shape == (3, 2)

    rig_acc = BoxModel(3.0, 3.0, 3.0, name="RigidHat")
    tb = b0.skin(rig_acc, bones=[b0, b1c], transform_weights=[1.0, 0.0])
    b0.set_pose_offset(10.0, 0.0, 0.0)
    assert rig_acc.world_transform is not None and tb is not None
    b0.skin(BoxModel(4.0, 4.0, 4.0, name="FnBox"), bones=[b0, b1c], weight_fn=lambda bone: 1.0)
    b0.skin(BoxModel(2.0, 2.0, 2.0, name="TFnBox"), bones=[b0, b1c], transform_fn=lambda bone: 1.0)
