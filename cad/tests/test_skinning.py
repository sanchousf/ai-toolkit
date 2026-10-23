"""
Tests for SkinnedMesh, SkinBinding, and Linear Blend Skinning (LBS).
"""

import math
import numpy as np
import pytest

from cad.core.geometry.bone import Bone
from cad.core.geometry.skinning import (
    SkinBinding,
    SkinnedMesh,
    create_skinned_cylinder,
    heatmap_color,
)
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
        assert scene.wrist_band in scene.wrist_bone.children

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
