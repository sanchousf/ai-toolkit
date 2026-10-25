"""
Unit tests for SDFGroup coordinate transformation pipeline.
Verifies that SDFGroup CSG manifold meshing constructs meshes in local space
without double-transforming vertices when the group has non-zero position, rotation, or scale.
"""
import unittest
import numpy as np

from cad.core.primitives import BoxModel, CylinderModel
from cad.core.sdf import (
    SDFGroup,
    DifferenceOp,
    UnionOp,
    IntersectionOp,
    EvaluationPath,
)
from cad.core.modeling.features import to_manifold
from cad.core.geometry.transform import Transform


class TestSDFGroupTransforms(unittest.TestCase):

    def test_sdfgroup_difference_local_mesh_not_double_transformed(self):
        """Verify SDFGroup DifferenceOp mesh is generated in local coordinates."""
        b1 = BoxModel(10, 10, 10)  # [-5, 5] along each axis
        b2 = BoxModel(2, 2, 2)

        grp = SDFGroup(
            name="TestDiff",
            objects=[b1, b2],
            op=DifferenceOp(),
            path=EvaluationPath.CSG,
        )
        grp.position = (20.0, 30.0, 40.0)

        grp.construct_mesh()

        # Local vertices in _vertices: BoxModel has ground origin (Z from 0 to 10)
        local_min = np.min(grp._vertices, axis=0)
        local_max = np.max(grp._vertices, axis=0)
        np.testing.assert_allclose(local_min, [-5.0, -5.0, 0.0], atol=1e-3)
        np.testing.assert_allclose(local_max, [5.0, 5.0, 10.0], atol=1e-3)

        # World vertices from get_vertices() must apply group transform exactly once
        world_verts = grp.get_vertices()
        world_min = np.min(world_verts, axis=0)
        world_max = np.max(world_verts, axis=0)
        np.testing.assert_allclose(world_min, [15.0, 25.0, 40.0], atol=1e-3)
        np.testing.assert_allclose(world_max, [25.0, 35.0, 50.0], atol=1e-3)

    def test_sdfgroup_union_local_mesh_not_double_transformed(self):
        """Verify SDFGroup UnionOp mesh is generated in local coordinates."""
        b1 = BoxModel(10, 10, 10)
        b2 = BoxModel(10, 10, 10)
        b2.position = (5.0, 0.0, 0.0)  # child offset relative to group

        grp = SDFGroup(
            name="TestUnion",
            objects=[b1, b2],
            op=UnionOp(),
            path=EvaluationPath.CSG,
        )
        grp.position = (100.0, 0.0, 0.0)

        grp.construct_mesh()

        # Local bounds: b1 is [-5, 5], b2 is [0, 10] -> union is [-5, 10]
        local_min = np.min(grp._vertices, axis=0)
        local_max = np.max(grp._vertices, axis=0)
        np.testing.assert_allclose(local_min[0], -5.0, atol=1e-3)
        np.testing.assert_allclose(local_max[0], 10.0, atol=1e-3)

        # World bounds: offset by +100 -> [95, 110]
        world_verts = grp.get_vertices()
        world_min = np.min(world_verts, axis=0)
        world_max = np.max(world_verts, axis=0)
        np.testing.assert_allclose(world_min[0], 95.0, atol=1e-3)
        np.testing.assert_allclose(world_max[0], 110.0, atol=1e-3)

    def test_sdfgroup_with_rotation(self):
        """Verify SDFGroup mesh with rotation does not double-rotate."""
        b1 = BoxModel(20, 10, 10)  # X size = 20, Y size = 10
        b2 = BoxModel(2, 2, 2)

        grp = SDFGroup(
            name="TestRot",
            objects=[b1, b2],
            op=DifferenceOp(),
            path=EvaluationPath.CSG,
        )
        grp.rotation = (0.0, 0.0, 90.0)  # 90 deg around Z: X becomes Y

        grp.construct_mesh()

        # Local bounds: X is [-10, 10], Y is [-5, 5]
        local_min = np.min(grp._vertices, axis=0)
        local_max = np.max(grp._vertices, axis=0)
        np.testing.assert_allclose(local_min[:2], [-10.0, -5.0], atol=1e-3)
        np.testing.assert_allclose(local_max[:2], [10.0, 5.0], atol=1e-3)

        # World bounds after 90 deg rotation: X is [-5, 5], Y is [-10, 10]
        world_verts = grp.get_vertices()
        world_min = np.min(world_verts, axis=0)
        world_max = np.max(world_verts, axis=0)
        np.testing.assert_allclose(world_min[:2], [-5.0, -10.0], atol=1e-3)
        np.testing.assert_allclose(world_max[:2], [5.0, 10.0], atol=1e-3)

    def test_to_manifold_world_transform_consistency(self):
        """Verify to_manifold(grp) produces world coordinates matching get_vertices()."""
        b1 = BoxModel(10, 10, 10)
        b2 = BoxModel(2, 2, 2)

        grp = SDFGroup(
            name="TestMani",
            objects=[b1, b2],
            op=DifferenceOp(),
            path=EvaluationPath.CSG,
        )
        grp.position = (15.0, 25.0, 35.0)

        # World manifold via features.to_manifold
        m_world = to_manifold(grp)
        mesh_w = m_world.to_mesh()
        mani_verts = mesh_w.vert_properties[:, :3]

        mani_min = np.min(mani_verts, axis=0)
        mani_max = np.max(mani_verts, axis=0)

        # Compare with get_vertices()
        obj_verts = grp.get_vertices()
        obj_min = np.min(obj_verts, axis=0)
        obj_max = np.max(obj_verts, axis=0)

        np.testing.assert_allclose(mani_min, obj_min, atol=1e-3)
        np.testing.assert_allclose(mani_max, obj_max, atol=1e-3)

    def test_sdfgroup_intersection_local_mesh(self):
        """Verify SDFGroup IntersectionOp mesh is generated in local coordinates."""
        b1 = BoxModel(10, 10, 10)
        b2 = CylinderModel(3, 15)  # radius 3, height 15

        grp = SDFGroup(
            name="TestInter",
            objects=[b1, b2],
            op=IntersectionOp(),
            path=EvaluationPath.CSG,
        )
        grp.position = (50.0, -20.0, 10.0)

        grp.construct_mesh()

        local_min = np.min(grp._vertices, axis=0)
        local_max = np.max(grp._vertices, axis=0)
        # Cylinder radius is 3 -> X and Y are within [-3, 3]
        self.assertAlmostEqual(local_min[0], -3.0, delta=0.2)
        self.assertAlmostEqual(local_max[0], 3.0, delta=0.2)

        world_verts = grp.get_vertices()
        world_min = np.min(world_verts, axis=0)
        world_max = np.max(world_verts, axis=0)
        self.assertAlmostEqual(world_min[0], 50.0 - 3.0, delta=0.2)
        self.assertAlmostEqual(world_max[0], 50.0 + 3.0, delta=0.2)

    def test_nested_sdfgroup_transforms(self):
        """Verify nested SDFGroup within ObjectGroup maintains correct cumulative transforms."""
        b1 = BoxModel(10, 10, 10)
        b2 = BoxModel(2, 2, 2)

        inner_sdf = SDFGroup(
            name="InnerSDF",
            objects=[b1, b2],
            op=DifferenceOp(),
            path=EvaluationPath.CSG,
        )
        # Inner SDF at local origin
        inner_sdf.position = (0.0, 0.0, 0.0)

        from cad.scene import ObjectGroup
        outer_grp = ObjectGroup(
            name="OuterGroup",
            objects=[inner_sdf],
        )
        outer_grp.position = (100.0, 50.0, 25.0)

        inner_sdf.construct_mesh()

        # Inner mesh must remain at local origin
        local_min = np.min(inner_sdf._vertices, axis=0)
        local_max = np.max(inner_sdf._vertices, axis=0)
        np.testing.assert_allclose(local_min, [-5.0, -5.0, 0.0], atol=1e-3)
        np.testing.assert_allclose(local_max, [5.0, 5.0, 10.0], atol=1e-3)

        # Outer group world vertices must apply outer transform once
        world_verts = outer_grp.get_vertices()
        world_min = np.min(world_verts, axis=0)
        world_max = np.max(world_verts, axis=0)
        np.testing.assert_allclose(world_min, [95.0, 45.0, 25.0], atol=1e-3)
        np.testing.assert_allclose(world_max, [105.0, 55.0, 35.0], atol=1e-3)


if __name__ == "__main__":
    unittest.main()
