"""
Unit tests for cavity and hollow space detection, planar solid polygon resolution,
and Solidify multi-plug boolean union operations.
"""

from __future__ import annotations
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
try:
    import pytest
except ImportError:
    class _PytestMock:
        @staticmethod
        def approx(expected, rel=1e-6, abs=1e-12):
            class ApproxValue:
                def __init__(self, exp, r, a):
                    self.exp = exp
                    self.r = r
                    self.a = a
                def __eq__(self, actual):
                    import math
                    return math.isclose(actual, self.exp, rel_tol=self.r, abs_tol=self.a)
                def __repr__(self):
                    return f"approx({self.exp})"
            return ApproxValue(expected, rel, abs)
    pytest = _PytestMock()
import trimesh
from shapely.geometry import Polygon

from cad.core.geometry.object import ObjectGroup
from cad.core.geometry.part import CADPart
from cad.core.geometry.enums import CSGOperation
from cad.core.analysis.topology import (
    CavityInfo,
    resolve_planar_solid_polygons,
    detect_hollow_spaces,
)
from cad.check import validate_scene
from cad.save import save_to_memory


def test_resolve_planar_solid_polygons_nested_holes():
    """Verify winding hierarchy correctly resolves nested concentric polygons into solid rings."""
    # Outer circle R=30
    angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    p_outer = Polygon(np.column_stack([30 * np.cos(angles), 30 * np.sin(angles)]))
    # Middle hole R=20
    p_hole = Polygon(np.column_stack([20 * np.cos(angles), 20 * np.sin(angles)]))
    # Inner solid island R=10
    p_island = Polygon(np.column_stack([10 * np.cos(angles), 10 * np.sin(angles)]))

    # Pass in shuffled order
    polys = [p_hole, p_outer, p_island]
    solids = resolve_planar_solid_polygons(polys)

    assert len(solids) == 2
    # One is the outer ring (area ~ pi*(30^2 - 20^2) = 1570) with 1 interior hole
    outer_ring = next(s for s in solids if len(s.interiors) == 1)
    assert outer_ring.area == pytest.approx(np.pi * (900 - 400), rel=0.05)
    # The other is the solid island in the center with 0 interior holes
    inner_island = next(s for s in solids if len(s.interiors) == 0)
    assert inner_island.area == pytest.approx(np.pi * 100, rel=0.05)


def test_detect_hollow_spaces_open_mesh_vs_capped_group():
    """Verify an open shell has 0 cavities, while adding a capping plate detects 1 enclosed cavity."""
    # Create open-bottom hollow cup: outer box 40x40x30, inner box 30x30x35 opening out the bottom at Z=0
    outer_tm = trimesh.creation.box(extents=(40.0, 40.0, 30.0))
    outer_tm.apply_translation([0.0, 0.0, 15.0]) # Z in [0, 30]

    # Inner cutout box extending from Z=-1 to Z=25 (leaving a 5mm ceiling at top)
    inner_tm = trimesh.creation.box(extents=(30.0, 30.0, 26.0))
    inner_tm.apply_translation([0.0, 0.0, 12.0]) # Z in [-1, 25]

    import manifold3d
    m_out = manifold3d.Manifold(manifold3d.Mesh(
        vert_properties=np.ascontiguousarray(outer_tm.vertices, dtype=np.float32),
        tri_verts=np.ascontiguousarray(outer_tm.faces, dtype=np.uint32),
    ))
    m_in = manifold3d.Manifold(manifold3d.Mesh(
        vert_properties=np.ascontiguousarray(inner_tm.vertices, dtype=np.float32),
        tri_verts=np.ascontiguousarray(inner_tm.faces, dtype=np.uint32),
    ))
    cup_m = m_out - m_in
    cup_mesh = cup_m.to_mesh()
    open_cup = CADPart(
        "OpenCup",
        vertices=np.asarray(cup_mesh.vert_properties[:, :3], dtype=np.float32),
        faces=np.asarray(cup_mesh.tri_verts, dtype=np.int32),
    )

    # 1. Standalone open cup has open bottom boundary -> 0 cavities
    cavs_open = detect_hollow_spaces(open_cup, axis="Z", min_volume=50.0)
    assert len(cavs_open) == 0

    # 2. Add bottom plate sealing the opening
    plate_tm = trimesh.creation.box(extents=(42.0, 42.0, 4.0))
    plate_tm.apply_translation([0.0, 0.0, -2.0]) # Z in [-4, 0]
    bottom_plate = CADPart("BottomPlate", vertices=plate_tm.vertices, faces=plate_tm.faces)

    group = ObjectGroup(name="CappedAssembly", objects=[open_cup, bottom_plate])
    cavs_capped = detect_hollow_spaces(group, axis="Z", min_volume=50.0)

    # Now the cavity is trapped between the cup walls, ceiling, and bottom plate
    assert len(cavs_capped) == 1
    cav = cavs_capped[0]
    assert cav.index == 0
    # Expected void volume is 30 * 30 * 25 = 22,500 mm³
    assert cav.volume_mm3 == pytest.approx(22500.0, rel=0.15)
    assert cav.part is not None
    assert isinstance(cav.part, CADPart)


def test_validate_scene_and_save_with_cavity_options():
    """Verify validate_scene reports cavities and save_to_memory solidifies plugs."""
    # Box with an enclosed internal void (Manifold3D difference)
    outer = trimesh.creation.box(extents=(40.0, 40.0, 40.0))
    inner = trimesh.creation.box(extents=(20.0, 20.0, 20.0))
    inner.invert()
    hollow_mesh = outer + inner
    hollow_part = CADPart("HollowBox", vertices=hollow_mesh.vertices, faces=hollow_mesh.faces)

    # 1. validate_scene with check_cavities
    val_res = validate_scene(hollow_part, check_cavities=True)
    assert val_res.success is True
    assert val_res.cavities is not None
    assert len(val_res.cavities) == 1
    c = val_res.cavities[0]
    assert c["volume_mm3"] == pytest.approx(8000.0, rel=0.1)

    # 2. save_to_memory with solidify
    stl_bytes = save_to_memory(hollow_part, solidify=True)
    assert len(stl_bytes) > 0
    # Exported solidified mesh should be a solid union of hollow box + plug
    exported_tm = trimesh.load(trimesh.util.wrap_as_stream(stl_bytes), file_type="stl")
    merged_tm = exported_tm.dump(concatenate=True) if isinstance(exported_tm, trimesh.Scene) else exported_tm
    assert merged_tm.is_watertight


def test_vector3_and_axis_helpers():
    """Verify Vector3 operations, unit constants, and Axis coercion routines."""
    from cad.core.geometry.vector import Vector3, Axis

    # 1. Base unit constants
    assert Axis.X == (1.0, 0.0, 0.0)
    assert Axis.Y == (0.0, 1.0, 0.0)
    assert Axis.Z == (0.0, 0.0, 1.0)
    assert Axis.UP == Axis.Z
    assert Axis.DOWN == (0.0, 0.0, -1.0)
    assert Axis.RIGHT == Axis.X
    assert Axis.LEFT == (-1.0, 0.0, 0.0)

    # 2. Vector math
    v1 = Vector3(1.0, 2.0, 3.0)
    assert v1.x == 1.0 and v1.y == 2.0 and v1.z == 3.0
    assert (v1 + Vector3(1.0, 1.0, 1.0)) == (2.0, 3.0, 4.0)
    assert (v1 * 2.0) == (2.0, 4.0, 6.0)
    assert (-v1) == (-1.0, -2.0, -3.0)
    assert v1.length_squared() == 14.0
    assert v1.dot(Vector3(0.0, 1.0, 0.0)) == 2.0
    assert Vector3.X.cross(Vector3.Y) == Vector3.Z

    # 3. NumPy interop and array conversions
    arr = v1.to_np_array()
    assert isinstance(arr, np.ndarray)
    assert np.allclose(arr, [1.0, 2.0, 3.0])
    assert np.allclose(v1.to_numpy(), [1.0, 2.0, 3.0])
    assert np.allclose(v1.as_array(), [1.0, 2.0, 3.0])
    assert np.allclose(v1.numpy, [1.0, 2.0, 3.0])
    assert np.allclose(v1.array, [1.0, 2.0, 3.0])
    assert np.allclose(np.asarray(v1), [1.0, 2.0, 3.0])

    # 4. Axis.to_vector and Axis.to_np_array coercion
    assert Axis.to_vector(Axis.Z) == Vector3.Z
    assert Axis.to_vector((0, 0, 1)) == Vector3.Z
    assert Axis.to_vector([0, 1, 0]) == Vector3.Y
    assert Axis.to_vector(np.array([1, 0, 0])) == Vector3.X
    assert Axis.to_vector("Z") == Vector3.Z
    assert Axis.to_vector("-z") == Vector3.DOWN
    assert Axis.to_vector("up") == Vector3.UP
    assert Axis.to_vector("right") == Vector3.RIGHT

    axis_arr = Axis.to_np_array("Z")
    assert isinstance(axis_arr, np.ndarray)
    assert np.allclose(axis_arr, [0.0, 0.0, 1.0])
    assert np.allclose(Axis.to_numpy(Axis.UP), [0.0, 0.0, 1.0])


def test_detect_hollow_spaces_with_vector_axes():
    """Verify detect_hollow_spaces accepts Vector3, tuple, and Axis constants."""
    from cad.core.geometry.vector import Vector3, Axis
    from cad.core.sdf.sdf import CavitiesOp, SolidifyOp

    # Create box with enclosed internal cavity (40x40x40 hollow shell with 20x20x20 void)
    outer = trimesh.creation.box(extents=(40.0, 40.0, 40.0))
    inner = trimesh.creation.box(extents=(20.0, 20.0, 20.0))
    inner.invert()
    hollow_mesh = outer + inner
    hollow_part = CADPart("HollowBox", vertices=hollow_mesh.vertices, faces=hollow_mesh.faces)

    # Test with Axis.Z constant
    cavs_z = detect_hollow_spaces(hollow_part, axis=Axis.Z, min_volume=50.0)
    assert len(cavs_z) == 1
    assert cavs_z[0].volume_mm3 == pytest.approx(8000.0, rel=0.1)

    # Test with tuple vector (0, 0, 1)
    cavs_tuple = detect_hollow_spaces(hollow_part, axis=(0.0, 0.0, 1.0), min_volume=50.0)
    assert len(cavs_tuple) == 1
    assert cavs_tuple[0].volume_mm3 == pytest.approx(8000.0, rel=0.1)

    # Test with Vector3.UP
    cavs_up = detect_hollow_spaces(hollow_part, axis=Vector3.UP, min_volume=50.0)
    assert len(cavs_up) == 1

    # Verify CavitiesOp and SolidifyOp instantiate and hold normalized Vector3 axis
    cav_op = CavitiesOp(axis=Axis.Z)
    assert isinstance(cav_op.axis, Vector3)
    assert cav_op.axis == Vector3.Z

    sol_op = SolidifyOp(axis=(0, 1, 0))
    assert isinstance(sol_op.axis, Vector3)
    assert sol_op.axis == Vector3.Y


def test_detect_hollow_spaces_algorithms_exclusive():
    """Verify that manifold, linear_slice, and step_slice are 3 separate algorithms and strictly exclusive."""
    from cad.core.geometry.enums import CavityAlgorithm
    from cad.core.sdf.sdf import CavitiesOp, SolidifyOp

    # 1. Open cup sealed with bottom plate (has trapped void detectable by slicing)
    outer_tm = trimesh.creation.box(extents=(40.0, 40.0, 30.0))
    outer_tm.apply_translation([0.0, 0.0, 15.0])
    inner_tm = trimesh.creation.box(extents=(30.0, 30.0, 26.0))
    inner_tm.apply_translation([0.0, 0.0, 12.0])

    import manifold3d
    m_out = manifold3d.Manifold(manifold3d.Mesh(
        vert_properties=np.ascontiguousarray(outer_tm.vertices, dtype=np.float32),
        tri_verts=np.ascontiguousarray(outer_tm.faces, dtype=np.uint32),
    ))
    m_in = manifold3d.Manifold(manifold3d.Mesh(
        vert_properties=np.ascontiguousarray(inner_tm.vertices, dtype=np.float32),
        tri_verts=np.ascontiguousarray(inner_tm.faces, dtype=np.uint32),
    ))
    cup_m = m_out - m_in
    cup_mesh = cup_m.to_mesh()
    open_cup = CADPart(
        "OpenCup",
        vertices=np.asarray(cup_mesh.vert_properties[:, :3], dtype=np.float32),
        faces=np.asarray(cup_mesh.tri_verts, dtype=np.int32),
    )

    plate_tm = trimesh.creation.box(extents=(42.0, 42.0, 4.0))
    plate_tm.apply_translation([0.0, 0.0, -2.0])
    bottom_plate = CADPart("BottomPlate", vertices=plate_tm.vertices, faces=plate_tm.faces)
    assembly = ObjectGroup("Assembly", objects=[open_cup, bottom_plate])

    # A) MANIFOLD algorithm on open_cup without auto_cap:
    # Even with min_coord=0.0, manifold algorithm detects no internal negative shell
    # and strictly returns [] without falling back to slicing.
    cavs_manifold = detect_hollow_spaces(open_cup, axis="Z", min_coord=0.0, algorithm=CavityAlgorithm.MANIFOLD, auto_cap=False)
    assert len(cavs_manifold) == 0

    # B) LINEAR_SLICE algorithm on open_cup with min_coord=0.0:
    # Runs ONLY linear ruled surface slicing, successfully detecting the 22,500 mm³ void
    cavs_linear = detect_hollow_spaces(open_cup, axis="Z", min_coord=0.0, algorithm=CavityAlgorithm.LINEAR_SLICE)
    assert len(cavs_linear) == 1
    assert cavs_linear[0].volume_mm3 == pytest.approx(22500.0, rel=0.15)

    # C) STEP_SLICE algorithm on open_cup with min_coord=0.0:
    # Runs ONLY 0th-order step staircase slicing, detecting the void
    cavs_step = detect_hollow_spaces(open_cup, axis="Z", min_coord=0.0, algorithm=CavityAlgorithm.STEP_SLICE)
    assert len(cavs_step) == 1
    assert cavs_step[0].volume_mm3 == pytest.approx(22500.0, rel=0.15)

    # D) Verify CavitiesOp and SolidifyOp accept algorithm parameter
    op_exact = CavitiesOp(algorithm="manifold/exact")
    assert op_exact.algorithm == CavityAlgorithm.MANIFOLD

    op_linear = CavitiesOp(algorithm="linear_slice")
    assert op_linear.algorithm == CavityAlgorithm.LINEAR_SLICE

    op_step = SolidifyOp(algorithm=CavityAlgorithm.STEP_SLICE)
    assert op_step.algorithm == CavityAlgorithm.STEP_SLICE


def test_direct_algorithm_functions():
    """Verify that detect_hollow_spaces_manifold, _linear_slice, and _step_slice can be invoked directly."""
    from cad.core.analysis.topology import (
        detect_hollow_spaces_manifold,
        detect_hollow_spaces_linear_slice,
        detect_hollow_spaces_step_slice,
        detect_cavities_manifold,
        detect_cavities_linear_slice,
        detect_cavities_step_slice,
    )

    # 40x40x40 outer box with 20x20x20 inner void (watertight manifold cavity)
    outer = trimesh.creation.box(extents=(40.0, 40.0, 40.0))
    inner = trimesh.creation.box(extents=(20.0, 20.0, 20.0))
    inner.invert()
    hollow_mesh = outer + inner
    hollow_part = CADPart("HollowBox", vertices=hollow_mesh.vertices, faces=hollow_mesh.faces)

    # 1. Direct call to detect_hollow_spaces_manifold
    cavs_m = detect_hollow_spaces_manifold(hollow_part, min_volume=50.0)
    assert len(cavs_m) == 1
    assert cavs_m[0].volume_mm3 == pytest.approx(8000.0, rel=0.05)

    # Test alias detect_cavities_manifold
    assert len(detect_cavities_manifold(hollow_part, min_volume=50.0)) == 1

    # 2. Direct call to detect_hollow_spaces_linear_slice
    cavs_lin = detect_hollow_spaces_linear_slice(hollow_part, axis="Z", step=1.0, min_volume=50.0)
    assert len(cavs_lin) == 1
    assert cavs_lin[0].volume_mm3 == pytest.approx(8000.0, rel=0.15)

    # Test alias detect_cavities_linear_slice
    assert len(detect_cavities_linear_slice(hollow_part, axis="Z", step=1.0, min_volume=50.0)) == 1

    # 3. Direct call to detect_hollow_spaces_step_slice
    cavs_stp = detect_hollow_spaces_step_slice(hollow_part, axis="Z", step=1.0, min_volume=50.0)
    assert len(cavs_stp) == 1
    assert cavs_stp[0].volume_mm3 == pytest.approx(8000.0, rel=0.15)

    # Test alias detect_cavities_step_slice
    assert len(detect_cavities_step_slice(hollow_part, axis="Z", step=1.0, min_volume=50.0)) == 1


def test_detect_hollow_spaces_manifold_shell_split_fallback():
    """Verify cavity detection works on manifold3d >= 3.4 where decompose() keeps internal voids inside parent solid."""
    from unittest.mock import patch
    from cad.core.analysis.topology import detect_hollow_spaces_manifold
    from cad.core.modeling.features import to_manifold

    outer = trimesh.creation.box(extents=(40.0, 40.0, 40.0))
    inner = trimesh.creation.box(extents=(20.0, 20.0, 20.0))
    inner.invert()
    hollow_mesh = outer + inner
    hollow_part = CADPart("HollowBox", vertices=hollow_mesh.vertices, faces=hollow_mesh.faces)

    real_m = to_manifold(hollow_part)

    class Manifold34CompatWrapper:
        def decompose(self):
            # Simulate manifold3d >= 3.4 returning a single positive-volume hollow solid
            return [real_m]

        def is_empty(self):
            return real_m.is_empty()

        def to_mesh(self):
            return real_m.to_mesh()

    with patch("cad.core.modeling.features.to_manifold", return_value=Manifold34CompatWrapper()):
        cavs = detect_hollow_spaces_manifold(hollow_part, min_volume=50.0)
        assert len(cavs) == 1
        assert cavs[0].volume_mm3 == pytest.approx(8000.0, rel=0.05)


if __name__ == "__main__":
    import sys
    print("Running cavity detection tests...")
    test_resolve_planar_solid_polygons_nested_holes()
    print("  [OK] test_resolve_planar_solid_polygons_nested_holes passed")
    test_detect_hollow_spaces_open_mesh_vs_capped_group()
    print("  [OK] test_detect_hollow_spaces_open_mesh_vs_capped_group passed")
    test_validate_scene_and_save_with_cavity_options()
    print("  [OK] test_validate_scene_and_save_with_cavity_options passed")
    test_vector3_and_axis_helpers()
    print("  [OK] test_vector3_and_axis_helpers passed")
    test_detect_hollow_spaces_with_vector_axes()
    print("  [OK] test_detect_hollow_spaces_with_vector_axes passed")
    test_detect_hollow_spaces_algorithms_exclusive()
    print("  [OK] test_detect_hollow_spaces_algorithms_exclusive passed")
    test_direct_algorithm_functions()
    print("  [OK] test_direct_algorithm_functions passed")
    print("All tests completed successfully!")




