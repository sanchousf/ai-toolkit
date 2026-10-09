"""
Unit tests for cavity and hollow space detection, planar solid polygon resolution,
and Solidify multi-plug boolean union operations.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon

from core.geometry.object import CADPart, ObjectGroup
from core.geometry.enums import CSGOperation
from core.analysis.topology import (
    CavityInfo,
    resolve_planar_solid_polygons,
    detect_hollow_spaces,
)
from check import validate_scene
from save import save_to_memory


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
    from core.geometry.vector import Vector3, Axis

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
    from core.geometry.vector import Vector3, Axis
    from core.sdf.sdf import CavitiesOp, SolidifyOp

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

