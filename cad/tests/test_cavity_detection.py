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
