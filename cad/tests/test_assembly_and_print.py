"""
Comprehensive Unit & Integration Tests for Phase 4:
1. Metric Fasteners, Counterbore/Countersink Hole Cutters & Feature Tree.
2. Parametric Inward Shelling for Enclosures.
3. Parametric Helical Metric Threads.
4. Multi-Part Assemblies, Kinematic Constraint Mates, and Exploded Views.
5. 3D Printability Analyzer & Auto-Orientation Optimizer.
6. Multi-Format CAD Export (STL, OBJ, PLY, GLB, DXF).
7. Assembly Demo Scene Integration.
"""

from __future__ import annotations
import math
import shutil
from pathlib import Path
import sys
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from cad.core.geometry import CADPart, MeshObject, ObjectGroup
from cad.core.modeling.engineering import (
    METRIC_FASTENERS,
    HoleType,
    FastenerFit,
    create_hole_tool,
    HoleFeature,
    create_shell,
    ShellFeature,
    create_metric_thread,
)
from cad.core.modeling.assembly import (
    Assembly,
    AssemblyMate,
    CoincidentMate,
    ConcentricMate,
    ParallelMate,
    DistanceMate,
)
from cad.core.analysis import (
    PrinterBedSpec,
    PRINTER_PRESETS,
    PrintabilityReport,
    analyze_printability,
    find_optimal_print_orientation,
)
from cad.core.io import CADExporter
from cad.core.modeling.sketch import Sketch2D
from cad.scenes.assembly_demo import AssemblyDemoScene


# ==============================================================================
# 1. Metric Fastener & Hole Cutter Tests
# ==============================================================================

def test_metric_fastener_standards_table():
    """Verify ISO/DIN standard dimensions are properly defined for common metric screws."""
    for size in ["M2", "M2.5", "M3", "M4", "M5", "M6", "M8", "M10"]:
        assert size in METRIC_FASTENERS
        spec = METRIC_FASTENERS[size]
        assert spec["nominal_dia"] > 0
        assert spec["pitch"] > 0
        assert spec["tap_drill_dia"] < spec["nominal_dia"]
        assert spec["cbore_dia"] > spec["nominal_dia"]
        assert spec["cbore_depth"] > 0
        assert "normal" in spec["clearance_dia"]
        assert spec["clearance_dia"]["normal"] > spec["nominal_dia"]


def test_create_hole_tool_clearance():
    """Test clearance cylindrical hole cutter creation and watertightness."""
    cutter = create_hole_tool(
        size="M3",
        hole_type=HoleType.CLEARANCE,
        depth=15.0,
        position=(5.0, 5.0, 0.0),
        direction=(0.0, 0.0, -1.0),
    )
    assert cutter.is_watertight
    assert len(cutter.vertices) > 0
    assert len(cutter.faces) > 0
    # Clearance diameter for M3 normal is 3.4mm
    spec = METRIC_FASTENERS["M3"]
    expected_dia = spec["clearance_dia"]["normal"]
    bbox = cutter.bounding_box
    size = bbox[1] - bbox[0]
    assert math.isclose(size[0], expected_dia, rel_tol=1e-2)
    assert math.isclose(size[1], expected_dia, rel_tol=1e-2)


def test_create_hole_tool_counterbore():
    """Test stepped counterbore hole cutter creation and geometry."""
    cutter = create_hole_tool(
        size="M4",
        hole_type=HoleType.COUNTERBORE,
        depth=20.0,
        position=(0.0, 0.0, 0.0),
        direction=(0.0, 0.0, -1.0),
    )
    assert cutter.is_watertight
    spec = METRIC_FASTENERS["M4"]
    expected_cb_dia = spec["cbore_dia"]  # 8.0mm
    bbox = cutter.bounding_box
    size = bbox[1] - bbox[0]
    assert math.isclose(size[0], expected_cb_dia, rel_tol=1e-2)


def test_create_hole_tool_countersink():
    """Test conical countersink hole cutter creation and geometry."""
    cutter = create_hole_tool(
        size="M3",
        hole_type=HoleType.COUNTERSINK,
        depth=12.0,
        position=(0.0, 0.0, 0.0),
        direction=(0.0, 0.0, -1.0),
    )
    assert cutter.is_watertight
    spec = METRIC_FASTENERS["M3"]
    expected_cs_dia = spec["csink_dia"]  # 6.5mm
    bbox = cutter.bounding_box
    size = bbox[1] - bbox[0]
    assert math.isclose(size[0], expected_cs_dia, rel_tol=1e-2)


def test_cad_part_add_hole_parametric():
    """Test carving fastener holes into a CADPart via add_hole and FeatureTree."""
    box = trimesh.creation.box(extents=[30.0, 30.0, 20.0])
    box.apply_translation([0.0, 0.0, -10.0])  # top at z=0
    part = CADPart("Block", vertices=box.vertices, faces=box.faces)
    initial_volume = part.volume

    part.add_hole("M3", "counterbore", depth=15.0, position=(0.0, 0.0, 0.0))
    assert part.is_watertight
    assert len(part.feature_tree) >= 2  # BaseBody + Hole
    assert part.volume < initial_volume


# ==============================================================================
# 2. Inward Shelling Tests
# ==============================================================================

def test_create_shell_open_face():
    """Test inward shelling of a solid box with open top face."""
    dx, dy, dz = 40.0, 40.0, 20.0
    box = trimesh.creation.box(extents=[dx, dy, dz])
    box.apply_translation([0.0, 0.0, dz / 2.0])
    part = CADPart("SolidBox", vertices=box.vertices, faces=box.faces)
    solid_vol = part.volume

    thickness = 2.0
    shelled = create_shell(part, thickness=thickness, open_face_dir=[0.0, 0.0, 1.0])
    assert shelled.is_watertight
    assert shelled.volume < solid_vol
    # Verify open top face: bounds should match original dx, dy, dz
    bbox = shelled.bounding_box
    size = bbox[1] - bbox[0]
    assert math.isclose(size[0], dx, abs_tol=0.2)
    assert math.isclose(size[1], dy, abs_tol=0.2)
    assert math.isclose(size[2], dz, abs_tol=0.2)


def test_create_shell_fully_enclosed():
    """Test fully enclosed inward shelling."""
    box = trimesh.creation.box(extents=[30.0, 30.0, 30.0])
    part = CADPart("SolidCube", vertices=box.vertices, faces=box.faces)
    shelled = create_shell(part, thickness=2.0, open_face_dir=None)
    assert shelled.is_watertight
    assert shelled.volume < part.volume


def test_cad_part_shell_method():
    """Test CADPart.shell helper method."""
    box = trimesh.creation.box(extents=[30.0, 30.0, 20.0])
    part = CADPart("Part", vertices=box.vertices, faces=box.faces)
    shelled = part.shell(thickness=1.5, open_face_dir=[0.0, 0.0, 1.0])
    assert shelled.is_watertight


# ==============================================================================
# 3. Parametric Helical Metric Thread Tests
# ==============================================================================

def test_create_metric_thread():
    """Test generating standard M6x1.0 metric bolt thread."""
    thread = create_metric_thread(nominal_dia=6.0, pitch=1.0, length=10.0)
    assert thread.is_watertight
    assert len(thread.vertices) > 500
    bbox = thread.bounding_box
    size = bbox[1] - bbox[0]
    # Major diameter ~ 6.0 mm, length ~ 10.0 mm
    assert math.isclose(size[0], 6.0, rel_tol=0.08)
    assert math.isclose(size[1], 6.0, rel_tol=0.08)
    assert math.isclose(size[2], 10.0, rel_tol=0.15)


def test_create_metric_thread_internal():
    """Test generating internal female thread cutter with clearance dilated radius."""
    thread_ext = create_metric_thread(nominal_dia=6.0, pitch=1.0, length=8.0, internal=False)
    thread_int = create_metric_thread(nominal_dia=6.0, pitch=1.0, length=8.0, internal=True, clearance=0.2)
    assert thread_int.is_watertight
    assert thread_int.volume > thread_ext.volume


# ==============================================================================
# 4. Multi-Part Assembly & Kinematic Mates Tests
# ==============================================================================

def test_assembly_mates_and_solver():
    """Test CoincidentMate, ConcentricMate, and kinematic solving in an Assembly."""
    b_mesh = trimesh.creation.box(extents=[50.0, 50.0, 20.0])
    b_mesh.apply_translation([0.0, 0.0, 10.0])
    base = CADPart("Base", vertices=b_mesh.vertices, faces=b_mesh.faces)

    l_mesh = trimesh.creation.box(extents=[50.0, 50.0, 4.0])
    l_mesh.apply_translation([0.0, 0.0, 2.0])
    lid = CADPart("Lid", vertices=l_mesh.vertices, faces=l_mesh.faces)

    asm = Assembly("TestAssembly")
    asm.add_part(base, grounded=True)
    asm.add_part(lid, explode_dir=[0.0, 0.0, 1.0], explode_distance=40.0)

    # Mate Lid bottom (z=0, normal [0, 0, -1]) to Base top (z=20, normal [0, 0, 1])
    mate = CoincidentMate(
        name="LidOnBase",
        part_a=base,
        part_b=lid,
        point_a=[0.0, 0.0, 20.0],
        normal_a=[0.0, 0.0, 1.0],
        point_b=[0.0, 0.0, 0.0],
        normal_b=[0.0, 0.0, -1.0],
        flipped=True,
    )
    asm.add_mate(mate)
    assert asm.solve_constraints()

    # Solved assembled position: lid should sit exactly at z=20
    np.testing.assert_allclose(lid.position, [0.0, 0.0, 20.0], atol=1e-4)


def test_assembly_exploded_view():
    """Test smooth interpolation of exploded view slider across parts."""
    base = CADPart("Base", vertices=[[0, 0, 0]], faces=[])
    part_top = CADPart("Top", vertices=[[0, 0, 20]], faces=[])

    asm = Assembly("Asm")
    asm.add_part(base, grounded=True)
    asm.add_part(part_top, explode_dir=[0.0, 0.0, 1.0], explode_distance=50.0)

    asm.set_exploded_ratio(0.0)
    assert math.isclose(part_top.position[2], 0.0, abs_tol=1e-4)

    asm.set_exploded_ratio(0.5)
    assert math.isclose(part_top.position[2], 25.0, abs_tol=1e-4)

    asm.set_exploded_ratio(1.0)
    assert math.isclose(part_top.position[2], 50.0, abs_tol=1e-4)

    # Clamping tests
    asm.set_exploded_ratio(1.5)
    assert math.isclose(asm.exploded_ratio, 1.0)
    asm.set_exploded_ratio(-0.5)
    assert math.isclose(asm.exploded_ratio, 0.0)


# ==============================================================================
# 5. 3D Printability Diagnostics Tests
# ==============================================================================

def test_printer_bed_spec():
    """Test printer bed envelope fitting and preset lookup."""
    bambu = PRINTER_PRESETS["bambu"]
    assert bambu.fits([200.0, 200.0, 200.0])
    assert not bambu.fits([300.0, 200.0, 200.0])

    assert PrinterBedSpec.from_name_or_dimensions("k1").name == "Creality K1"
    assert PrinterBedSpec.from_name_or_dimensions("k1c").name == "Creality K1C"
    assert PrinterBedSpec.from_name_or_dimensions("k1 max").name == "Creality K1 Max"
    assert PrinterBedSpec.from_name_or_dimensions("k2").dimensions == (260.0, 260.0, 260.0)
    assert PrinterBedSpec.from_name_or_dimensions("k2 pro").dimensions == (300.0, 300.0, 300.0)
    assert PrinterBedSpec.from_name_or_dimensions("k2_plus").dimensions == (350.0, 350.0, 350.0)
    assert PrinterBedSpec.from_name_or_dimensions("k3").dimensions == (260.0, 260.0, 260.0)
    assert PrinterBedSpec.from_name_or_dimensions("sparkx_i7").dimensions == (260.0, 260.0, 255.0)
    assert PrinterBedSpec.from_name_or_dimensions("ender3_v3_plus").dimensions == (300.0, 300.0, 330.0)
    assert PrinterBedSpec.from_name_or_dimensions("prusa mini").name == "Prusa Mini"

    spec_custom = PrinterBedSpec.from_name_or_dimensions("200x200x200")
    assert spec_custom.size_x == 200.0
    assert spec_custom.size_y == 200.0
    assert spec_custom.size_z == 200.0


def test_analyze_printability_watertight_and_overhangs():
    """Test overhang detection and bed contact calculation."""
    # Solid cube flat on ground
    box = trimesh.creation.box(extents=[40.0, 40.0, 20.0])
    box.apply_translation([0.0, 0.0, 10.0])
    part = CADPart("FlatBox", vertices=box.vertices, faces=box.faces)

    rep = analyze_printability(part, bed_spec="bambu")
    assert rep.is_watertight
    assert rep.is_manifold
    assert rep.fits_bed
    assert rep.overhang_area_mm2 == 0.0
    assert rep.bed_contact_area_mm2 > 1000.0


def test_analyze_printability_detects_overhangs():
    """Test that inverted hollow box produces overhang warnings."""
    box = trimesh.creation.box(extents=[40.0, 40.0, 20.0])
    raw = CADPart("Raw", vertices=box.vertices, faces=box.faces)
    shelled = create_shell(raw, thickness=2.0, open_face_dir=[0.0, 0.0, 1.0])

    # Invert upside down so ceiling becomes overhang
    rot = Rotation.from_euler("x", 180, degrees=True).as_matrix()
    inv_part = CADPart("Inverted", vertices=shelled.vertices @ rot.T, faces=shelled.faces)

    rep = analyze_printability(inv_part, bed_spec="bambu")
    assert rep.overhang_area_mm2 > 500.0
    assert rep.estimated_support_volume_mm3 > 0.0
    assert len(rep.warnings) > 0


# ==============================================================================
# 6. Auto-Orientation Optimizer Tests
# ==============================================================================

def test_find_optimal_print_orientation():
    """Test auto-orientation optimizer repairs inverted overhanging geometry."""
    box = trimesh.creation.box(extents=[40.0, 40.0, 20.0])
    raw = CADPart("Raw", vertices=box.vertices, faces=box.faces)
    shelled = create_shell(raw, thickness=2.0, open_face_dir=[0.0, 0.0, 1.0])

    # Invert upside down
    rot = Rotation.from_euler("x", 180, degrees=True).as_matrix()
    inv_part = CADPart("Inverted", vertices=shelled.vertices @ rot.T, faces=shelled.faces)

    # Auto-orient
    best_rot, oriented_part, report = find_optimal_print_orientation(inv_part, bed_spec="bambu")
    assert oriented_part.is_watertight
    # Overhang area should be reduced to zero or near zero
    assert report.overhang_area_mm2 < 50.0
    assert report.bed_contact_area_mm2 > 1000.0


# ==============================================================================
# 7. Universal Multi-Format CAD Export Tests
# ==============================================================================

def test_cad_exporter_all_formats(tmp_path: Path):
    """Test exporting to STL, OBJ, PLY, GLB, and DXF."""
    box = trimesh.creation.box(extents=[25.0, 25.0, 15.0])
    part = CADPart("ExportBox", vertices=box.vertices, faces=box.faces)

    # 3D Formats
    for fmt in ["stl", "obj", "ply", "glb"]:
        target = tmp_path / f"model.{fmt}"
        out = CADExporter.export(part, target)
        assert out.is_file()
        assert out.stat().st_size > 0

    # 2D DXF from Sketch
    sketch = Sketch2D().circle(radius=12.0, center=(0.0, 0.0))
    dxf_target = tmp_path / "sketch.dxf"
    out_dxf = CADExporter.export(sketch, dxf_target)
    assert out_dxf.is_file()
    assert out_dxf.stat().st_size > 0

    # 2D DXF from sliced 3D mesh
    slice_target = tmp_path / "slice.dxf"
    out_slice = CADExporter.export(part, slice_target, file_format="dxf")
    assert out_slice.is_file()
    assert out_slice.stat().st_size > 0

    # Export to bytes
    glb_bytes = CADExporter.export_to_bytes(part, "glb")
    assert isinstance(glb_bytes, bytes)
    assert len(glb_bytes) > 0


# ==============================================================================
# 8. Assembly Demo Scene Integration Test
# ==============================================================================

def test_assembly_demo_scene():
    """Verify AssemblyDemoScene builds valid multi-part assembly."""
    scene = AssemblyDemoScene()
    model = scene.get_model()
    assert model is not None
    assert isinstance(model, Assembly)
    assert len(model.parts) >= 6  # 1 Base + 1 Lid + 4 Screws
    assert scene.base_part is not None
    assert scene.lid_part is not None
    assert len(scene.screws) == 4

    # Test exploded view response
    scene.set_exploded_ratio(0.5)
    assert math.isclose(scene.exploded_ratio, 0.5)

    # Test printability diagnostics on scene
    rep_text = scene.analyze_print()
    assert "PASSED" in rep_text or "Diagnostics" in rep_text

