"""
Unit tests for 3D Mesh Topology & Internal Defect Diagnostics.
Module: cad.core.analysis.topology (analyze_topology, TopologyReport, inspect_topology)
"""

from __future__ import annotations
import sys
from pathlib import Path
import math
from unittest.mock import MagicMock, PropertyMock, patch
import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cad.core.geometry.vector import Axis
from cad.core.geometry.enums import CSGOperation
from cad.core.geometry.object import MeshObject
from cad.core.geometry.object_group import ObjectGroup
from cad.core.geometry.part import CADPart
from cad.core.primitives import BoxModel, CylinderModel, TorusModel
from cad.core.modeling.features import exact_mesh_merge
from cad.core.analysis import safe_trimesh_volume
from cad.core.analysis.topology import (
    analyze_topology,
    TopologyReport,
    _safe_trimesh_volume,
    CavityAlgorithm,
    CavityInfo,
    resolve_planar_solid_polygons,
    detect_hollow_spaces,
    detect_hollow_spaces_manifold,
    detect_hollow_spaces_step_slice,
    detect_hollow_spaces_linear_slice,
    _construct_component_step,
    _construct_component_linear,
    _construct_component_manifold,
    _detect_hollow_spaces_sliced,
)


def test_analyze_topology_solid_cube():
    """Verify analyze_topology on a simple watertight solid cube."""
    cube = BoxModel(10.0, 10.0, 10.0)
    report = analyze_topology(cube)

    assert isinstance(report, TopologyReport)
    assert report.is_watertight is True
    assert report.is_manifold is True
    assert report.shell_count == 1
    assert report.shells_count == 1
    assert report.genus == 0
    assert report.euler_number == 2
    assert report.floating_debris_count == 0
    assert report.non_manifold_edges == 0
    assert report.non_manifold_edges_count == 0
    assert report.open_boundary_edges_count == 0
    assert report.is_clean is True

    summary = report.summary()
    assert "Topology Diagnostics" in summary
    assert "Watertight / Closed: True" in summary
    assert "CLEAN SOLID" in summary

    # Verify JSON serialization dict
    d = report.to_dict()
    assert d["is_watertight"] is True
    assert d["shell_count"] == 1
    assert d["genus"] == 0
    assert "summary" in d

    # Verify MeshObject convenience method
    obj_report = cube.inspect_topology()
    assert isinstance(obj_report, TopologyReport)
    assert obj_report.shell_count == 1
    assert obj_report.is_watertight is True


def test_analyze_topology_torus_genus():
    """Verify topological genus calculation for shapes with through-holes (handles/tunnels)."""
    torus = TorusModel(major_radius=15.0, tube_radius=5.0)
    report = analyze_topology(torus)

    assert report.is_watertight is True
    assert report.shell_count == 1
    # Torus has 1 hole / handle -> genus = 1, Euler characteristic = 0
    assert report.genus == 1
    assert report.euler_number == 0
    assert "1 Tunnels/Handles" in report.summary_text()


def test_analyze_topology_disconnected_debris():
    """Verify identification of multi-shell meshes and small floating debris fragments."""
    main_box = BoxModel(20.0, 20.0, 20.0)
    sliver = BoxModel(0.4, 0.4, 0.4)
    sliver.translate(30.0, 30.0, 30.0)

    # Disjoint union into a single mesh
    multi_shell = MeshObject(
        vertices=np.vstack([main_box.vertices, sliver.vertices]),
        faces=np.vstack([main_box.faces, sliver.faces + len(main_box.vertices)]),
    )

    report = analyze_topology(multi_shell, min_debris_volume=1.0)
    assert report.shells_count == 2
    assert report.shell_count == 2
    assert report.floating_debris_count >= 1
    assert report.floating_debris_volume > 0.0
    assert report.is_clean is False
    assert "DEFECTS DETECTED" in report.summary()


def test_safe_trimesh_volume():
    """Verify safe_trimesh_volume behavior on solids, open boundaries, degenerate zero-volume loops, and invalid states."""
    # 1. Watertight valid solid shapes
    box = trimesh.creation.box([10.0, 10.0, 10.0])
    vol_box = safe_trimesh_volume(box)
    assert math.isclose(vol_box, 1000.0, rel_tol=1e-3)

    sphere = trimesh.creation.icosphere(subdivisions=2, radius=5.0)
    vol_sphere = safe_trimesh_volume(sphere)
    expected_sphere = (4.0 / 3.0) * math.pi * (5.0 ** 3)
    assert math.isclose(vol_sphere, expected_sphere, rel_tol=0.05)

    # 2. Non-watertight open mesh returns 0.0
    open_triangle = trimesh.Trimesh(
        vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        faces=[[0, 1, 2]],
        process=False,
    )
    assert safe_trimesh_volume(open_triangle) == 0.0

    # 3. Degenerate zero-volume watertight mesh (e.g. 2 opposing triangles on flat plane)
    # Must return 0.0 without triggering RuntimeWarning: invalid value encountered in divide
    flat_loop = trimesh.Trimesh(
        vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        faces=[[0, 1, 2], [1, 0, 2]],
        process=False,
    )
    assert flat_loop.is_watertight is True
    vol_flat = safe_trimesh_volume(flat_loop)
    assert vol_flat == 0.0

    # 4. Mesh returning NaN volume
    nan_mesh = MagicMock(is_watertight=True, volume=float("nan"))
    assert safe_trimesh_volume(nan_mesh) == 0.0

    # 5. Mesh raising exception during volume evaluation
    err_mesh = MagicMock(is_watertight=True)
    type(err_mesh).volume = PropertyMock(side_effect=RuntimeError("eval failure"))
    assert safe_trimesh_volume(err_mesh) == 0.0

    # 6. Object without is_watertight attribute or None
    assert safe_trimesh_volume(None) == 0.0
    assert safe_trimesh_volume({}) == 0.0

    # 7. Backward-compatible alias equivalence
    assert _safe_trimesh_volume(box) == vol_box
    assert _safe_trimesh_volume(flat_loop) == 0.0


def test_topology_cavity_detection_and_slicing():
    """Verify cavity detection with coordinate clipping and sliced component construction."""
    box = BoxModel(20, 20, 20)
    box_inner = BoxModel(10, 10, 10)
    # Hollow box with internal void
    hollow_box = CADPart("HollowBox", vertices=box.vertices, faces=box.faces)
    hollow_box = exact_mesh_merge(ObjectGroup("H", [box, box_inner]), op=CSGOperation.DIFFERENCE)

    # 1. detect_hollow_spaces_manifold with auto_cap=True and coord boundaries
    cavs_cap_pos = detect_hollow_spaces_manifold(hollow_box, axis="Z", auto_cap=True, max_coord=5.0)
    assert isinstance(cavs_cap_pos, list)

    cavs_cap_neg = detect_hollow_spaces_manifold(hollow_box, axis="-Z", auto_cap=True, min_coord=-5.0)
    assert isinstance(cavs_cap_neg, list)

    # 2. Sliced component constructors (_construct_component_manifold & step)
    p1 = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    p2 = Polygon([(0, 0), (12, 0), (12, 12), (0, 12)], holes=[[(3, 3), (7, 3), (7, 7), (3, 7)]])
    T0 = np.eye(4, dtype=np.float32)
    T1 = np.eye(4, dtype=np.float32)
    T1[2, 3] = 1.0

    layer_data = [
        (0.0, None, [p1], T0),
        (1.0, None, [p2], T1),
    ]
    comp_set = {(0, 0), (1, 0)}

    m_step = _construct_component_step(comp_set, layer_data, step=1.0)
    assert m_step is not None

    m_algo = _construct_component_manifold(comp_set, layer_data, step=1.0, algorithm=CavityAlgorithm.STEP_SLICE)
    assert m_algo is not None

    m_algo_linear = _construct_component_manifold(comp_set, layer_data, step=1.0, algorithm=CavityAlgorithm.LINEAR_SLICE)
    assert m_algo_linear is not None

    m_interp = _construct_component_manifold(comp_set, layer_data, step=1.0, interpolation="step_slice")
    assert m_interp is not None

    # 3. detect_hollow_spaces_step_slice and detect_hollow_spaces_linear_slice
    cav_step = detect_hollow_spaces_step_slice(hollow_box, step=2.0, min_volume=10.0)
    assert isinstance(cav_step, list)

    cav_lin = detect_hollow_spaces_linear_slice(hollow_box, step=2.0, min_volume=10.0)
    assert isinstance(cav_lin, list)

    # 4. detect_hollow_spaces general wrapper
    res_all = detect_hollow_spaces(hollow_box, algorithm="step_slice", step=2.0)
    assert isinstance(res_all, list)


def test_topology_boundary_and_non_manifold_warnings():
    """Verify topology analysis warnings on open boundaries, non-manifold edges, and disconnected debris."""
    # 1. Non-watertight mesh with open boundary edges
    open_mesh = CADPart(
        "OpenTriangle",
        vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        faces=np.array([[0, 1, 2]], dtype=np.int32),
    )
    rep_open = analyze_topology(open_mesh)
    assert rep_open.is_watertight is False
    assert len(rep_open.warnings) > 0

    # 2. Non-manifold edge mesh (3 triangles sharing one edge)
    non_mani_mesh = CADPart(
        "NonManifoldEdge",
        vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.float32),
        faces=np.array([[0, 1, 2], [0, 1, 3], [1, 0, 2]], dtype=np.int32),
    )
    rep_nm = analyze_topology(non_mani_mesh)
    assert len(rep_nm.warnings) > 0

    # 3. Disconnected shells with floating sliver
    b1 = BoxModel(20, 20, 20)
    tiny = BoxModel(0.1, 0.1, 0.1)
    tiny.position = [50, 0, 0]
    debris_mesh = CADPart(
        "Debris",
        vertices=np.vstack([b1.vertices, tiny.vertices]),
        faces=np.vstack([b1.faces, tiny.faces + len(b1.vertices)]),
    )
    rep_debris = analyze_topology(debris_mesh)
    assert rep_debris.shells_count > 1

    # 4. Torus (Genus > 0)
    torus = TorusModel(major_radius=15, tube_radius=5)
    rep_torus = analyze_topology(torus)
    assert rep_torus.genus >= 1


def test_topology_stepwise_extrusion_and_autocap():
    """Verify stepwise extrusion construction and autocap direction branches."""
    outer = BoxModel(20, 20, 20)
    inner = BoxModel(12, 12, 12)
    hollow_box = CADPart(
        "HollowBox",
        vertices=np.vstack([outer.vertices, inner.vertices]),
        faces=np.vstack([outer.faces, inner.faces + len(outer.vertices)]),
    )

    # 1. detect_hollow_spaces with STEP_SLICE and min/max coords
    res_step = detect_hollow_spaces(
        hollow_box,
        axis="Z",
        step=2.0,
        min_volume=5.0,
        min_coord=-10.0,
        max_coord=10.0,
        algorithm=CavityAlgorithm.STEP_SLICE,
    )
    assert isinstance(res_step, list)

    # 2. detect_hollow_spaces_manifold with auto_cap
    res_cap_z = detect_hollow_spaces_manifold(
        hollow_box,
        axis=Axis.Z,
        auto_cap=True,
        min_coord=-5.0,
        max_coord=5.0,
    )
    assert isinstance(res_cap_z, list)

    res_cap_down = detect_hollow_spaces_manifold(
        hollow_box,
        axis=Axis.DOWN,
        auto_cap=True,
        min_coord=-5.0,
        max_coord=5.0,
    )
    assert isinstance(res_cap_down, list)

    # 3. Direct _construct_component_step coverage
    sq = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    to_3d = np.eye(4, dtype=np.float32)
    layer_data = [(0.0, None, [sq], to_3d), (2.0, None, [sq], to_3d)]
    comp_set = {(0, 0), (1, 0)}
    step_mani = _construct_component_step(comp_set, layer_data, step=2.0)
    assert step_mani is not None and not step_mani.is_empty()


def test_topology_planar_polygons_and_report_metadata():
    """Verify planar polygon containment resolution, TopologyReport field coercion, and empty models."""
    # 1. resolve_planar_solid_polygons with empty and nested polygons
    assert resolve_planar_solid_polygons([]) == []

    outer_p = Polygon([(0, 0), (30, 0), (30, 30), (0, 30)])
    hole_p = Polygon([(5, 5), (25, 5), (25, 25), (5, 25)])
    island_p = Polygon([(10, 10), (20, 10), (20, 20), (10, 20)])
    resolved = resolve_planar_solid_polygons([outer_p, hole_p, island_p])
    assert len(resolved) >= 1

    # 2. TopologyReport shell_count / non_manifold_edges post_init
    rep1 = TopologyReport(
        part_name="TestPart",
        is_watertight=True,
        is_manifold=True,
        euler_number=2,
        genus=0,
        shells_count=0,
        floating_debris_count=0,
        floating_debris_volume=0.0,
        non_manifold_edges_count=0,
        open_boundary_edges_count=0,
        self_intersections_count=0,
        coplanar_seam_faces_count=0,
        volume_mm3=100.0,
        surface_area_mm2=60.0,
        shell_count=2,
        non_manifold_edges=3,
    )
    assert rep1.shells_count == 2
    assert rep1.non_manifold_edges_count == 3

    # 3. analyze_topology on empty model and two big disconnected shells
    empty_p = CADPart("Empty", vertices=np.empty((0, 3)), faces=np.empty((0, 3)))
    rep_empty = analyze_topology(empty_p)
    assert not rep_empty.is_watertight

    b1 = BoxModel(20, 20, 20)
    b2 = BoxModel(20, 20, 20)
    b2.position = [50, 0, 0]
    grp_shells = ObjectGroup("TwoShells", [b1, b2])
    rep_two = analyze_topology(grp_shells)
    assert rep_two.shells_count == 2

    # 4. detect_hollow_spaces interpolation and smooth arguments
    outer = BoxModel(20, 20, 20)
    inner = BoxModel(12, 12, 12)
    hollow_box = CADPart(
        "HollowBox",
        vertices=np.vstack([outer.vertices, inner.vertices]),
        faces=np.vstack([outer.faces, inner.faces + len(outer.vertices)]),
    )
    cav_step = detect_hollow_spaces(hollow_box, interpolation="step_slice", step=2.0)
    assert isinstance(cav_step, list)
    cav_smooth_false = detect_hollow_spaces(hollow_box, smooth=False, step=2.0)
    assert isinstance(cav_smooth_false, list)
    cav_manifold_down = detect_hollow_spaces_manifold(hollow_box, axis=[0, 0, -1], auto_cap=True, min_coord=-5.0, max_coord=5.0)
    assert isinstance(cav_manifold_down, list)


def test_topology_sliced_edge_cases_and_fallbacks():
    """Verify topology fallbacks: manifold watertight mismatch, genus estimation, and slicing edge cases."""
    from shapely.geometry import box as sbox

    b1 = BoxModel(10, 10, 10)
    # analyze_topology on empty trimesh
    empty_tm = trimesh.Trimesh()
    rep_empty = analyze_topology(empty_tm)
    assert rep_empty.open_boundary_edges_count == 0

    # analyze_topology on trimesh instance
    tm_single = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]])
    rep_tm = analyze_topology(tm_single)
    assert not rep_tm.is_watertight

    # analyze_topology where tm.is_watertight is False but manifold says it is
    fake_tm = trimesh.creation.box([10, 10, 10])
    with patch.object(trimesh.Trimesh, "is_watertight", new_callable=PropertyMock) as mock_wt:
        mock_wt.return_value = False
        rep_watertight_boost = analyze_topology(fake_tm)
        assert rep_watertight_boost.is_watertight is True

    # Fallback genus estimation via exception in Manifold3D
    with patch("manifold3d.Manifold", side_effect=Exception("mock err")):
        rep_genus = analyze_topology(b1)
        assert rep_genus is not None

    # Exception in tm.split
    with patch.object(trimesh.Trimesh, "split", side_effect=Exception("split err")):
        rep_split = analyze_topology(b1)
        assert rep_split.shells_count == 1

    # resolve_planar_solid_polygons with MultiPolygon difference
    p_outer = sbox(0, 0, 10, 10)
    p_cut = sbox(2, -2, 5, 12)  # slices outer box into two disjoint polygons
    solids_mp = resolve_planar_solid_polygons([p_outer, p_cut])
    assert len(solids_mp) >= 1

    # _construct_component_step with None in layer 3D transform
    sq = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    layer_none_3d = [(0.0, None, [sq], None)]
    assert _construct_component_step({(0, 0)}, layer_none_3d, step=2.0) is None

    # _construct_component_manifold smooth=False
    to_3d = np.eye(4, dtype=np.float32)
    layer_data = [(0.0, None, [sq], to_3d), (2.0, None, [sq], to_3d)]
    mani_smooth = _construct_component_manifold({(0, 0), (1, 0)}, layer_data, step=2.0, smooth=False, algorithm=CavityAlgorithm.LINEAR_SLICE)
    assert mani_smooth is not None

    # detect_hollow_spaces with step larger than part (<3 positions)
    assert detect_hollow_spaces(b1, step=50.0) == []

    # _detect_hollow_spaces_sliced with hollow model and construct_fn
    b_out = BoxModel(20.0, 20.0, 20.0)
    b_in = BoxModel(10.0, 10.0, 10.0)
    hollow_b = b_out - b_in
    res_sliced_linear = _detect_hollow_spaces_sliced(
        hollow_b,
        axis=[0, 0, 1],
        step=2.0,
        min_volume=10.0,
        min_coord=-10.0,
        max_coord=10.0,
        construct_fn=_construct_component_linear
    )
    assert isinstance(res_sliced_linear, list)

    # detect_hollow_spaces_manifold with auto_cap and negative normal
    res_manifold_cap = detect_hollow_spaces_manifold(
        hollow_b,
        axis=[0, 0, -1],
        step=1.0,
        min_volume=10.0,
        min_coord=-12.0,
        max_coord=12.0,
        auto_cap=True
    )
    assert isinstance(res_manifold_cap, list)

    # detect_hollow_spaces_manifold with auto_cap and positive normal
    res_manifold_cap_pos = detect_hollow_spaces_manifold(
        hollow_b,
        axis=[0, 0, 1],
        step=1.0,
        min_volume=10.0,
        min_coord=-12.0,
        max_coord=12.0,
        auto_cap=True
    )
    assert isinstance(res_manifold_cap_pos, list)

    # CavityInfo.to_dict
    c_info = CavityInfo(index=1, mesh=b1, volume=100.0, bounds=[[0, 0, 0], [10, 10, 10]], centroid=[5, 5, 5], is_watertight=True)
    c_dict = c_info.to_dict()
    assert c_dict["index"] == 1
    assert c_info.part is not None
    assert c_info.volume_mm3 == 100.0

    # analyze_topology when edges_sorted is empty
    with patch.object(trimesh.Trimesh, "edges_sorted", new_callable=PropertyMock) as mock_es:
        mock_es.return_value = np.empty((0, 2))
        rep_es = analyze_topology(tm_single)
        assert rep_es.open_boundary_edges_count == 0

    # analyze_topology when coplanar seams detection raises
    with patch("cad.core.analysis.topology.np.round", side_effect=Exception("round err")):
        rep_cp = analyze_topology(fake_tm)
        assert rep_cp.coplanar_seam_faces_count == 0

    # resolve_planar_solid_polygons exception in containment
    bad_poly = MagicMock(is_valid=True, area=5.0)
    bad_poly.contains.side_effect = Exception("contain err")
    resolve_planar_solid_polygons([p_outer, bad_poly])

    # _construct_component_linear with 1 layer (< 2 rings)
    assert _construct_component_linear({(0, 0)}, [(0.0, None, [sq], to_3d)], step=2.0) is None

    # _construct_component_step batch_boolean fallback
    with patch("manifold3d.Manifold.batch_boolean", side_effect=Exception("batch err")):
        mani_step_fallback = _construct_component_step({(0, 0), (1, 0)}, layer_data, step=2.0)
        assert mani_step_fallback is not None

    # _detect_hollow_spaces_sliced edge cases
    with patch("cad.core.io.exporter.CADExporter._to_trimesh_leaves", return_value=[]):
        assert _detect_hollow_spaces_sliced(b1) == []
    assert _detect_hollow_spaces_sliced(trimesh.Trimesh()) == []
    assert _detect_hollow_spaces_sliced(b1, min_coord=50.0, max_coord=-50.0) == []

    with patch.object(trimesh.Trimesh, "section", return_value=None):
        assert _detect_hollow_spaces_sliced(b1, step=2.0) == []

    with patch.object(trimesh.Trimesh, "section") as m_sec:
        m_sec.return_value = MagicMock(to_2D=MagicMock(side_effect=Exception("2d err")))
        assert _detect_hollow_spaces_sliced(b1, step=2.0) == []


def test_slice_center_normals_open_segments_and_miss_fallback():
    from cad.core.analysis.slice import _extract_trimesh, _parse_normal, _segments_to_polygons, slice_center
    from cad.core.geometry.object import MeshObject
    from cad.core.primitives import CylinderModel

    with pytest.raises(ValueError):
        _parse_normal("invalid_axis")
    with pytest.raises(ValueError):
        _parse_normal([1.0, 2.0])
    with pytest.raises(ValueError):
        _parse_normal([0.0, 0.0, 0.0])

    empty = MeshObject(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3)), name="Empty")
    assert len(_extract_trimesh(empty).vertices) == 0
    assert _segments_to_polygons(np.zeros((0, 2, 2))) == []
    open_segs = np.array([[[0.0, 0.0], [5.0, 0.0]], [[5.0, 0.0], [2.5, 4.0]]], dtype=np.float64)
    assert len(_segments_to_polygons(open_segs)) == 1

    mesh = CylinderModel(radius=6.0, height=40.0, name="Limb").translate(0.0, 0.0, 20.0)
    res_ob = slice_center(mesh, [0.0, 0.0, 35.0], normal=[0.2, 0.1, 1.0])
    assert res_ob.summary_text()
    res_neg = slice_center(mesh, [0.0, 0.0, 35.0], normal="-Z")
    assert res_neg.loop_count >= 1
    res_miss = slice_center(mesh, [0.0, 0.0, 500.0], normal="Z")
    assert res_miss.loop_count == 0
