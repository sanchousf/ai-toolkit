"""
Unit tests for 3D Mesh Topology & Internal Defect Diagnostics.
Module: cad.core.analysis.topology (analyze_topology, TopologyReport, inspect_topology)
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.geometry.object import MeshObject
from core.primitives.primitives import BoxModel, CylinderModel, TorusModel
from core.analysis.topology import analyze_topology, TopologyReport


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
