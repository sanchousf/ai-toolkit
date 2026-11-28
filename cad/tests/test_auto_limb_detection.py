"""
Tests for Untagged Mesh Limb & Joint Auto-Detection Features:
1. Arbitrary-axis local slicing in ``scan_sections`` (diagonal arms/fingers + origin/radius limb isolation)
2. Orthographic millimeter ruler & grid overlays on snapshots (``show_rulers``, ``ruler_step``, multi-view)
3. Pose-agnostic geodesic extremity & curve-skeleton extraction (``extract_skeleton_graph`` + bridge endpoint)
"""

from __future__ import annotations

import math
from http import HTTPStatus
from unittest.mock import MagicMock

import numpy as np
import pytest

from cad.core.analysis import (
    AnatomyScanReport,
    SkeletonGraphReport,
    extract_skeleton_graph,
    scan_sections,
)
from cad.core.bridge.requests.base import RequestContext
from cad.core.bridge.requests.get_scan_sections import GetScanSectionsRequest
from cad.core.bridge.requests.get_skeleton_graph import GetSkeletonGraphRequest
from cad.core.bridge.requests.post_screenshot import PostScreenshotRequest
from cad.core.geometry.enums import OriginMode
from cad.core.primitives import BoxModel, CylinderModel, SphereModel
from cad.core.rendering.image_renderer import (
    _choose_nice_ruler_step,
    render_multiview_to_image,
    render_scene_to_image,
    setup_camera_for_scene,
)


def _build_untagged_humanoid_with_bent_arm():
    """
    Construct a watertight, completely untagged humanoid mesh (single fused solid) with:
    - Torso + Neck + Head (midline)
    - Two legs extending down (-Z)
    - Left arm in diagonal A-pose with a ~65 deg elbow bend
    - Right arm extending out diagonally
    """
    torso = CylinderModel(radius=14.0, height=50.0, segments=20, origin_mode=OriginMode.CENTER).translate(0.0, 0.0, 90.0)
    neck = CylinderModel(radius=5.0, height=18.0, segments=16, origin_mode=OriginMode.CENTER).translate(0.0, 0.0, 120.0)
    head = SphereModel(radius=11.0, origin_mode=OriginMode.CENTER).translate(0.0, 0.0, 136.0)

    leg_l = CylinderModel(radius=6.5, height=74.0, segments=16, origin_mode=OriginMode.CENTER).translate(9.0, 0.0, 35.0)
    leg_r = CylinderModel(radius=6.5, height=74.0, segments=16, origin_mode=OriginMode.CENTER).translate(-9.0, 0.0, 35.0)

    # Diagonal A-pose Left upper arm (shoulder [11,0,110] -> elbow [41,0,89]) + bent forearm (-> hand [45,-32,89])
    uarm_l = CylinderModel(radius=4.5, height=38.0, segments=14, origin_mode=OriginMode.CENTER).rotate_y(125.0).translate(26.0, 0.0, 99.0)
    elbow_ball = SphereModel(radius=4.8, origin_mode=OriginMode.CENTER).translate(41.0, 0.0, 89.0)
    farm_l = CylinderModel(radius=4.0, height=34.0, segments=14, origin_mode=OriginMode.CENTER).rotate_x(90.0).rotate_z(-15.0).translate(45.0, -15.0, 89.0)

    # Diagonal A-pose Right arm (shoulder [-11,0,110] -> hand [-57,0,78])
    arm_r = CylinderModel(radius=4.5, height=58.0, segments=14, origin_mode=OriginMode.CENTER).rotate_y(-125.0).translate(-33.0, 0.0, 94.0)

    body = torso.union(neck).union(head).union(leg_l).union(leg_r).union(uarm_l).union(elbow_ball).union(farm_l).union(arm_r)
    return body


class TestArbitraryAxisLocalSlicing:
    """Verify scan_sections supports arbitrary oblique 3D direction vectors and cylindrical limb isolation."""

    def test_oblique_axis_scan_and_limb_isolation(self):
        # Diagonal cylinder tilted 45 deg in X-Z plane + distracting neighbor box
        diag_arm = CylinderModel(radius=5.0, height=60.0, segments=20).rotate_y(45.0).translate(30.0, 0.0, 30.0)
        distractor = BoxModel(20.0, 20.0, 20.0).translate(-40.0, 0.0, 30.0)
        scene = diag_arm.union(distractor)

        # Scan perpendicular to diagonal arm axis (1, 0, 1) isolated around origin [30, 0, 30]
        report = scan_sections(
            scene,
            axis=[1.0, 0.0, 1.0],
            num_slices=12,
            origin=[30.0, 0.0, 30.0],
            radius_mm=15.0,
        )
        assert isinstance(report, AnatomyScanReport)
        assert report.slice_count == 12
        np.testing.assert_allclose(report.normal, [math.sqrt(0.5), 0.0, math.sqrt(0.5)], atol=1e-4)

        # Every populated slice should contain ONLY 1 circular loop (the isolated diagonal arm, radius ~5mm)
        non_empty = [s for s in report.slices if s["loop_count"] > 0]
        assert len(non_empty) >= 4
        for sl in non_empty:
            assert sl["loop_count"] == 1
            assert sl["loops"][0]["radius_mm"] == pytest.approx(5.0, abs=0.8)

    def test_scan_sections_bridge_request_accepts_vector_origin_and_radius(self):
        diag_arm = CylinderModel(radius=5.0, height=50.0, segments=16).rotate_y(45.0).translate(20.0, 0.0, 20.0)
        bridge = MagicMock()
        bridge.get_active_model.return_value = diag_arm
        ctx = RequestContext(
            bridge=bridge,
            method="GET",
            path="/analysis/scan_sections",
            raw_path="/analysis/scan_sections?axis=1,0,1&slices=8&origin=20,0,20&radius=12",
            query={"axis": ["1,0,1"], "slices": ["8"], "origin": ["20,0,20"], "radius": ["12"]},
            data={},
        )
        status, payload = GetScanSectionsRequest().handle(ctx)
        assert status == HTTPStatus.OK
        assert payload["slice_count"] == 8
        assert len(payload["normal"]) == 3


class TestOrthographicCoordinateRulers:
    """Verify millimeter coordinate grid & edge ruler overlays on single and multi-view renders."""

    def test_choose_nice_ruler_step(self):
        assert _choose_nice_ruler_step(160.0, target_ticks=8) == 20.0
        assert _choose_nice_ruler_step(40.0, target_ticks=8) == 5.0
        assert _choose_nice_ruler_step(10.0, target_ticks=8) == 2.0

    def test_render_with_rulers_modifies_border_pixels_and_multiview(self, tmp_path):
        box = BoxModel(40.0, 30.0, 80.0, name="RulerBox").translate(0.0, 0.0, 40.0)
        cam = setup_camera_for_scene(box, orientation="front", aspect=1.0)

        img_plain = render_scene_to_image(box, camera=cam, width=320, height=320, show_rulers=False)
        img_ruled = render_scene_to_image(box, camera=cam, width=320, height=320, show_rulers=True, ruler_step=20.0)

        arr_plain = np.asarray(img_plain)
        arr_ruled = np.asarray(img_ruled)
        assert arr_plain.shape == arr_ruled.shape == (320, 320, 4)
        # Ruler bars along bottom & left edges must visibly differ from plain render
        assert not np.array_equal(arr_plain[-20:, :, :], arr_ruled[-20:, :, :])
        assert not np.array_equal(arr_plain[:, :40, :], arr_ruled[:, :40, :])

        # Multi-view with rulers & focus works cleanly
        sheet = render_multiview_to_image(
            box, views=("front", "side"), panel_width=240, panel_height=240, show_rulers=True
        )
        assert sheet.size == (480, 240)

        # Bridge POST /screenshot supports show_rulers & ruler_step
        out_png = tmp_path / "ruled.png"
        bridge = MagicMock()
        bridge.get_active_model.return_value = box
        ctx = RequestContext(
            bridge=bridge,
            method="POST",
            path="/screenshot",
            raw_path="/screenshot",
            query={},
            data={"filepath": str(out_png), "views": "front,side", "width": 200, "height": 200, "show_rulers": True, "ruler_step": 20.0},
        )
        status, res = PostScreenshotRequest().handle(ctx)
        assert status == HTTPStatus.OK
        assert out_png.exists() and out_png.stat().st_size > 1000


class TestGeodesicSkeletonGraphExtraction:
    """Verify pose-agnostic geodesic extremity, junction, and bend-joint extraction on untagged meshes."""

    def test_extract_skeleton_graph_detects_humanoid_limbs_junctions_and_bent_elbow(self):
        humanoid = _build_untagged_humanoid_with_bent_arm()
        report = extract_skeleton_graph(humanoid, num_bands=28, min_branch_ratio=0.18, bend_angle_deg=20.0)
        assert isinstance(report, SkeletonGraphReport)
        assert report.island_count == 1
        assert report.max_geodesic_mm > 60.0

        # Must detect all 5 major anatomical extremities (head, 2 arms, 2 legs)!
        assert len(report.extremities) >= 5
        ext_pts = np.array([e["position"] for e in report.extremities], dtype=np.float64)
        # Head top near z > 135
        assert np.any(ext_pts[:, 2] > 135.0)
        # Left & right feet near z < 15 on opposite sides of X
        low_pts = ext_pts[ext_pts[:, 2] < 20.0]
        assert len(low_pts) >= 2
        assert np.any(low_pts[:, 0] > 4.0) and np.any(low_pts[:, 0] < -4.0)
        # Left & right hands on opposite sides of X
        assert np.any(ext_pts[:, 0] > 35.0) and np.any(ext_pts[:, 0] < -35.0)

        # Must detect branch junctions (pelvis / chest splits)
        assert len(report.junctions) >= 1

        # Must detect a mid-limb bend joint near the bent left elbow (~[41, 0, 89])!
        assert len(report.bend_joints) >= 1
        bend_pts = np.array([b["position"] for b in report.bend_joints], dtype=np.float64)
        elbow_dists = np.linalg.norm(bend_pts - np.array([41.0, 0.0, 89.0]), axis=1)
        assert float(np.min(elbow_dists)) < 18.0

        # Summary text & JSON dict round-trip cleanly
        data = report.to_dict()
        assert "extremities" in data and "chains" in data and "bend_joints" in data
        assert "Geodesic Curve-Skeleton Graph" in report.summary_text()

    def test_skeleton_graph_welds_uv_seam_duplicate_vertices_and_bridge_endpoint(self):
        # Create an L-shaped bent tube (overlapping cleanly at the bend joint [0,0,40])
        seg1 = CylinderModel(radius=5.0, height=40.0, segments=14, origin_mode=OriginMode.CENTER).translate(0.0, 0.0, 20.0)
        joint = SphereModel(radius=5.2, origin_mode=OriginMode.CENTER).translate(0.0, 0.0, 40.0)
        seg2 = CylinderModel(radius=5.0, height=40.0, segments=14, origin_mode=OriginMode.CENTER).rotate_y(70.0).translate(18.5, 0.0, 46.8)
        tube = seg1.union(joint).union(seg2)

        # Unshare every triangle's vertices to simulate worst-case non-indexed/UV-split FBX mesh
        v = tube.get_vertices()
        f = tube.get_faces()
        soup_v = v[f.reshape(-1)]
        soup_f = np.arange(len(soup_v), dtype=np.int32).reshape(-1, 3)
        import trimesh
        soup_tm = trimesh.Trimesh(vertices=soup_v, faces=soup_f, process=False)

        report = extract_skeleton_graph(soup_tm, num_bands=20, bend_angle_deg=20.0)
        assert report.island_count == 1  # Welding MUST stitch all split triangles into 1 connected island!
        assert report.welded_vertex_count < report.vertex_count
        assert len(report.extremities) >= 2
        assert len(report.bend_joints) >= 1

        # Verify GET /analysis/skeleton_graph bridge endpoint
        bridge = MagicMock()
        bridge.get_active_model.return_value = tube
        ctx = RequestContext(
            bridge=bridge,
            method="GET",
            path="/analysis/skeleton_graph",
            raw_path="/analysis/skeleton_graph?bands=20&bend_angle=20",
            query={"bands": ["20"], "bend_angle": ["20"]},
            data={},
        )
        status, payload = GetSkeletonGraphRequest().handle(ctx)
        assert status == HTTPStatus.OK
        assert payload["island_count"] == 1
        assert len(payload["extremities"]) >= 2
