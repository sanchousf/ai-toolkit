"""
Tests for terrain/stone primitives (HeightfieldModel, VoronoiSlabModel, RockModel),
post-boolean STL cleanup (unpinch_vertices, cleanup_for_export, CADExporter cleanup),
radial/impact placement helpers (radial_frame_matrix, radial_tilt, radial_pattern),
and instant live-framebuffer viewport snapshots via cad-bridge.
"""

from __future__ import annotations

import argparse
import math
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from cad.core.bridge.cli_parser import build_parser
from cad.core.bridge.commands.base import CommandContext
from cad.core.bridge.commands.screenshot import ScreenshotCommand
from cad.core.bridge.requests.base import RequestContext
from cad.core.bridge.requests.post_screenshot import PostScreenshotRequest
from cad.core.introspection import get_primitives_schema
from cad.scene import (
    BoxModel,
    CADExporter,
    CADPart,
    CompositeNoise,
    FBMNoise,
    HeightfieldModel,
    OriginMode,
    PerlinNoise,
    RockModel,
    TerrainModel,
    VoronoiNoise,
    cleanup_mesh,
    radial_frame_matrix,
    radial_pattern,
    radial_tilt,
    unpinch_duplicate_vertices,
)


def _as_trimesh(obj) -> trimesh.Trimesh:
    return trimesh.Trimesh(
        vertices=np.asarray(obj.get_vertices(), dtype=np.float64),
        faces=np.asarray(obj.get_faces(), dtype=np.int32),
        process=False,
    )


# ==============================================================================
# 1. HeightfieldModel, VoronoiSlabModel, RockModel
# ==============================================================================


class TestTerrainAndRockPrimitives:
    def test_heightfield_cartesian_watertight_and_modes(self):
        hf = HeightfieldModel(
            height_fn=lambda x, y: 12.0 + 3.0 * np.sin(0.1 * x) * np.cos(0.1 * y),
            mode="cartesian",
            length=60.0,
            width=40.0,
            nx=16,
            ny=12,
            origin_mode=OriginMode.GROUND,
        )
        tm = _as_trimesh(hf)
        assert tm.is_watertight
        assert tm.volume > 10000.0
        v_min, v_max, _ = hf.bounding_box
        assert pytest.approx(v_min[2], abs=1e-4) == 0.0
        assert v_max[2] > 11.0

        # Interior vs exterior SDF
        assert hf.signed_distance_local(np.array([0.0, 0.0, 5.0])) < 0.0
        assert hf.signed_distance_local(np.array([0.0, 0.0, 50.0])) > 0.0

        # Switch to CENTER mode and custom bottom_fn
        hf.update_parameters(
            origin_mode=OriginMode.CENTER,
            bottom_fn=lambda x, y: 1.0 + 0.02 * x,
            min_thickness=2.0,
        )
        tm2 = _as_trimesh(hf)
        assert tm2.is_watertight
        c_min, c_max, _ = hf.bounding_box
        assert pytest.approx(0.5 * (c_min[2] + c_max[2]), abs=1e-4) == 0.0

    def test_heightfield_polar_disc_and_annulus(self):
        disc = HeightfieldModel(
            height_fn=lambda x, y: 10.0 + 2.0 * np.cos(0.08 * np.hypot(x, y)),
            mode="polar",
            radius=40.0,
            radial_segments=12,
            angular_segments=32,
        )
        tm_disc = _as_trimesh(disc)
        assert tm_disc.is_watertight
        assert tm_disc.volume > 30000.0
        assert not disc.to_manifold().is_empty()

        ring = HeightfieldModel(
            height_fn=lambda x, y: 12.0 + 1.5 * np.sin(np.arctan2(y, x) * 4.0),
            mode="polar",
            radius=45.0,
            inner_radius=20.0,
            radial_segments=10,
            angular_segments=36,
        )
        tm_ring = _as_trimesh(ring)
        assert tm_ring.is_watertight
        assert tm_ring.volume > 20000.0
        # Center of annulus hole must be outside solid
        assert ring.signed_distance_local(np.array([0.0, 0.0, 6.0])) > 10.0

    def test_heightfield_scalar_callable_fallback(self):
        def scalar_fn(x: float, y: float) -> float:
            # Deliberately uses math.sin which raises TypeError on numpy arrays
            return 8.0 + 2.0 * math.sin(0.1 * x)

        hf = HeightfieldModel(height_fn=scalar_fn, mode="cartesian", length=20.0, width=20.0, nx=6, ny=6)
        tm = _as_trimesh(hf)
        assert tm.is_watertight
        assert tm.volume > 2000.0

    def test_terrain_model_polar_and_cartesian_with_any_noise(self):
        # Multi-frequency composite noise (FBM + Voronoi cracks)
        multi_noise = CompositeNoise(
            generators=[
                FBMNoise(PerlinNoise(seed=7), octaves=3, frequency=0.05, amplitude=1.5),
                VoronoiNoise(seed=7, frequency=0.07, mode="crack", crack_width=0.1, amplitude=2.5),
            ],
            combiner=lambda relief, crack: relief - crack,
        )

        terrain_polar = TerrainModel(
            noise=multi_noise,
            mode="polar",
            radius=50.0,
            height=12.0,
            crater_depth=2.5,
            crater_radius=20.0,
            edge_falloff=5.0,
            radial_segments=20,
            angular_segments=48,
        )
        tm_p = _as_trimesh(terrain_polar)
        assert tm_p.is_watertight
        assert tm_p.volume > 40000.0
        assert not terrain_polar.to_manifold().is_empty()

        # Determinism check
        terrain_polar_2 = TerrainModel(
            noise=multi_noise,
            mode="polar",
            radius=50.0,
            height=12.0,
            crater_depth=2.5,
            crater_radius=20.0,
            edge_falloff=5.0,
            radial_segments=20,
            angular_segments=48,
        )
        np.testing.assert_allclose(terrain_polar.vertices, terrain_polar_2.vertices, atol=1e-6)

        # Default FBMNoise in cartesian mode + extra_height_fn
        terrain_cart = TerrainModel(
            mode="cartesian",
            length=60.0,
            width=40.0,
            height=10.0,
            nx=24,
            ny=18,
            edge_falloff=4.0,
            extra_height_fn=lambda x, y: 0.05 * np.abs(x),
            seed=99,
        )
        tm_c = _as_trimesh(terrain_cart)
        assert tm_c.is_watertight
        assert tm_c.volume > 15000.0

        # Swapping noise generator dynamically rebuilds mesh
        old_verts = terrain_cart.vertices.copy()
        terrain_cart.noise = VoronoiNoise(seed=3, frequency=0.08, mode="f1", amplitude=3.0)
        assert not np.allclose(old_verts, terrain_cart.vertices)

    def test_rock_model_faceted_watertight_and_sdf(self):
        rock = RockModel(
            size=(30.0, 22.0, 24.0),
            num_planes=18,
            angularity=0.6,
            flat_bottom=True,
            taper_top=0.3,
            seed=42,
            origin_mode=OriginMode.GROUND,
        )
        tm = _as_trimesh(rock)
        assert tm.is_watertight
        assert tm.volume > 2000.0
        v_min, v_max, size = rock.bounding_box
        assert pytest.approx(v_min[2], abs=1e-4) == 0.0
        np.testing.assert_allclose(size, [30.0, 22.0, 24.0], atol=0.5)

        # Flat bottom should have at least 3 vertices at z == 0
        bottom_verts = rock.vertices[rock.vertices[:, 2] <= 1e-3]
        assert len(bottom_verts) >= 3

        # SDF inside vs outside
        centroid = rock.vertices.mean(axis=0)
        assert rock.signed_distance_local(centroid) < 0.0
        assert rock.signed_distance_local(np.array([100.0, 0.0, 0.0])) > 50.0

        # Update parameters
        rock.update_parameters(size=20.0, origin_mode=OriginMode.CENTER, seed=123)
        c_min, c_max, c_size = rock.bounding_box
        assert pytest.approx(0.5 * (c_min[2] + c_max[2]), abs=1e-4) == 0.0
        np.testing.assert_allclose(c_size, [20.0, 20.0, 20.0], atol=0.5)

    def test_primitives_in_introspection_schema(self):
        import cad.core.presets as presets_mod
        import cad.core.primitives as prims_mod
        from cad.core.primitives.heightfield import HeightfieldModel as HfDirect

        assert prims_mod.HeightfieldModel is HfDirect
        assert not hasattr(prims_mod, "TerrainModel")
        assert not hasattr(prims_mod, "RockModel")
        assert presets_mod.TerrainModel is TerrainModel
        assert presets_mod.RockModel is RockModel

        schema = get_primitives_schema()
        assert "HeightfieldModel" in schema
        assert schema["HeightfieldModel"]["category"] == "3D Primitive"
        assert "TerrainModel" in schema
        assert schema["TerrainModel"]["category"] == "3D Preset"
        assert "RockModel" in schema
        assert schema["RockModel"]["category"] == "3D Preset"


# ==============================================================================
# 2. Post-Boolean STL Cleanup (Unpinch & Sliver Pruning)
# ==============================================================================


class TestPostBooleanSTLCleanup:
    def test_unpinch_duplicate_vertices_separates_pinched_corners(self):
        # Two cubes touching at a single pinched corner (10, 10, 10) with distinct vertex indices
        b1 = BoxModel(10.0, 10.0, 10.0, origin_mode=OriginMode.GROUND).translate(5.0, 5.0, 0.0)
        b2 = BoxModel(10.0, 10.0, 10.0, origin_mode=OriginMode.GROUND).translate(15.0, 15.0, 10.0)

        v1 = b1.get_vertices()
        f1 = b1.get_faces()
        v2 = b2.get_vertices()
        f2 = b2.get_faces() + len(v1)
        verts = np.vstack([v1, v2])
        faces = np.vstack([f1, f2])

        # Verify there is a duplicate coordinate at (10, 10, 10) before unpinching
        q_before = np.round(verts / 1e-5).astype(np.int64)
        _, counts_before = np.unique(q_before, axis=0, return_counts=True)
        assert np.any(counts_before > 1)

        clean_verts, num_unpinched = unpinch_duplicate_vertices(verts, faces, tol=1e-5, offset=2e-3)
        assert num_unpinched >= 2

        # After unpinching, no two vertices share the same coordinate within tol
        q_after = np.round(clean_verts / 1e-5).astype(np.int64)
        _, counts_after = np.unique(q_after, axis=0, return_counts=True)
        assert np.all(counts_after == 1)

        # Displacement is microscopic (<= offset)
        max_shift = float(np.max(np.linalg.norm(clean_verts - verts, axis=-1)))
        assert 0.0 < max_shift <= 2.1e-3

    def test_unpinch_handles_quantization_boundary_and_tiny_edges_in_float32(self):
        from scipy.spatial import cKDTree

        # Two tetrahedra kissing at a single pinched vertex straddling a 1e-5 quantization boundary
        # at large coordinates (~100 mm) and with a tiny 5e-5 mm edge.
        p_a = np.array([100.0000049, 100.0, 10.0], dtype=np.float64)
        p_b = np.array([100.0000051, 100.0, 10.0], dtype=np.float64)
        verts = np.array(
            [
                p_a,
                [100.0000549, 100.0, 10.0],
                [100.0, 102.0, 10.0],
                [100.0, 100.0, 12.0],
                p_b,
                [99.9999551, 100.0, 10.0],
                [100.0, 98.0, 10.0],
                [100.0, 100.0, 8.0],
            ],
            dtype=np.float64,
        )
        faces = np.array(
            [
                [0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2],
                [4, 5, 6], [4, 6, 7], [4, 7, 5], [5, 7, 6],
            ],
            dtype=np.int32,
        )

        clean_verts, num_unpinched = unpinch_duplicate_vertices(verts, faces, tol=1e-5, offset=2e-3)
        assert clean_verts.dtype == np.float32
        assert num_unpinched >= 2

        # No coincident pairs within tol survive float32 conversion
        remaining = cKDTree(clean_verts).query_pairs(r=1e-5)
        assert len(remaining) == 0

    def test_coplanar_union_cleanup_for_export_is_watertight_when_processed(self):
        from cad.scene import CylinderModel

        # Two cylinders sharing exact coplanar Z=0.0 bottom (classic coplanar CSG pinch case)
        outer = CylinderModel(radius=40.0, height=5.0, segments=48, origin_mode=OriginMode.GROUND)
        inner = CylinderModel(radius=30.0, height=8.0, segments=48, origin_mode=OriginMode.GROUND)
        fused = outer.union(inner)
        cleaned = fused.cleanup_for_export(min_volume=1.0, unpinch_offset=2e-3)

        tm_proc = trimesh.Trimesh(vertices=cleaned.get_vertices(), faces=cleaned.get_faces(), process=True)
        assert tm_proc.is_watertight
        assert len(tm_proc.split(only_watertight=False)) == 1

    def test_printability_and_cad_check_detailed_defect_report(self, capsys):
        import json
        from cad.core.analysis.printability import analyze_printability
        from cad import check as cad_check

        # Build a mesh with: (1) an open hole (missing top face of box1) and (2) a floating second shell
        b1 = BoxModel(10.0, 10.0, 10.0, origin_mode=OriginMode.GROUND)
        b2 = BoxModel(4.0, 4.0, 4.0, origin_mode=OriginMode.GROUND).translate(30.0, 0.0, 0.0)
        v1, f1 = b1.get_vertices(), b1.get_faces()[:-2]  # drop 2 tris -> open boundary edges
        v2, f2 = b2.get_vertices(), b2.get_faces() + len(v1)
        dirty = CADPart(name="OpenAndFloating", vertices=np.vstack([v1, v2]), faces=np.vstack([f1, f2]))

        rep = analyze_printability(dirty, detailed=True)
        assert not rep.is_watertight
        assert rep.defect_details is not None
        open_info = rep.defect_details["open_boundary_edges"]
        assert open_info["count"] > 0
        assert len(open_info["sample_midpoints"]) > 0
        assert len(rep.defect_details["shells"]) == 2
        assert "Open Boundary Edges:" in rep.summary_text()
        assert "Shell Breakdown" in rep.summary_text()

        code = (
            "import numpy as np\n"
            "from cad.scene import BoxModel, CADPart, OriginMode\n"
            "b1 = BoxModel(10.0, 10.0, 10.0, origin_mode=OriginMode.GROUND)\n"
            "b2 = BoxModel(4.0, 4.0, 4.0, origin_mode=OriginMode.GROUND).translate(30.0, 0.0, 0.0)\n"
            "v1, f1 = b1.get_vertices(), b1.get_faces()[:-2]\n"
            "v2, f2 = b2.get_vertices(), b2.get_faces() + len(v1)\n"
            "model = CADPart('OpenAndFloating', vertices=np.vstack([v1, v2]), faces=np.vstack([f1, f2]))\n"
        )
        rc = cad_check.main(["--code", code, "--details", "--json"])
        assert rc == 0
        captured = json.loads(capsys.readouterr().out)
        geom = captured["results"][0]["geometry"]
        assert geom["defect_details"]["open_boundary_edges"]["count"] > 0
        assert len(geom["defect_details"]["shells"]) == 2
        assert len(geom["component_topology"]) == 1
        assert geom["component_topology"][0]["is_watertight"] is False

    def test_bridge_print_check_details_flag(self, capsys):
        from cad.core.bridge.cli_parser import parse_bridge_args
        from cad.core.bridge.commands.print_check import PrintCheckCommand
        from cad.core.bridge.commands.base import CommandContext

        args = parse_bridge_args(["print-check", "--details"])[0]
        assert args.details is True

        captured_urls = []

        def fake_get_json(path, timeout=10.0):
            captured_urls.append(path)
            return {
                "part_name": "Demo",
                "is_watertight": False,
                "is_manifold": False,
                "euler_number": 0,
                "dimensions_mm": [10.0, 10.0, 10.0],
                "bed_spec": {"name": "Bambu", "dimensions": [256.0, 256.0, 256.0]},
                "fits_bed": True,
                "total_surface_area_mm2": 600.0,
                "overhang_angle_threshold_deg": 45.0,
                "overhang_area_mm2": 0.0,
                "overhang_percentage": 0.0,
                "overhang_faces_count": 0,
                "estimated_support_volume_mm3": 0.0,
                "bed_contact_area_mm2": 100.0,
                "min_wall_thickness_mm": 10.0,
                "has_thin_walls": False,
                "non_manifold_edges_count": 2,
                "component_count": 1,
                "warnings": ["Mesh has 2 non-manifold edge(s)."],
                "defect_details": {
                    "open_boundary_edges": {"count": 0, "bounds": None, "centroid": None, "sample_midpoints": []},
                    "non_manifold_edges": {
                        "count": 2,
                        "bounds": {"min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0]},
                        "centroid": [0.5, 0.5, 0.5],
                        "sample_midpoints": [[0.5, 0.5, 0.5]],
                    },
                    "shells": [],
                },
            }

        ctx = CommandContext(port=9999, query_status_fn=lambda p: {}, send_command_fn=lambda *a, **k: {}, query_object_fn=lambda *a, **k: {})
        ctx.get_json = fake_get_json
        PrintCheckCommand().execute(args, ctx)
        assert captured_urls == ["analysis/print_check?bed=bambu&details=true"]
        out = capsys.readouterr().out
        assert "Non-Manifold Edges: 2" in out
        assert "(0.500, 0.500, 0.500)" in out

    def test_base_scene_add_async_button_percent_and_elapsed(self):
        import sys
        import time
        from types import SimpleNamespace
        from cad.scene import BaseScene, BoxModel

        events = []
        frame_callbacks = []

        class FakeDPG:
            def __init__(self):
                self.items = {}
                self.frame = 0

            def add_button(self, label, tag, callback, parent=None):
                self.items[tag] = {"label": label, "enabled": True, "callback": callback}

            def does_item_exist(self, tag):
                return tag in self.items

            def configure_item(self, tag, **kwargs):
                self.items[tag].update(kwargs)
                events.append((tag, dict(self.items[tag])))

            def get_frame_count(self):
                return self.frame

            def set_frame_callback(self, frame, cb):
                frame_callbacks.append(cb)

        fake_dpg = FakeDPG()
        fake_mod = SimpleNamespace(dearpygui=fake_dpg)
        old_dpg = sys.modules.get("dearpygui")
        old_sub = sys.modules.get("dearpygui.dearpygui")
        sys.modules["dearpygui"] = fake_mod
        sys.modules["dearpygui.dearpygui"] = fake_dpg
        try:
            class AsyncTestScene(BaseScene):
                def construct_model(self):
                    self.report_progress(0.5, "Halfway")
                    return BoxModel(10.0, 10.0, 10.0)

            sc = AsyncTestScene()
            changed = []
            tag = sc.add_async_button(
                "panel",
                lambda: changed.append(True),
                label="Apply",
                busy_label="Working {percent}% ({elapsed:.1f}s) - {stage}",
                tag="test_async_btn",
            )
            assert tag == "test_async_btn"
            fake_dpg.items[tag]["callback"]()

            # Wait up to 2s for background worker to schedule frame callback
            deadline = time.time() + 2.0
            while not frame_callbacks and time.time() < deadline:
                time.sleep(0.02)
            assert len(frame_callbacks) == 1
            frame_callbacks[0]()

            assert changed == [True]
            assert fake_dpg.items[tag]["label"] == "Apply"
            assert fake_dpg.items[tag]["enabled"] is True
            busy_labels = [e[1]["label"] for e in events if not e[1]["enabled"]]
            assert any("Working 50%" in lbl and "Halfway" in lbl for lbl in busy_labels)
        finally:
            if old_dpg is not None:
                sys.modules["dearpygui"] = old_dpg
            else:
                sys.modules.pop("dearpygui", None)
            if old_sub is not None:
                sys.modules["dearpygui.dearpygui"] = old_sub
            else:
                sys.modules.pop("dearpygui.dearpygui", None)

    def test_cleanup_for_export_and_cad_exporter_prunes_slivers(self, tmp_path: Path):
        main_box = BoxModel(30.0, 30.0, 10.0, origin_mode=OriginMode.GROUND)
        tiny_sliver = BoxModel(0.5, 0.5, 0.5, origin_mode=OriginMode.GROUND).translate(50.0, 0.0, 0.0)

        # Combine into a single raw CADPart containing both shells
        v1 = main_box.get_vertices()
        f1 = main_box.get_faces()
        v2 = tiny_sliver.get_vertices()
        f2 = tiny_sliver.get_faces() + len(v1)
        dirty = CADPart(name="Dirty", vertices=np.vstack([v1, v2]), faces=np.vstack([f1, f2]))

        cleaned = dirty.cleanup_for_export(min_volume=1.0, unpinch=True, prune_slivers=True)
        tm_clean = _as_trimesh(cleaned)
        assert tm_clean.is_watertight
        assert len(tm_clean.split(only_watertight=False)) == 1
        assert pytest.approx(tm_clean.volume, rel=1e-2) == 9000.0

        # Also test via CADExporter.export(..., cleanup=True)
        stl_path = tmp_path / "cleaned.stl"
        CADExporter.export(dirty, stl_path, cleanup=True, min_volume=1.0)
        assert stl_path.exists()
        reloaded = trimesh.load(str(stl_path))
        assert reloaded.is_watertight
        assert len(reloaded.split(only_watertight=False)) == 1
        assert pytest.approx(reloaded.volume, rel=1e-2) == 9000.0

        # And export_to_bytes with cleanup=True
        raw_bytes = CADExporter.export_to_bytes(dirty, "stl", cleanup=True, min_volume=1.0)
        assert len(raw_bytes) > 84

    def test_cad_save_cli_cleanup_flag(self, tmp_path: Path):
        from cad import save as cad_save

        parser = cad_save.build_arg_parser()
        args = parser.parse_args(["-o", "out.stl", "--cleanup", "--min-volume", "2.5", "--unpinch-offset", "0.003"])
        assert args.cleanup is True
        assert args.min_volume == pytest.approx(2.5)
        assert args.unpinch_offset == pytest.approx(0.003)

        code = (
            "import numpy as np\n"
            "from cad.scene import BoxModel, CADPart, OriginMode\n"
            "b1 = BoxModel(20, 20, 10, origin_mode=OriginMode.GROUND)\n"
            "b2 = BoxModel(0.5, 0.5, 0.5, origin_mode=OriginMode.GROUND).translate(40, 0, 0)\n"
            "v1, f1 = b1.get_vertices(), b1.get_faces()\n"
            "v2, f2 = b2.get_vertices(), b2.get_faces() + len(v1)\n"
            "model = CADPart('DirtyCLI', vertices=np.vstack([v1, v2]), faces=np.vstack([f1, f2]))\n"
        )
        out_stl = tmp_path / "cli_cleaned.stl"
        cad_save.main(["--code", code, "-o", str(out_stl), "--cleanup", "--min-volume", "1.0"])
        assert out_stl.exists()
        reloaded = trimesh.load(str(out_stl))
        assert reloaded.is_watertight
        assert len(reloaded.split(only_watertight=False)) == 1
        assert pytest.approx(reloaded.volume, rel=1e-2) == 4000.0


# ==============================================================================
# 3. Radial / Impact-Oriented Placement Helpers
# ==============================================================================


class TestRadialPlacementModifiers:
    def test_radial_frame_matrix_orthonormal_and_outward_tilt(self):
        R = radial_frame_matrix(angle_deg=90.0, tilt_out_deg=30.0, roll_deg=10.0, yaw_offset_deg=25.0)
        assert R.shape == (3, 3)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-5)
        assert pytest.approx(float(np.linalg.det(R)), abs=1e-5) == 1.0

        # With roll=0, yaw=0 at angle=0 (+X radial), local +Z should tilt toward +X by sin(30°)
        R0 = radial_frame_matrix(angle_deg=0.0, tilt_out_deg=30.0)
        z_world = R0 @ np.array([0.0, 0.0, 1.0], dtype=np.float32)
        np.testing.assert_allclose(z_world, [0.5, 0.0, math.cos(math.radians(30.0))], atol=1e-5)

        # At angle=90° (+Y radial), local +Z should tilt toward +Y by sin(30°)
        R90 = radial_frame_matrix(angle_deg=90.0, tilt_out_deg=30.0)
        z_world_90 = R90 @ np.array([0.0, 0.0, 1.0], dtype=np.float32)
        np.testing.assert_allclose(z_world_90, [0.0, 0.5, math.cos(math.radians(30.0))], atol=1e-5)

    def test_radial_tilt_and_radial_pattern(self):
        proto = RockModel(size=(12.0, 10.0, 20.0), seed=5, name="Shard")
        placed = radial_tilt(
            proto,
            angle_deg=180.0,
            radius=40.0,
            z=5.0,
            tilt_out_deg=25.0,
            center=(10.0, 0.0, 0.0),
        )
        np.testing.assert_allclose(placed.position, [-30.0, 0.0, 5.0], atol=1e-4)
        # Top of shard should flare outward toward -X (further negative than base x=-30)
        verts = placed.get_vertices()
        top_v = verts[np.argmax(verts[:, 2])]
        assert top_v[0] < -32.0

        # radial_pattern with multiple distinct rocks & per-item tilts
        rocks = [RockModel(size=(10.0, 8.0, 16.0), seed=10 + i, name=f"R{i}") for i in range(4)]
        ring = radial_pattern(
            rocks,
            radius=[35.0, 40.0],
            z=4.0,
            tilt_out_deg=[20.0, 30.0],
            roll_deg=[-5.0, 5.0],
            name="ImpactRing",
        )
        assert len(ring.children) == 4
        # Child 0 at 0° with r=35, Child 1 at 90° with r=40
        np.testing.assert_allclose(ring.children[0].position, [35.0, 0.0, 4.0], atol=1e-4)
        np.testing.assert_allclose(ring.children[1].position, [0.0, 40.0, 4.0], atol=1e-4)


# ==============================================================================
# 4. Instant Viewport Snapshot via cad-bridge
# ==============================================================================


class TestBridgeInstantSnapshot:
    def test_post_screenshot_grabs_live_framebuffer_directly(self, tmp_path: Path):
        fake_frame = np.zeros((120, 160, 4), dtype=np.uint8)
        fake_frame[:, :, 0] = 40
        fake_frame[:, :, 1] = 120
        fake_frame[:, :, 2] = 200
        fake_frame[:, :, 3] = 255

        mock_renderer = SimpleNamespace(
            get_last_frame_rgba=lambda: fake_frame.copy(),
            camera=None,
        )
        mock_bridge = SimpleNamespace(
            get_active_model=lambda: BoxModel(10.0, 10.0, 10.0),
            app=SimpleNamespace(renderer=mock_renderer),
            _find_object_by_name=lambda m, n: None,
        )

        out_png = tmp_path / "live_snap.png"
        ctx = RequestContext(
            bridge=mock_bridge,
            method="POST",
            path="/snapshot",
            raw_path="/snapshot",
            data={"filepath": str(out_png)},
        )
        status, body = PostScreenshotRequest().handle(ctx)

        assert status == HTTPStatus.OK
        assert body["source"] == "live_framebuffer"
        assert body["views"] == ["live"]
        assert body["width"] == 160
        assert body["height"] == 120
        assert out_png.exists()

        # Verify resize when width/height are explicitly requested
        out_resized = tmp_path / "live_resized.png"
        ctx2 = RequestContext(
            bridge=mock_bridge,
            method="POST",
            path="/snapshot",
            raw_path="/snapshot",
            data={"filepath": str(out_resized), "live": True, "width": 320, "height": 240},
        )
        status2, body2 = PostScreenshotRequest().handle(ctx2)
        assert status2 == HTTPStatus.OK
        assert body2["source"] == "live_framebuffer"
        assert body2["width"] == 320
        assert body2["height"] == 240
        assert out_resized.exists()

    def test_snapshot_cli_parser_and_command(self):
        parser = build_parser()
        args = parser.parse_args(["snapshot", "preview.png", "--live", "--resolution", "640x480", "--json"])
        assert args.command == "snapshot"
        assert args.target == "preview.png"
        assert args.live is True
        assert args.resolution == "640x480"

        captured = {}

        class DummyCtx:
            def send_command(self, endpoint, payload):
                captured["endpoint"] = endpoint
                captured["payload"] = payload
                return {"status": "ok", "filepath": payload["filepath"], "width": 640, "height": 480, "source": "live_framebuffer", "views": ["live"]}

        res = ScreenshotCommand().execute(args, DummyCtx())
        assert captured["endpoint"] == "screenshot"
        assert captured["payload"]["live"] is True
        assert captured["payload"]["width"] == 640
        assert captured["payload"]["height"] == 480
        assert res["source"] == "live_framebuffer"


# ==============================================================================
# 5. End-to-End Diorama Pipeline Smoke Test
# ==============================================================================


def test_end_to_end_diorama_base_watertight_stl(tmp_path: Path):
    stone_noise = CompositeNoise(
        generators=[
            FBMNoise(PerlinNoise(seed=42), octaves=3, frequency=0.05, amplitude=1.2),
            VoronoiNoise(seed=42, frequency=0.06, mode="crack", crack_width=0.1, amplitude=2.5),
        ],
        combiner=lambda relief, crack: relief - crack,
    )
    deck = TerrainModel(
        noise=stone_noise,
        mode="polar",
        radius=50.0,
        height=12.0,
        radial_segments=16,
        angular_segments=48,
    )
    shards = [
        RockModel(size=(16.0, 12.0, 20.0), num_planes=14, angularity=0.6, flat_bottom=True, taper_top=0.3, seed=50 + i)
        for i in range(4)
    ]
    ring = radial_pattern(shards, radius=38.0, z=5.0, tilt_out_deg=25.0)

    combined = deck
    for shard in ring.children:
        combined = combined.union(shard)

    stl_out = tmp_path / "diorama.stl"
    CADExporter.export(combined, stl_out, cleanup=True, min_volume=2.0)
    reloaded = trimesh.load(str(stl_out))
    assert reloaded.is_watertight
    assert len(reloaded.split(only_watertight=False)) == 1
    assert reloaded.volume > 50000.0


def test_async_scene_load_progress_and_generation_cancellation():
    import threading
    import time
    from cad.scene.base import BaseScene
    from cad.scene.loader import SceneEntry
    from cad.view import SceneViewerApp

    gate = threading.Event()
    reported_event = threading.Event()

    class SlowScene(BaseScene):
        name = "SlowScene"
        def __init__(self):
            super().__init__()
            self.report_progress(0.45, "Carving Voronoi cracks...")
            reported_event.set()
            gate.wait(timeout=2.0)
            self.model = BoxModel(10.0, 10.0, 10.0)
        def construct_model(self):
            return self.model

    class FastScene(BaseScene):
        name = "FastScene"
        def __init__(self):
            super().__init__()
            self.model = BoxModel(20.0, 20.0, 20.0)
        def construct_model(self):
            return self.model

    app = SceneViewerApp.__new__(SceneViewerApp)
    app._gui_running = True
    app._scene_load_lock = threading.Lock()
    app._scene_load_generation = 0
    app._scene_loading = False
    app._scene_load_target_name = ""
    app._scene_load_start_time = 0.0
    app._scene_load_stage = ""
    app._scene_load_progress = None
    app._scene_load_result = None
    app._scene_load_thread = None
    app.active_scene = None
    app.active_scene_name = "FastScene"
    app.scene_names = ["SlowScene", "FastScene"]
    app.bridge = None
    app.window_width = 1280
    app.window_height = 720
    app.status_message = ""
    app.renderer = SimpleNamespace(
        render_mode="Shaded",
        mark_dirty=lambda reload_geometry=False: None,
        clear_custom_orbit_pivot=lambda: None,
        camera=SimpleNamespace(reset_view=lambda *a, **kw: None),
    )
    app.check_scene_hierarchy_changes = lambda model=None, force=False: None
    app.update_stats_ui = lambda force=False: None

    ui_events = []
    app._set_loading_ui = lambda visible, scene_name="", progress=None, stage="", elapsed_s=0.0: ui_events.append(
        (visible, scene_name, progress, stage)
    )

    slow_entry = SceneEntry(key="slow", display_name="SlowScene", stem="slow", module_name="slow", file_path=None, factory=SlowScene)
    fast_entry = SceneEntry(key="fast", display_name="FastScene", stem="fast", module_name="fast", file_path=None, factory=FastScene)

    # 1. Start slow load: initial state is indeterminate (progress=None, no fake percentage)
    assert app._start_async_scene_load("SlowScene", slow_entry, force_file_reload=False, reset_camera=False)
    assert app._scene_loading is True
    assert ui_events[0][0] is True
    assert ui_events[0][2] is None  # indeterminate before scene reports explicit progress

    # Wait until SlowScene pushes its real progress (0.45, "Carving Voronoi cracks...")
    assert reported_event.wait(timeout=2.0)
    app._poll_async_scene_load()
    assert ui_events[-1][0] is True
    assert ui_events[-1][1] == "SlowScene"
    assert ui_events[-1][2] == pytest.approx(0.45)
    assert ui_events[-1][3] == "Carving Voronoi cracks..."

    # 2. Switch to FastScene while SlowScene is still blocked -> SlowScene generation becomes stale
    assert app._start_async_scene_load("FastScene", fast_entry, force_file_reload=False, reset_camera=False)
    for _ in range(100):
        app._poll_async_scene_load()
        if not app._scene_loading:
            break
        time.sleep(0.01)

    assert app._scene_loading is False
    assert isinstance(app.active_scene, FastScene)
    assert app.active_scene_name == "FastScene"
    assert ui_events[-1][0] is False  # progress UI hidden on completion

    # Unblock SlowScene thread and ensure stale result does NOT overwrite FastScene
    gate.set()
    time.sleep(0.05)
    app._poll_async_scene_load()
    assert isinstance(app.active_scene, FastScene)


def test_properties_panel_resizable_width_clamping():
    from cad.view import SceneViewerApp

    dirty_calls = []
    app = SceneViewerApp.__new__(SceneViewerApp)
    app._gui_running = False
    app.window_width = 1200
    app.properties_panel_width = 380
    app._properties_panel_min_width = 220
    app.renderer = SimpleNamespace(mark_dirty=lambda reload_geometry=False: dirty_calls.append(reload_geometry))

    # Clamp below minimum
    assert app.set_properties_panel_width(100) == 220
    assert app.properties_panel_width == 220
    # Valid mid-range width
    assert app.set_properties_panel_width(500) == 500
    assert app.properties_panel_width == 500
    # Clamp above 65% of viewport width (780)
    assert app.set_properties_panel_width(1100) == 780
    assert app.properties_panel_width == 780
    assert dirty_calls == [False, False, False]

    # Responsive panel items auto-track visible panel width (ignoring horizontal scroll)
    from unittest.mock import patch
    configured = {}
    app._gui_running = True
    init_w = app._register_responsive_width("progress_scene_loading", margin=32)
    assert init_w == 780 - 32
    with patch("cad.view.dpg.get_viewport_client_width", return_value=1200), \
         patch("cad.view.dpg.does_item_exist", return_value=True), \
         patch("cad.view.dpg.configure_item", side_effect=lambda tag, **kw: configured.setdefault(tag, []).append(kw)):
        assert app.set_properties_panel_width(460) == 460
    assert configured["properties_panel"][-1]["width"] == 460
    assert configured["progress_scene_loading"][-1]["width"] == 428


def test_async_print_check_running_indicator():
    import threading
    import time
    from unittest.mock import patch
    from cad.view import SceneViewerApp

    gate = threading.Event()
    started = threading.Event()

    def slow_analyze(model, bed_spec="bambu"):
        started.set()
        gate.wait(timeout=2.0)
        return SimpleNamespace(
            is_watertight=True,
            is_manifold=True,
            floating_objects_count=0,
            component_count=1,
            fits_bed=True,
            overhang_area_mm2=0.0,
            overhang_percentage=0.0,
            estimated_support_volume_mm3=0.0,
            bed_contact_area_mm2=100.0,
            summary_text=lambda: "OK",
        )

    app = SceneViewerApp.__new__(SceneViewerApp)
    app._gui_running = True
    app._print_check_lock = threading.Lock()
    app._print_check_running = False
    app._print_check_start_time = 0.0
    app._print_check_result = None
    app.status_message = ""
    app.get_model_safe = lambda: BoxModel(10.0, 10.0, 10.0)

    ui_states = []
    applied_reports = []
    app._set_print_check_ui_running = lambda running, elapsed_s=0.0: ui_states.append(running)
    app._apply_printability_report = lambda rep: applied_reports.append(rep)

    with patch("cad.view.analyze_printability", side_effect=slow_analyze), patch(
        "cad.view.dpg.does_item_exist", return_value=False
    ):
        app.run_printability_check()
        assert started.wait(timeout=2.0)
        assert app._print_check_running is True
        assert ui_states[-1] is True

        # Polling while still running keeps running indicator active
        app._poll_async_print_check()
        assert ui_states[-1] is True

        # Finish analysis and poll -> applies report & resets running indicator
        gate.set()
        for _ in range(100):
            app._poll_async_print_check()
            if not app._print_check_running:
                break
            time.sleep(0.01)

    assert app._print_check_running is False
    assert ui_states[-1] is False
    assert len(applied_reports) == 1


def test_deferred_initial_scene_load_on_viewer_startup(tmp_path):
    """Verify defer_initial_load=True opens viewer with EmptyScene first, then loads target scene asynchronously."""
    import time
    from cad.scene.loader import is_sandbox_enabled, set_sandbox_mode
    from cad.view import SceneViewerApp, EmptyScene
    from cad.viewer.cli import build_arg_parser, resolve_cli_launch_options

    scenes_dir = tmp_path / "scenes"
    scenes_dir.mkdir()
    marker = tmp_path / "built.txt"
    (scenes_dir / "heavy_scene.py").write_text(
        "from pathlib import Path\n"
        "from cad.scene import CadScene, BoxModel\n"
        "class HeavyScene(CadScene):\n"
        "    name = 'Heavy Scene'\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        f"        Path({str(marker)!r}).write_text('built', encoding='utf-8')\n"
        "        self.report_progress(0.5, 'Building heavy mesh...')\n"
        "        self.model = self.construct_model()\n"
        "    def construct_model(self):\n"
        "        return BoxModel(25, 25, 25)\n",
        encoding="utf-8",
    )

    # 1. CLI launch options enable defer_initial_load=True by default
    args = build_arg_parser().parse_args(["-d", str(scenes_dir)])
    launch_opts = resolve_cli_launch_options(args)
    assert launch_opts["defer_initial_load"] is True

    # Run in-process so the test's marker file write outside a trusted project is allowed
    prev_sandbox = is_sandbox_enabled()
    set_sandbox_mode(False)
    try:
        # 2. Instantiating with defer_initial_load=True does NOT build the heavy scene yet
        app = SceneViewerApp(
            scenes_dir=str(scenes_dir),
            start_bridge=False,
            use_opengl=False,
            defer_initial_load=True,
        )
        assert isinstance(app.active_scene, EmptyScene)
        assert not marker.exists()
        assert app._pending_initial_scene_entry is not None

        # 3. Triggering the deferred async load builds the scene in background and finalizes it
        pending_name, pending_entry = app._pending_initial_scene_entry
        app._pending_initial_scene_entry = None
        app._apply_init_overrides_on_next_finalize = True
        app._start_async_scene_load(pending_name, pending_entry, force_file_reload=False, reset_camera=True)

        deadline = time.perf_counter() + 5.0
        while app._scene_loading and time.perf_counter() < deadline:
            app._poll_async_scene_load()
            time.sleep(0.02)

        assert not app._scene_loading
        assert marker.exists()
        assert app.active_scene.__class__.__name__ == "HeavyScene"
        assert app._apply_init_overrides_on_next_finalize is False
        assert app.get_model_safe() is not None
    finally:
        set_sandbox_mode(prev_sandbox)

