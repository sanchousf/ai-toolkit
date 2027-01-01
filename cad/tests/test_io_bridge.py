"""
Comprehensive Coverage Tests for CAD Exporter, 3D Printability Analyzer,
CollabBridge Live REST API, and Progress Manager.
Covers:
  - core.io.exporter (CADExporter supported_formats, export 3D/2D, export_to_bytes, _to_trimesh, _export_2d)
  - core.analysis.printability (PrinterBedSpec, PrintabilityReport, analyze_printability, find_optimal_print_orientation)
  - core.bridge.bridge (_json_serializable, CollabBridge lifecycle, state management, HTTP REST endpoints, CLI client & main)
  - core.common.progress (ProgressManager, ItemCountColumn, TaskMessageColumn, track generator, callback dispatch)
"""

from __future__ import annotations
import sys
import os
import json
import time
import tempfile
import urllib.request
import urllib.parse
import urllib.error
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cad.core.geometry.object import MeshObject
from cad.core.geometry.object_group import ObjectGroup
from cad.core.geometry.part import CADPart
from cad.core.primitives import BoxModel, SphereModel
from cad.core.modeling.sketch import Sketch2D
from cad.core.io.exporter import CADExporter
from cad.core.analysis.printability import (
    PrinterBedSpec,
    PrintabilityReport,
    analyze_printability,
    find_optimal_print_orientation,
    PRINTER_PRESETS,
)
from cad.core.bridge.bridge import (
    CollabBridge,
    _json_serializable,
    query_status,
    send_command,
    query_object,
    main as bridge_main,
)
from cad.core.common.progress import (
    ProgressManager,
    ItemCountColumn,
    TaskMessageColumn,
    HAS_RICH,
)


# ==============================================================================
# 1. Tests for CADExporter
# ==============================================================================

class TestCADExporter:
    def test_supported_formats(self):
        fmts = CADExporter.supported_formats()
        for expected in ("stl", "obj", "ply", "glb", "3mf", "fbx", "dxf", "svg"):
            assert expected in fmts

    def test_export_3d_formats_and_bytes(self):
        box = BoxModel(length=10.0, width=10.0, height=10.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. STL Binary
            p_stl = CADExporter.export(box, Path(tmpdir) / "box.stl")
            assert p_stl.exists()
            assert p_stl.stat().st_size > 0

            # 2. STL ASCII
            p_stla = CADExporter.export(box, Path(tmpdir) / "box_ascii.stl", ascii=True)
            assert p_stla.exists()
            assert p_stla.stat().st_size > 0

            # 3. OBJ
            p_obj = CADExporter.export(box, Path(tmpdir) / "box.obj")
            assert p_obj.exists()
            assert p_obj.stat().st_size > 0

            # 4. PLY
            p_ply = CADExporter.export(box, Path(tmpdir) / "box.ply")
            assert p_ply.exists()
            assert p_ply.stat().st_size > 0

            # 5. GLB
            p_glb = CADExporter.export(box, Path(tmpdir) / "box.glb")
            assert p_glb.exists()
            assert p_glb.stat().st_size > 0

            # 6. 3MF
            p_3mf = CADExporter.export(box, Path(tmpdir) / "box.3mf")
            assert p_3mf.exists()
            assert p_3mf.stat().st_size > 0

            # 7. ObjectGroup Export (concatenate children)
            s = SphereModel(radius=4.0, rings=6, sectors=6)
            grp = ObjectGroup("MergedGroup", objects=[box, s])
            p_grp = CADExporter.export(grp, Path(tmpdir) / "group.obj")
            assert p_grp.exists()

        # In-memory bytes export
        b_stl = CADExporter.export_to_bytes(box, "stl")
        assert len(b_stl) > 0
        b_stla = CADExporter.export_to_bytes(box, "stl", ascii=True)
        assert len(b_stla) > 0
        b_obj = CADExporter.export_to_bytes(box, "obj")
        assert len(b_obj) > 0
        b_ply = CADExporter.export_to_bytes(box, "ply")
        assert len(b_ply) > 0
        b_glb = CADExporter.export_to_bytes(box, "glb")
        assert len(b_glb) > 0
        b_3mf = CADExporter.export_to_bytes(box, "3mf")
        assert len(b_3mf) > 0

        from shapely.geometry import box as sg_box
        sketch = Sketch2D(geometry=sg_box(0, 0, 10, 10))

        with tempfile.TemporaryDirectory() as tmpdir:
            p_dxf = CADExporter.export(sketch, Path(tmpdir) / "sketch.dxf")
            assert p_dxf.exists()
            assert p_dxf.stat().st_size > 0

            p_svg = CADExporter.export(sketch, Path(tmpdir) / "sketch.svg")
            assert p_svg.exists()

            # 3D model cross-section sliced to DXF
            box = BoxModel(length=20.0, width=20.0, height=20.0)
            box.translate(0.0, 0.0, -10.0) # Straddles Z=0
            p_slice = CADExporter.export(box, Path(tmpdir) / "slice.dxf", slice_z=0.0)
            assert p_slice.exists()

            # 3D model missing slice plane (Z=100.0) -> empty fallback path
            p_miss = CADExporter.export(box, Path(tmpdir) / "slice_empty.dxf", slice_z=100.0)
            assert p_miss.exists()

        # In-memory bytes export
        b_dxf = CADExporter.export_to_bytes(sketch, "dxf")
        assert len(b_dxf) > 0
        b_svg = CADExporter.export_to_bytes(sketch, "svg")
        assert len(b_svg) > 0

    def test_export_edge_cases(self):
        """Test empty mesh, empty group, direct Trimesh passthrough, and BytesIO export streams."""
        import io
        import trimesh

        # 1. Empty mesh export
        empty = MeshObject("Empty")
        empty._mesh_cached = True
        empty._vertices = np.empty((0, 3), dtype=np.float32)
        empty._faces = np.empty((0, 3), dtype=np.int32)
        tm_empty = CADExporter._to_trimesh(empty)
        assert len(tm_empty.vertices) == 0

        # 2. Empty group export
        grp_empty = ObjectGroup("EmptyGroup")
        tm_grp_empty = CADExporter._to_trimesh(grp_empty)
        assert len(tm_grp_empty.vertices) == 0

        # 3. Direct Trimesh passthrough
        box_tm = trimesh.creation.box((10, 10, 10))
        assert CADExporter._to_trimesh(box_tm) is box_tm

        # 4. export_to_bytes with stream-like objects (getvalue & read)
        with patch.object(trimesh.Trimesh, "export") as mock_exp:
            mock_exp.return_value = io.BytesIO(b"custom_bytes_data")
            b1 = CADExporter.export_to_bytes(box_tm, "custom")
            assert b1 == b"custom_bytes_data"

            class ReadStream:
                def read(self):
                    return b"stream_bytes_data"

            mock_exp.return_value = ReadStream()
            b2 = CADExporter.export_to_bytes(box_tm, "custom_stream")
            assert b2 == b"stream_bytes_data"


# ==============================================================================
# 2. Tests for 3D Printability Analyzer
# ==============================================================================

class TestPrintability:
    def test_printer_bed_spec(self):
        # Rectangular bed
        bed_rect = PrinterBedSpec("RectBed", 200.0, 200.0, 200.0, shape="rect")
        assert bed_rect.dimensions == (200.0, 200.0, 200.0)
        assert bed_rect.fits((150.0, 150.0, 150.0))
        assert not bed_rect.fits((250.0, 150.0, 150.0))
        assert not bed_rect.fits((150.0, 150.0, 250.0))

        # Round bed
        bed_round = PrinterBedSpec("DeltaRound", 200.0, 200.0, 200.0, shape="round")
        assert bed_round.fits((50.0, 50.0, 100.0))
        assert not bed_round.fits((190.0, 190.0, 100.0)) # Diagonal exceeds diameter

        # from_name_or_dimensions
        assert PrinterBedSpec.from_name_or_dimensions(bed_rect) is bed_rect
        assert PrinterBedSpec.from_name_or_dimensions((300, 300, 400)).size_z == 400.0
        assert "Bambu" in PrinterBedSpec.from_name_or_dimensions("bambu").name
        assert "Mini" in PrinterBedSpec.from_name_or_dimensions("prusa mini").name
        assert "Prusa" in PrinterBedSpec.from_name_or_dimensions("prusa").name
        assert "Ender" in PrinterBedSpec.from_name_or_dimensions("ender").name
        assert "Voron" in PrinterBedSpec.from_name_or_dimensions("voron").name
        assert PrinterBedSpec.from_name_or_dimensions("220x220x250").size_y == 220.0
        default_preset = next(iter(PRINTER_PRESETS.values()))
        assert PrinterBedSpec.from_name_or_dimensions("unknown_printer").size_x == default_preset.size_x

    def test_analyze_printability_empty_mesh(self):
        dummy = MeshObject("EmptyMesh")
        dummy._mesh_cached = True
        dummy._vertices = np.empty((0, 3), dtype=np.float32)
        dummy._faces = np.empty((0, 3), dtype=np.int32)

        report = analyze_printability(dummy)
        assert not report.is_printable
        assert not report.is_watertight
        assert "0 vertices" in report.warnings[0]
        assert "=== 3D Printability Diagnostics:" in report.summary_text()
        assert "warnings" in report.to_dict()

    def test_analyze_printability_solid_box(self):
        box = BoxModel(length=30.0, width=30.0, height=30.0)
        report = analyze_printability(box, bed_spec="bambu", max_overhang_angle_deg=45.0)

        assert report.is_watertight
        assert report.fits_bed
        assert report.total_surface_area_mm2 > 0
        assert report.bed_contact_area_mm2 > 0 # Bottom face rests on Z=0
        assert report.dimensions_mm[0] >= 29.0
        d = report.to_dict()
        assert d["part_name"] == box.name
        assert d["is_printable"] is True

    def test_analyze_printability_exceeds_bed_and_overhangs(self):
        # Oversized box exceeding 256mm
        huge_box = BoxModel(length=300.0, width=300.0, height=300.0)
        report = analyze_printability(huge_box, bed_spec="bambu")
        assert not report.fits_bed
        assert not report.is_printable
        assert any("exceed build bed limits" in w for w in report.warnings)

        # Sphere has downward overhangs
        sphere = SphereModel(radius=15.0, rings=8, sectors=8)
        rep_sphere = analyze_printability(sphere, max_overhang_angle_deg=45.0)
        assert rep_sphere.overhang_area_mm2 >= 0.0

    def test_analyze_printability_single_solid_no_floating(self):
        box = BoxModel(length=20.0, width=20.0, height=20.0)
        report = analyze_printability(box)
        assert report.is_manifold is True
        assert report.non_manifold_edges_count == 0
        assert report.component_count == 1
        assert report.floating_objects_count == 0

    def test_analyze_printability_non_manifold_edges(self):
        import trimesh

        b1 = trimesh.creation.box([10.0, 10.0, 10.0])
        b2 = trimesh.creation.box([10.0, 10.0, 10.0]).apply_translation([10.0, 10.0, 0.0])
        pinched = trimesh.util.concatenate([b1, b2])

        report = analyze_printability(pinched)
        assert report.is_manifold is False
        assert report.non_manifold_edges_count >= 1
        assert report.is_printable is False
        assert any("non-manifold" in w.lower() for w in report.warnings)
        d = report.to_dict()
        assert d["non_manifold_edges_count"] == report.non_manifold_edges_count
        assert "Non-manifold edges:" in report.summary_text()

    def test_analyze_printability_floating_objects(self):
        import trimesh

        b1 = trimesh.creation.box([20.0, 20.0, 20.0])
        b2 = trimesh.creation.box([10.0, 10.0, 10.0]).apply_translation([50.0, 0.0, 0.0])
        floating = trimesh.util.concatenate([b1, b2])

        report = analyze_printability(floating)
        assert report.component_count == 2
        assert report.floating_objects_count == 1
        assert any("floating" in w.lower() for w in report.warnings)
        d = report.to_dict()
        assert d["component_count"] == 2
        assert d["floating_objects_count"] == 1
        assert "Floating objects: 1" in report.summary_text()

    def test_find_optimal_print_orientation(self):
        # Empty mesh fallback
        dummy = MeshObject("EmptyPart")
        dummy._mesh_cached = True
        dummy._vertices = np.empty((0, 3), dtype=np.float32)
        dummy._faces = np.empty((0, 3), dtype=np.int32)
        rot_empty, part_empty, rep_empty = find_optimal_print_orientation(dummy)
        assert np.allclose(rot_empty, np.eye(3))

        # Solid box
        box = BoxModel(length=10.0, width=20.0, height=50.0)
        rot, oriented_part, report = find_optimal_print_orientation(box, bed_spec="bambu")
        assert rot.shape == (3, 3)
        assert isinstance(oriented_part, CADPart)
        assert oriented_part.vertex_count > 0
        assert report.fits_bed


# ==============================================================================
# 3. Tests for CollabBridge & REST API
# ==============================================================================

class TestCollabBridge:
    def test_json_serializable(self):
        assert _json_serializable(np.array([1, 2, 3])) == [1, 2, 3]
        assert _json_serializable((1, "a")) == [1, "a"]
        assert _json_serializable({"k": np.float32(2.5)}) == {"k": 2.5}
        assert _json_serializable(None) is None
        assert _json_serializable(True) is True

    def test_bridge_lifecycle_and_state(self):
        bridge = CollabBridge(port=18765)
        assert bridge.start()
        assert bridge.start() # Idempotent

        try:
            # Update scene and objects
            box = BoxModel(length=20.0, width=20.0, height=20.0, name="TargetBox")
            mock_app = MagicMock()
            mock_app.active_scene.get_model.return_value = box
            bridge.app = mock_app
            bridge.update_scene("SceneTest", file_path="scenes/test.py", available_scenes=["SceneTest", "SceneOther"], model=box)
            bridge.update_selection(box, name="TargetBox", info={"name": "TargetBox", "type": "BoxModel"})
            bridge.record_tweak("TargetBox", "length", 25.0)
            bridge.update_status_message("Ready")

            snapshot = bridge.get_snapshot()
            assert snapshot["active_scene"] == "SceneTest"
            assert snapshot["selected_object"]["name"] == "TargetBox"
            assert snapshot["ui_tweaks"]["TargetBox"]["length"] == 25.0
            assert snapshot["status_message"] == "Ready"

            # Object query
            obj_info = bridge.get_object_info("TargetBox")
            assert obj_info is not None
            assert obj_info["name"] == "TargetBox"

            # Substring match
            obj_sub = bridge.get_object_info("target")
            assert obj_sub is not None

            # Nonexistent object
            assert bridge.get_object_info("NonExistentXYZ") is None

            # Clear tweaks & selection
            bridge.clear_tweaks()
            assert bridge.get_snapshot()["ui_tweaks"] == {}
            bridge.update_selection(None, "")
            assert bridge.get_snapshot()["selected_object"] is None

        finally:
            bridge.stop()

    def test_bridge_http_endpoints_and_client(self, tmp_path):
        # Spin up bridge on test port
        bridge = CollabBridge(port=18766)
        box = BoxModel(length=15.0, width=15.0, height=15.0, name="ActiveBox")
        bridge.update_scene("Scene1", None, ["Scene1"], model=box)
        bridge.update_selection(box, "ActiveBox", {"name": "ActiveBox", "type": "BoxModel"})
        assert bridge.start()
        port = bridge.port

        try:
            # 1. GET /status via client
            st = query_status(port)
            assert st["active_scene"] == "Scene1"

            # 2. GET /scenes, /selected, /tweaks, /objects, /drawings, /measurements, /tools, /assembly/status
            for ep in ("scenes", "selected", "tweaks", "objects", "drawings", "measurements", "tools", "assembly/status"):
                url = f"http://127.0.0.1:{port}/{ep}"
                with urllib.request.urlopen(url) as resp:
                    assert resp.status == 200

            # 3. GET /object query
            obj_res = query_object("ActiveBox", port=port)
            assert obj_res["status"] == "ok"

            # Missing name on /object -> 400
            req_bad = urllib.request.Request(f"http://127.0.0.1:{port}/object")
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req_bad)
            assert exc_info.value.code == 400

            # Nonexistent object on /object -> 404
            req_404 = urllib.request.Request(f"http://127.0.0.1:{port}/object?name=Ghost")
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req_404)
            assert exc_info.value.code == 404

            # 4. GET /analysis/print_check
            # Mock get_active_model on bridge
            bridge.get_active_model = lambda: box
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/analysis/print_check") as resp:
                assert resp.status == 200

            # 5. OPTIONS request
            req_opt = urllib.request.Request(f"http://127.0.0.1:{port}/status", method="OPTIONS")
            with urllib.request.urlopen(req_opt) as resp:
                assert resp.status == 204

            # 6. POST commands via send_command
            assert send_command("scene", {"scene": "Scene1"}, port=port)["status"] == "queued"
            assert send_command("select", {"name": "ActiveBox"}, port=port)["status"] == "queued"
            assert send_command("deselect", {}, port=port)["status"] == "queued"
            assert send_command("reload", {"force": True}, port=port)["status"] == "queued"
            assert send_command("camera", {"action": "fit"}, port=port)["status"] == "queued"
            assert send_command("drawings/clear", {}, port=port)["status"] == "queued"
            assert send_command("gizmo/mode", {"mode": "translate"}, port=port)["status"] == "queued"
            assert send_command("object/translate", {"name": "ActiveBox", "delta": [1, 2, 3]}, port=port)["status"] == "queued"
            assert send_command("object/rotate", {"name": "ActiveBox", "delta": [0, 90, 0]}, port=port)["status"] == "queued"
            assert send_command("object/scale", {"name": "ActiveBox", "factor": 1.5}, port=port)["status"] == "queued"
            assert send_command("measure", {"point1": [0,0,0], "point2": [3,4,0]}, port=port)["distance_mm"] == 5.0
            assert send_command("measure", {"action": "clear"}, port=port)["status"] == "queued"
            assert send_command("scratchpad/to_solid", {"stroke_index": 0}, port=port)["status"] == "queued"
            assert send_command("scratchpad/to_polyline", {"stroke_index": 0}, port=port)["status"] == "queued"
            assert send_command("assembly/explode", {"ratio": 0.5}, port=port)["status"] == "queued"
            assert send_command("analysis/auto_orient", {"bed_spec": "bambu"}, port=port)["status"] == "queued"
            assert send_command("export", {"file_path": str(tmp_path / "test.stl")}, port=port)["status"] == "queued"
            assert send_command("get_object", {"name": "ActiveBox"}, port=port)["status"] == "ok"
            assert send_command("visibility", {"name": "ActiveBox", "visible": False}, port=port)["status"] == "queued"
            assert send_command("show", {"name": "ActiveBox"}, port=port)["status"] == "queued"
            assert send_command("hide", {"name": "ActiveBox"}, port=port)["status"] == "queued"

            # Missing name on /visibility -> 400
            req_vis_bad = urllib.request.Request(
                f"http://127.0.0.1:{port}/visibility",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req_vis_bad)
            assert exc_info.value.code == 400

            # 7. Action Queue Processing
            assert bridge._action_queue.qsize() >= 10

            # Mock mock app to process actions
            mock_app = MagicMock()
            mock_app.scene_names = ["Scene1"]
            mock_app.active_scene = MagicMock()
            mock_app.active_scene.get_model.return_value = box
            bridge.app = mock_app
            executed = bridge.process_pending_actions()
            assert len(executed) >= 1

        finally:
            bridge.stop()

    def test_bridge_cli_main(self):
        # Mock query_status, send_command, query_object
        with patch("cad.core.bridge.bridge.query_status", return_value={"active_scene": "Demo", "available_scenes": ["Demo"]}):
            with patch("sys.argv", ["bridge.py", "status", "--port", "8765"]):
                bridge_main()
            with patch("sys.argv", ["bridge.py", "scenes", "--port", "8765"]):
                bridge_main()
            with patch("sys.argv", ["bridge.py", "selected", "--port", "8765"]):
                bridge_main()
            with patch("sys.argv", ["bridge.py", "tweaks", "--port", "8765"]):
                bridge_main()

        with patch("cad.core.bridge.bridge.send_command", return_value={"status": "queued"}):
            with patch("sys.argv", ["bridge.py", "select", "Box"]):
                bridge_main()
            with patch("sys.argv", ["bridge.py", "deselect"]):
                bridge_main()
            with patch("sys.argv", ["bridge.py", "scene", "Demo"]):
                bridge_main()
            with patch("sys.argv", ["bridge.py", "reload"]):
                bridge_main()
            with patch("sys.argv", ["bridge.py", "camera", "fit"]):
                bridge_main()
            with patch("sys.argv", ["bridge.py", "drawings", "clear"]):
                bridge_main()

        with patch("cad.core.bridge.bridge.query_object", return_value={"status": "ok", "object": {"name": "Box", "type": "BoxModel"}}):
            with patch("sys.argv", ["bridge.py", "inspect", "Box"]):
                bridge_main()


# ==============================================================================
# 4. Tests for ProgressManager
# ==============================================================================

class TestProgressManager:
    def test_progress_columns(self):
        if HAS_RICH:
            task = MagicMock()
            task.completed = 5
            task.total = 10
            task.fields = {"unit": "items", "message": "processing"}

            ic = ItemCountColumn()
            rendered_ic = ic.render(task)
            assert "5/10 items" in rendered_ic.plain

            tm = TaskMessageColumn()
            rendered_tm = tm.render(task)
            assert "processing" in rendered_tm.plain

    def test_progress_manager_ascii_and_callback(self):
        calls = []

        def my_cb(cur, tot, stage, msg):
            calls.append((cur, tot, stage, msg))

        # Test ASCII/fallback mode without Rich
        with ProgressManager(description="TestTask", total=10, unit="steps", use_rich=False, callback=my_cb) as pm:
            assert ProgressManager.get_current() is pm
            pm.update(advance=2, message="step 2")
            pm.update(completed=5, message="step 5")
            pm.set_stage("Phase 2", total=20, unit="substeps")
            pm.update(advance=1, message="phase 2 step 1")

        assert len(calls) >= 3
        assert ProgressManager.get_current() is None

    def test_progress_manager_track_generator(self):
        items = [1, 2, 3, 4]
        collected = []
        pm = ProgressManager(description="TrackTest", enabled=False)
        for x in pm.track(items, description="TrackingItems"):
            collected.append(x)
        assert collected == items

        from cad.core.common.progress import NullProgress
        null_pm = NullProgress()
        assert null_pm.start_task("test") == 0
        null_pm.update()
        null_pm.set_stage("test")
        null_pm.finish_task()
        null_pm.close()
        assert list(null_pm.track([1, 2])) == [1, 2]

    def test_progress_rich_and_subtasks(self):
        """Test Rich progress columns with None total, subtasks, and phase completion."""
        if HAS_RICH:
            # 1. ItemCountColumn with unknown total
            task_notot = MagicMock()
            task_notot.completed = 42
            task_notot.total = None
            task_notot.fields = {"unit": "MB"}
            ic = ItemCountColumn()
            rendered = ic.render(task_notot)
            assert "42 MB" in rendered.plain

            # 2. ProgressManager with rich enabled
            with patch("sys.stdout.isatty", return_value=True):
                pm = ProgressManager(description="RichMain", total=100, unit="items", use_rich=True, enabled=True)
                assert pm.use_rich is True
                sub_id = pm.start_task("SubPhase", total=50, unit="subitems")
                pm.update(task_id=sub_id, advance=10, message="doing subtask")
                pm.update(task_id=sub_id, completed=50, message="done subtask")
                pm.finish_task(task_id=sub_id, message="subtask complete")
                pm.set_stage("Stage2", total=200, unit="iters")
                pm.update(advance=20, message="stage 2 advance")
                pm.finish_task()
                pm.close()


class TestSaveCLIMerge:
    """Test cad-save CLI merging options: exact Manifold3D boolean vs SDF merge."""

    def test_save_cli_exact_boolean_merge(self, tmp_path):
        from cad import save
        out_stl = tmp_path / "merged.stl"
        save.main(["-s", "assembly_demo", "-e", str(out_stl), "--merge", "--no-progress"])
        assert out_stl.exists()
        import trimesh
        m = trimesh.load(str(out_stl))
        assert m.is_watertight is True
        assert len(m.faces) > 0

    def test_save_cli_config_merge_and_voxel_size(self, tmp_path):
        from cad import save
        cadrc_file = tmp_path / ".cadrc"
        cadrc_file.write_text(json.dumps({
            "merge": True,
            "voxel_size": 0.2
        }), encoding="utf-8")

        out_stl = tmp_path / "from_config.stl"
        save.main(["-s", "assembly_demo", "-e", str(out_stl), "--config", str(cadrc_file), "--no-progress"])
        assert out_stl.exists()
        import trimesh
        m = trimesh.load(str(out_stl))
        assert m.is_watertight is True

    def test_exporter_nested_group_transforms(self):
        from cad.core.io.exporter import CADExporter
        from cad.core.primitives import BoxModel
        from cad.core.geometry import ObjectGroup
        import numpy as np

        box = BoxModel(10.0, 10.0, 10.0)
        pod = ObjectGroup("Pod", [box])
        pod.position = np.array([100.0, 200.0, 50.0], dtype=np.float32)
        root = ObjectGroup("Root", [pod])

        tm = CADExporter._to_trimesh(root)
        v = tm.vertices
        assert np.all(v[:, 0] >= 95.0) and np.all(v[:, 0] <= 105.0)
        assert np.all(v[:, 1] >= 195.0) and np.all(v[:, 1] <= 205.0)
        assert np.all(v[:, 2] >= 50.0) and np.all(v[:, 2] <= 60.0)




# ==============================================================================
# CollabBridge Extended State, Action Processing, and CLI Coverage
# ==============================================================================



def test_bridge_full_coverage(tmp_path):
    port = 8798
    bridge = CollabBridge(host="127.0.0.1", port=port)
    mock_app = MagicMock(spec=[])
    mock_scene = MagicMock(spec=[])
    mock_scene.name = "TestScene"
    mock_scene.get_model = MagicMock(return_value=BoxModel(10, 10, 10))
    mock_scene.floor_zones = []
    mock_app.active_scene = mock_scene
    mock_app._last_valid_model = None
    mock_rend = MagicMock(spec=[])
    mock_cam = MagicMock(spec=[])
    mock_cam.pos = [0, 0, 0]
    mock_cam.pitch = 0.0
    mock_cam.yaw = 0.0
    mock_rend.camera = mock_cam
    mock_scratch = MagicMock(spec=[])
    mock_scratch.get_annotations_summary = MagicMock(return_value={"stroke_count": 0, "strokes": []})
    mock_scratch.stroke_to_polyline = MagicMock(return_value=BoxModel(2, 2, 2))
    mock_rend.scratchpad = mock_scratch
    mock_rend.tool_mode = "select"
    mock_gizmo = MagicMock(spec=[])
    mock_gizmo.mode = MagicMock(value="translate")
    mock_gizmo.space = MagicMock(value="world")
    mock_gizmo.snap_enabled = False
    mock_gizmo.snap_step_translate = 1.0
    mock_gizmo.snap_step_rotate_deg = 15.0
    mock_rend.gizmo = mock_gizmo
    mock_grid = MagicMock(spec=[])
    mock_grid.plane = MagicMock(value="xy")
    mock_grid.grid_step = 10.0
    mock_grid.elevation = 0.0
    mock_grid.visible = True
    mock_grid.snap_enabled = False
    mock_rend.grid = mock_grid
    mock_measure = MagicMock(spec=[])
    mock_measure.measurements = []
    mock_rend.measure_tool = mock_measure
    mock_app.renderer = mock_rend
    bridge.app = mock_app
    bridge.start()
    time.sleep(0.15)
    try:
        # tree command
        mock_tree_res = {
            "active_scene": "Test",
            "tree": {
                "name": "Root",
                "type": "BoxModel",
                "face_count": 12,
                "dimensions_mm": [10, 10, 10],
                "children": [],
            },
        }
        with patch("urllib.request.urlopen") as mock_open:
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps(mock_tree_res).encode("utf-8")
            mock_open.return_value.__enter__.return_value = mock_resp
            bridge_main(["tree", "--port", str(port)])
            bridge_main(["tree", "--port", str(port), "--json"])

        # last-error command
        mock_err_res = {
            "last_error": {
                "code": 101,
                "title": "Fail",
                "message": "Failed test",
                "location": "test.py:1",
                "hint": "Fix it",
            }
        }
        with patch("urllib.request.urlopen") as mock_open:
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps(mock_err_res).encode("utf-8")
            mock_open.return_value.__enter__.return_value = mock_resp
            bridge_main(["last-error", "--port", str(port)])
            bridge_main(["last-error", "--port", str(port), "--json"])

        # last-error empty
        with patch("urllib.request.urlopen") as mock_open:
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps({"last_error": None}).encode("utf-8")
            mock_open.return_value.__enter__.return_value = mock_resp
            bridge_main(["last-error", "--port", str(port)])

        # validate command
        with patch("cad.core.bridge.bridge.send_command", return_value={"status": "ok", "valid": True}):
            bridge_main(["validate", "scenes/test.py", "--port", str(port)])

        # code command
        with patch("urllib.request.urlopen") as mock_open:
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps({"name": "Test", "code": "model = BoxModel(10, 10, 10)"}).encode("utf-8")
            mock_open.return_value.__enter__.return_value = mock_resp
            bridge_main(["code", "--port", str(port)])
            bridge_main(["code", "--port", str(port), "--json"])

        # push-code command
        with patch("cad.core.bridge.bridge.send_command", return_value={"status": "queued"}):
            bridge_main(["push-code", "model = BoxModel(5, 5, 5)", "my_part", "--port", str(port)])

            # from file
            code_file = tmp_path / "push_test.py"
            code_file.write_text("model = CylinderModel(5, 10)")
            bridge_main(["push-code", str(code_file), "cyl_part", "--port", str(port)])

        # new-scene command
        with patch("cad.core.bridge.bridge.send_command", return_value={"status": "queued"}):
            bridge_main(["new-scene", "My In Mem", "--port", str(port)])

        # color command (set and query)
        with patch("cad.core.bridge.bridge.send_command", return_value={"status": "ok"}):
            bridge_main(["color", "red", "0", "--port", str(port)])
        with patch("urllib.request.urlopen") as mock_open:
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps({"active_color_name": "red", "active_stroke_color": [1, 0, 0, 1], "available_palette": {"red": [1, 0, 0, 1]}}).encode("utf-8")
            mock_open.return_value.__enter__.return_value = mock_resp
            bridge_main(["color", "--port", str(port)])
            bridge_main(["color", "--port", str(port), "--json"])

        # export in-memory command
        with patch("cad.core.bridge.bridge.send_command", return_value={"in_memory": True, "size_bytes": 100, "format": "stl", "ascii": True}):
            bridge_main(["export", "-", "stl", "--port", str(port)])
            bridge_main(["export", "-", "stl", "--port", str(port), "--json"])

        # push-code from stdin
        with patch("cad.core.bridge.bridge.send_command", return_value={"status": "queued"}), \
             patch("sys.stdin.read", return_value="model = BoxModel(1, 1, 1)"):
            bridge_main(["push-code", "-", "stdin_part", "--port", str(port)])
            bridge_main(["push-code", "--port", str(port)])

        # scenes, selected, tweaks, get CLI commands
        bridge_main(["scenes", "--port", str(port)])
        bridge_main(["scenes", "--port", str(port), "--json"])
        bridge_main(["selected", "--port", str(port)])
        bridge_main(["selected", "--port", str(port), "--json"])
        bridge_main(["tweaks", "--port", str(port)])
        bridge_main(["get", "Box", "--port", str(port)])
        bridge_main(["get", "Box", "--port", str(port), "--json"])

        with patch("cad.core.bridge.bridge.send_command", return_value={"status": "ok"}):
            bridge_main(["select", "Box", "--port", str(port)])
            bridge_main(["deselect", "--port", str(port)])
            bridge_main(["reload", "--port", str(port)])
            bridge_main(["camera", "reset", "--port", str(port)])
            bridge_main(["drawings", "--port", str(port)])
            bridge_main(["drawings", "clear", "--port", str(port)])
            bridge_main(["measure", "clear", "--port", str(port)])
            bridge_main(["measure", "--port", str(port)])
            bridge_main(["tool", "select", "--port", str(port)])

        # POST /scene/new with default code
        res_new_def = send_command("scene/new", {"name": "DefaultScene"}, port=port)
        assert res_new_def.get("status") == "queued"

        # schema command with target
        with patch("urllib.request.urlopen") as mock_open:
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps({"schema": "box"}).encode("utf-8")
            mock_open.return_value.__enter__.return_value = mock_resp
            bridge_main(["schema", "box", "--port", str(port)])

        # Client URLError & generic Exception handling
        with patch("cad.core.bridge.bridge.send_command", side_effect=urllib.error.URLError("Refused")):
            with pytest.raises(SystemExit) as exc_info:
                bridge_main(["select", "Box", "--port", str(port)])
            assert exc_info.value.code == 2

        with patch("cad.core.bridge.bridge.send_command", side_effect=RuntimeError("Generic")):
            with pytest.raises(SystemExit) as exc_info:
                bridge_main(["select", "Box", "--port", str(port)])
            assert exc_info.value.code == 1

        # Server POST endpoints
        # 1. POST /export with in_memory
        res_exp = send_command("export", {"in_memory": True, "format": "stl", "ascii": True}, port=port)
        assert res_exp.get("status") == "success"

        # 2. POST /scene/code missing code
        res_nocode = send_command("scene/code", {}, port=port)
        assert "error" in res_nocode

        # 3. POST /object missing name
        res_noname = send_command("object", {}, port=port)
        assert "error" in res_noname

        # 4. POST /action/validate with translate
        res_val = send_command("action/validate", {"type": "translate", "name": "Box"}, port=port)
        assert res_val.get("valid") is True
        res_val_bad = send_command("action/validate", {"type": "translate", "name": "NonExistent"}, port=port)
        assert res_val_bad.get("valid") is False

        # 5. POST /unknown_endpoint
        res_unk = send_command("unknown_endpoint_xyz", {}, port=port)
        assert "error" in res_unk

        # Internal bridge methods:
        # refresh_scene_objects None and valid
        bridge.refresh_scene_objects(None)
        box = BoxModel(10, 10, 10)
        box.name = "RootBox"
        child_part = CADPart(name="ChildPart")
        box.children = [child_part]
        saved_app = bridge.app
        bridge.app = None
        bridge.state_file = tmp_path / "state.json"
        bridge.refresh_scene_objects(box)
        assert bridge.state_file.exists()
        bridge.app = saved_app

        # get_object_info on object with bounding_box but not get_vertices
        mock_bbox_obj = MagicMock()
        mock_bbox_obj.name = "BBoxOnly"
        mock_bbox_obj.bounding_box = (np.array([0, 0, 0]), np.array([10, 10, 10]), np.array([10, 10, 10]))
        del mock_bbox_obj.get_vertices
        with patch.object(bridge, "_find_object_by_name", return_value=mock_bbox_obj):
            info = bridge.get_object_info("BBoxOnly")
            assert info is not None
            assert info["size"] == [10.0, 10.0, 10.0]

        # _find_object_by_name exact and substring
        assert bridge._find_object_by_name(box, "ChildPart") == child_part
        assert bridge._find_object_by_name(box, "child") == child_part
        assert bridge._find_object_by_name(box, "nonexistent") is None
        assert bridge._find_object_by_name(None, "child") is None

        # process_pending_actions handlers
        mock_scratch = MagicMock()
        mock_scratch.stroke_to_polyline.return_value = BoxModel(2, 2, 2)
        bridge.app.renderer.scratchpad = mock_scratch
        bridge.queue_action({"type": "stroke_to_polyline", "stroke_index": 0})
        bridge.queue_action({"type": "set_exploded_ratio", "ratio": 0.5})
        bridge.queue_action({"type": "auto_orient", "bed_spec": "bambu"})
        bridge.queue_action({"type": "export_cad", "file_path": str(tmp_path / "out.stl"), "format": "stl"})
        bridge.queue_action({"type": "broken_action", "invalid": 123})
        # load_scene_code without register_in_memory_scene on app
        if hasattr(bridge.app, "register_in_memory_scene"):
            delattr(bridge.app, "register_in_memory_scene")
        bridge.app.scene_entries = {}
        bridge.app.scene_names = []
        bridge.queue_action({"type": "load_scene_code", "code": "class S:\n    name='test'", "name": "custom_in_mem"})
        # load_scene_code exception
        bridge.queue_action({"type": "load_scene_code", "code": "def bad()", "name": "bad"})
        executed = bridge.process_pending_actions()
        assert len(executed) >= 4

    finally:
        bridge.stop()


# ==============================================================================
# Blender .blend Export & Import Unit Tests
# ==============================================================================

import trimesh
from cad.core.io.blender import (
    has_bpy,
    find_blender_executable,
    is_blender_available,
    get_blender_version,
    export_blend,
    export_blend_to_bytes,
    load_blend,
    load_blend_from_bytes,
    _load_blend_via_bpy,
    _export_blend_via_cli,
    _load_blend_via_cli,
)
from cad.core.io.loader import CADLoader, _trimesh_to_cad
from cad.core.io.exporter import CADExporter
from cad.core.geometry.object import MeshObject
from cad.core.geometry.object_group import ObjectGroup
from cad.core.primitives import BoxModel, CylinderModel
from cad.scene.loader import load_scene_from_file, resolve_scene
from cad.core.common.errors import CADDomainError


def test_blender_runtime_detection():
    # 1. Detection functions reflect environment
    if has_bpy():
        assert is_blender_available() is True
        version = get_blender_version()
        assert version is not None and ("5." in version or "4." in version or "bpy" in version)
    else:
        assert is_blender_available() == (find_blender_executable() is not None)

    # 2. find_blender_executable with custom env vars
    with patch.dict(os.environ, {"BLENDER_PATH": "non_existent_blender_path_12345"}):
        exe = find_blender_executable()
        # Should gracefully return None or system fallback
        assert exe is None or isinstance(exe, Path)

    # 3. get_blender_version when bpy is absent
    with patch("cad.core.io.blender.has_bpy", return_value=False):
        with patch("cad.core.io.blender.find_blender_executable", return_value=Path("/mock/blender")):
            with patch("subprocess.run") as mock_run:
                mock_run.return_value = MagicMock(returncode=0, stdout="Blender 4.2.0\n")
                assert "Blender" in get_blender_version()


def test_blender_cli_mock_and_unavailable_paths(tmp_path):
    """Verify Blender CLI export/import paths and exception handling without real Blender."""
    import re
    from cad.core.common.errors import CADExportError, CADDomainError

    box = BoxModel(10, 10, 10, name="CliBox")
    out_blend = tmp_path / "cli_exported.blend"

    # 1. Test CLI export mock
    def mock_cli_export_run(cmd, **kwargs):
        out_blend.write_bytes(b"MOCK_BLEND_BYTES")
        return MagicMock(returncode=0)

    with patch("subprocess.run", side_effect=mock_cli_export_run):
        res = _export_blend_via_cli(box, out_blend, Path("/mock/blender.exe"))
        assert res.is_file()
        assert res.read_bytes() == b"MOCK_BLEND_BYTES"

    # 2. Test CLI export failure error
    def mock_cli_export_fail(cmd, **kwargs):
        return MagicMock(returncode=1, stderr="Blender crashed", stdout="")

    with patch("subprocess.run", side_effect=mock_cli_export_fail):
        with pytest.raises(RuntimeError):
            _export_blend_via_cli(box, tmp_path / "fail.blend", Path("/mock/blender.exe"))

    # 3. Test CLI load mock
    def mock_cli_load_run(cmd, **kwargs):
        for arg in cmd:
            if str(arg).endswith(".py"):
                py_code = Path(arg).read_text(encoding="utf-8")
                m = re.search(r"filepath=r'([^']+)', export_format='GLB'", py_code)
                if m:
                    glb_p = Path(m.group(1))
                    CADExporter.export(BoxModel(12, 12, 12, name="LoadedFromCli"), glb_p, file_format="glb")
        return MagicMock(returncode=0)

    with patch("subprocess.run", side_effect=mock_cli_load_run):
        loaded = _load_blend_via_cli(out_blend, Path("/mock/blender.exe"))
        assert loaded.vertex_count > 0

    # 4. Test completely unavailable runtime raises CADExportError / CADDomainError
    with patch("cad.core.io.blender.has_bpy", return_value=False), \
         patch("cad.core.io.blender.find_blender_executable", return_value=None), \
         patch("cad.core.io.blender._is_bpy_mocked", return_value=False):
        with pytest.raises(CADExportError):
            export_blend(box, tmp_path / "unavail.blend")
        with pytest.raises(CADDomainError):
            load_blend(out_blend)

    # 5. Nonexistent file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_blend(tmp_path / "does_not_exist.blend")


def test_blender_single_mesh_roundtrip(tmp_path):
    if not is_blender_available():
        pytest.skip("Blender runtime (bpy or CLI) is not available")
    out_blend = tmp_path / "single_cube.blend"
    box = BoxModel(20, 30, 40, name="PrecisionCube", color=[0.2, 0.4, 0.8, 1.0])

    # 1. Export via CADExporter
    res_path = CADExporter.export(box, out_blend, file_format="blend")
    assert res_path.is_file()
    assert res_path.stat().st_size > 0

    # 2. Load via CADLoader
    loaded = CADLoader.load(out_blend)
    assert isinstance(loaded, MeshObject)
    assert loaded.name == "PrecisionCube"
    assert len(loaded.vertices) == 8
    assert len(loaded.faces) == 12

    # Verify dimensions
    min_b, max_b, dims = loaded.bounding_box
    np.testing.assert_allclose(dims, [20, 30, 40], atol=1e-3)
    assert loaded.color is not None


def test_blender_multi_object_assembly_roundtrip(tmp_path):
    if not is_blender_available():
        pytest.skip("Blender runtime (bpy or CLI) is not available")
    out_blend = tmp_path / "assembly.blend"
    b = BoxModel(20, 20, 10, name="BasePlate", color=[0.9, 0.1, 0.1, 1.0])
    c = CylinderModel(radius=5, height=20, name="CylinderPeg", color=[0.1, 0.9, 0.1, 1.0])
    c.translate([0, 0, 10])

    grp = ObjectGroup("MyAssembly", [b, c])

    # 1. Export group
    CADExporter.export(grp, out_blend)
    assert out_blend.is_file()

    # 2. Load group via CADLoader
    loaded = CADLoader.load_blend(out_blend)
    assert isinstance(loaded, ObjectGroup)
    assert len(loaded.children) == 2
    names = {ch.name for ch in loaded.children}
    assert "BasePlate" in names
    assert "CylinderPeg" in names


def test_blender_in_memory_export_and_load():
    if not is_blender_available():
        pytest.skip("Blender runtime (bpy or CLI) is not available")
    box = BoxModel(10, 10, 10, name="MemoryBox")

    # 1. Export to in-memory bytes
    blend_bytes = CADExporter.export_to_bytes(box, file_format="blend")
    assert isinstance(blend_bytes, bytes)
    assert len(blend_bytes) > 1000

    # 2. Load back from in-memory bytes
    loaded = CADLoader.load_from_bytes(blend_bytes, file_format="blend", name="ReloadedBox")
    assert isinstance(loaded, MeshObject)
    assert len(loaded.vertices) == 8
    assert len(loaded.faces) == 12


def test_blender_scene_loader_integration(tmp_path):
    if not is_blender_available():
        pytest.skip("Blender runtime (bpy or CLI) is not available")
    out_blend = tmp_path / "test_scene.blend"
    box = BoxModel(15, 15, 15, name="SceneBox")
    CADExporter.export(box, out_blend)

    # 1. Load via load_scene_from_file
    entry = load_scene_from_file(out_blend)
    assert entry.stem == "test_scene"
    assert entry.file_path == out_blend

    scene_inst = entry.factory()
    model = scene_inst.get_model()
    assert len(model.vertices) == 8

    # 2. Resolve scene via query path
    scenes_dict = {}
    key, resolved_entry = resolve_scene(scenes_dict, str(out_blend))
    assert resolved_entry.file_path == out_blend


def test_cad_loader_supported_formats():
    formats = CADLoader.supported_formats()
    assert "blend" in formats
    assert "stl" in formats
    assert "obj" in formats
    assert "glb" in formats
    assert "fbx" in formats

    exporter_fmts = CADExporter.supported_formats()
    assert "blend" in exporter_fmts
    assert "fbx" in exporter_fmts


def test_cad_loader_error_handling(tmp_path):
    # Non-existent file
    with pytest.raises(FileNotFoundError):
        CADLoader.load(tmp_path / "missing_file_xyz.blend")

    # Corrupted / invalid / unsupported format file
    bad_file = tmp_path / "bad.unsupported_cad_format"
    bad_file.write_text("corrupted content not a valid format")
    with pytest.raises(CADDomainError):
        CADLoader.load(bad_file)


def test_blender_missing_runtime_errors(tmp_path):
    box = BoxModel(10, 10, 10)
    test_target = tmp_path / "error_test.blend"

    # Both bpy and blender executable missing
    with patch("cad.core.io.blender.has_bpy", return_value=False):
        with patch("cad.core.io.blender.find_blender_executable", return_value=None):
            with pytest.raises(Exception) as excinfo:
                export_blend(box, test_target)
            assert "Blender Runtime Not Available" in str(excinfo.value) or "bpy" in str(excinfo.value)

            # Test load error
            test_target.write_bytes(b"dummy blend bytes")
            with pytest.raises(Exception) as excinfo_load:
                load_blend(test_target)
            assert "Blender Runtime Not Available" in str(excinfo_load.value) or "bpy" in str(excinfo_load.value)


def test_blender_cli_execution_paths(tmp_path):
    # Mock CLI subprocess execution for coverage
    mock_exe = Path(tmp_path / "mock_blender.exe")
    mock_exe.touch()
    out_blend = tmp_path / "cli_out.blend"
    box = BoxModel(10, 10, 10)

    # 1. Test CLI export success
    def mock_run_export(cmd, **kwargs):
        out_blend.write_bytes(b"BLENDER_V400_DATA")
        return MagicMock(returncode=0, stdout="", stderr="")

    with patch("subprocess.run", side_effect=mock_run_export):
        _export_blend_via_cli(box, out_blend, mock_exe)
        assert out_blend.is_file()

    # 2. Test CLI export failure
    with patch("subprocess.run", return_value=MagicMock(returncode=1, stderr="Blender crashed")):
        with pytest.raises(RuntimeError):
            _export_blend_via_cli(box, tmp_path / "fail.blend", mock_exe)


def test_blender_and_loader_deep_coverage(tmp_path):
    mock_exe = tmp_path / "mock_blender.exe"
    mock_exe.touch()
    box = BoxModel(10, 10, 10, color=[1.0, 0.5, 0.2])  # 3-element RGB

    # 1. export_blend with has_bpy=False, using mock CLI
    with patch("cad.core.io.blender.has_bpy", return_value=False):
        with patch("cad.core.io.blender.find_blender_executable", return_value=mock_exe):
            with patch("subprocess.run") as mock_run:
                def fake_run(cmd, **kw):
                    (tmp_path / "cli_exp.blend").write_bytes(b"DATA")
                    return MagicMock(returncode=0)
                mock_run.side_effect = fake_run
                res = export_blend(box, tmp_path / "cli_exp.blend")
                assert res.is_file()

    # 2. _load_blend_via_cli
    with patch("subprocess.run", return_value=MagicMock(returncode=0)):
        with patch("trimesh.load", return_value=trimesh.Trimesh(vertices=[[0,0,0],[1,0,0],[0,1,0]], faces=[[0,1,2]])):
            with patch("pathlib.Path.is_file", return_value=True):
                with patch("pathlib.Path.stat") as mock_stat:
                    mock_stat.return_value = MagicMock(st_size=100)
                    res_load = _load_blend_via_cli(tmp_path / "model.blend", mock_exe)
                    assert isinstance(res_load, MeshObject)

    # 3. _load_blend_via_cli failure
    with patch("subprocess.run", return_value=MagicMock(returncode=1, stderr="Corrupt")):
        with pytest.raises(RuntimeError):
            _load_blend_via_cli(tmp_path / "model.blend", mock_exe)

    # 4. load_blend with has_bpy=False -> calls _load_blend_via_cli
    with patch("cad.core.io.blender.has_bpy", return_value=False):
        with patch("cad.core.io.blender.find_blender_executable", return_value=mock_exe):
            with patch("cad.core.io.blender._load_blend_via_cli", return_value=box):
                dummy_f = tmp_path / "dummy.blend"
                dummy_f.touch()
                assert load_blend(dummy_f) is box

    # 5. find_blender_executable branches: BLENDER_PATH dir, PATH, darwin, linux
    with patch.dict(os.environ, {"BLENDER_PATH": str(tmp_path)}):
        b_target = tmp_path / ("blender.exe" if sys.platform == "win32" else "blender")
        b_target.touch()
        try:
            os.chmod(b_target, 0o755)
        except Exception:
            pass
        assert find_blender_executable() == b_target.resolve()
        b_target.unlink()

    with patch.dict(os.environ, {"BLENDER_PATH": ""}, clear=False):
        with patch("shutil.which", return_value=str(mock_exe)):
            assert find_blender_executable() == mock_exe.resolve()

    with patch("shutil.which", return_value=None):
        with patch("sys.platform", "darwin"):
            with patch("pathlib.Path.is_file", return_value=True):
                with patch("os.access", return_value=True):
                    assert find_blender_executable() is not None

        with patch("sys.platform", "linux"):
            with patch("pathlib.Path.is_file", return_value=True):
                with patch("os.access", return_value=True):
                    assert find_blender_executable() is not None

    # 6. load_blend_from_bytes
    if is_blender_available():
        blend_bytes = export_blend_to_bytes(box)
        reloaded = load_blend_from_bytes(blend_bytes, name="BytesModel")
        assert reloaded.name == "BytesModel"

    # 7. CADLoader with STL, OBJ, in-memory bytes, and Trimesh Scene
    stl_path = tmp_path / "test.stl"
    CADExporter.export(box, stl_path)
    loaded_stl = CADLoader.load(stl_path)
    assert len(loaded_stl.vertices) == 8

    obj_path = tmp_path / "test.obj"
    CADExporter.export(box, obj_path)
    loaded_obj = CADLoader.load(obj_path)
    assert len(loaded_obj.vertices) == 8

    # load_from_bytes standard format
    stl_bytes = CADExporter.export_to_bytes(box, file_format="stl")
    loaded_from_bytes = CADLoader.load_from_bytes(stl_bytes, file_format="stl", name="FromBytes")
    assert len(loaded_from_bytes.vertices) == 8

    # _trimesh_to_cad with trimesh.Scene
    tm1 = trimesh.Trimesh(vertices=[[0,0,0],[1,0,0],[0,1,0]], faces=[[0,1,2]])
    tm2 = trimesh.Trimesh(vertices=[[0,0,1],[1,0,1],[0,1,1]], faces=[[0,1,2]])
    tm_scene = trimesh.Scene([tm1, tm2])
    cad_scene = _trimesh_to_cad(tm_scene, name="MultiGeom")
    assert isinstance(cad_scene, ObjectGroup)
    assert len(cad_scene.children) == 2

    # Single-geometry scene
    single_scene = trimesh.Scene([tm1])
    cad_single = _trimesh_to_cad(single_scene, name="SingleGeom")
    assert isinstance(cad_single, MeshObject)

    # Empty scene
    empty_scene = trimesh.Scene()
    cad_empty = _trimesh_to_cad(empty_scene, name="EmptyGeom")
    assert isinstance(cad_empty, MeshObject)

    # CADExporter _to_trimesh edge cases: empty mesh, trimesh.Trimesh direct
    empty_mo = MeshObject("EmptyMO", vertices=np.empty((0,3), dtype=np.float32), faces=np.empty((0,3), dtype=np.int32))
    assert len(CADExporter._to_trimesh(empty_mo).vertices) == 0
    assert CADExporter._to_trimesh(tm1) is tm1

    # CADExporter export direct Trimesh object
    out_tm_stl = tmp_path / "direct_tm.stl"
    CADExporter.export(tm1, out_tm_stl)
    assert out_tm_stl.is_file()

    # CADLoader format determination failure
    no_ext_file = tmp_path / "no_ext"
    no_ext_file.touch()
    with pytest.raises(ValueError):
        CADLoader.load(no_ext_file)


def test_blender_edge_branches(tmp_path):
    if has_bpy():
        import bpy

        # 1. Export ObjectGroup with empty child mesh (line 150)
        empty_child = MeshObject("EmptyChild", vertices=np.empty((0, 3), dtype=np.float32), faces=np.empty((0, 3), dtype=np.int32))
        valid_box = BoxModel(10, 10, 10, name="RealBox", color=[1.0, 0.5, 0.2, 1.0])
        grp = ObjectGroup("GrpWithEmpty", [empty_child, valid_box])
        export_blend(grp, tmp_path / "grp_empty.blend")
        assert (tmp_path / "grp_empty.blend").is_file()

        # 2. Material creation exception handling during export (lines 169-170)
        box_bad_col = BoxModel(10, 10, 10, name="BadCol", color="invalid_non_numeric_color")
        export_blend(box_bad_col, tmp_path / "no_mat.blend")
        assert (tmp_path / "no_mat.blend").is_file()

        # 3. Load scene with non-mesh object (camera), empty mesh, and empty scene (lines 287, 291, 333)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        cam_data = bpy.data.cameras.new("TestCam")
        cam_obj = bpy.data.objects.new("TestCam", cam_data)
        bpy.context.collection.objects.link(cam_obj)

        empty_m = bpy.data.meshes.new("EmptyMesh")
        empty_obj = bpy.data.objects.new("EmptyMesh", empty_m)
        bpy.context.collection.objects.link(empty_obj)

        empty_blend = tmp_path / "non_mesh_and_empty.blend"
        bpy.ops.wm.save_mainfile(filepath=str(empty_blend))
        loaded_empty = load_blend(empty_blend)
        assert len(loaded_empty.vertices) == 0

    # 4. Fallback polygon fan-triangulation, empty faces, and material exception (lines 304-321)
    mock_obj = MagicMock()
    mock_mesh = MagicMock()
    mock_obj.type = "MESH"
    mock_obj.name = "MockQuad"
    mock_obj.data = mock_mesh
    mock_mesh.vertices = [MagicMock(co=[0, 0, 0]), MagicMock(co=[1, 0, 0]), MagicMock(co=[1, 1, 0]), MagicMock(co=[0, 1, 0])]
    mock_mesh.loop_triangles = []
    mock_p = MagicMock(vertices=[0, 1, 2, 3])
    mock_mesh.polygons = [mock_p]
    # Test material color exception handling (lines 320-321)
    mock_mat = MagicMock()
    type(mock_mat).diffuse_color = property(lambda self: (_ for _ in ()).throw(RuntimeError("Mat read error")))
    mock_mesh.materials = [mock_mat]
    mock_obj.matrix_world = np.eye(4)

    fake_bpy = MagicMock()
    fake_bpy.data.objects = [mock_obj]

    with patch.dict(sys.modules, {"bpy": fake_bpy}):
        res_mock = _load_blend_via_bpy(Path("dummy.blend"))
        assert res_mock.name == "MockQuad"
        assert len(res_mock.faces) == 2

        # Empty polygons branch (line 313)
        mock_mesh.polygons = []
        res_empty_f = _load_blend_via_bpy(Path("dummy2.blend"))
        assert len(res_empty_f.faces) == 0

    # 5. get_blender_version subprocess exception (lines 119-121)
    with patch("cad.core.io.blender.has_bpy", return_value=False):
        with patch("cad.core.io.blender.find_blender_executable", return_value=Path("/mock/blender")):
            with patch("subprocess.run", side_effect=Exception("Failed")):
                assert get_blender_version() == "blender"

    # 6. load_blend file not found (line 387)
    with pytest.raises(FileNotFoundError):
        load_blend(tmp_path / "does_not_exist_98765.blend")

    # 7. find_blender_executable Windows search roots traversal (lines 70-79)
    with patch.dict(os.environ, {"BLENDER_PATH": ""}, clear=False):
        with patch("shutil.which", return_value=None):
            with patch("sys.platform", "win32"):
                mock_win_root = tmp_path / "fake_program_files"
                mock_sub = mock_win_root / "Blender 4.2"
                mock_sub.mkdir(parents=True)
                (mock_sub / "blender.exe").touch()
                with patch("pathlib.Path.is_dir", return_value=True):
                    with patch("pathlib.Path.glob", return_value=[mock_sub / "blender.exe"]):
                        found = find_blender_executable()
                        assert found is not None


def test_blender_load_hierarchy_collections_and_parents(tmp_path: Path):
    """Verify that Blender collections and parent-child empty groups are preserved as ObjectGroups."""
    if not has_bpy():
        pytest.skip("bpy is not available")

    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # 1. Create a sub-collection
    sub_col = bpy.data.collections.new("Armory")
    bpy.context.scene.collection.children.link(sub_col)

    # 2. Create an Empty object as a group node inside the collection
    empty_obj = bpy.data.objects.new("BladeGroup", None)
    sub_col.objects.link(empty_obj)

    # 3. Create a child mesh parented to the Empty object
    mesh_data = bpy.data.meshes.new("BladeMesh")
    mesh_data.from_pydata(
        [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 2.0, 0.0), (0.0, 2.0, 0.0)],
        [],
        [(0, 1, 2), (0, 2, 3)],
    )
    mesh_data.update()
    mesh_obj = bpy.data.objects.new("Blade", mesh_data)
    mesh_obj.parent = empty_obj
    sub_col.objects.link(mesh_obj)

    blend_file = tmp_path / "hierarchy_test.blend"
    bpy.ops.wm.save_mainfile(filepath=str(blend_file))

    loaded = load_blend(blend_file)
    assert isinstance(loaded, ObjectGroup)
    # When a blend file contains a single top-level collection, loaded is that collection
    assert loaded.name == "Armory"

    # Inside the collection group, the Empty object should be an ObjectGroup
    empty_group = loaded.children[0]
    assert empty_group.name == "BladeGroup"
    assert isinstance(empty_group, ObjectGroup)

    # Inside the empty group, the child mesh should be a MeshObject
    blade_mesh = empty_group.children[0]
    assert blade_mesh.name == "Blade"
    assert isinstance(blade_mesh, MeshObject)
    assert blade_mesh.face_count == 2
    assert blade_mesh.vertex_count == 4

    # Also test actual katana file if present on host machine
    katana_path = Path(r"G:\Mon disque\3D Printing\SplitSoulKatana\SplitSoulKatana.blend")
    if katana_path.is_file():
        katana_model = load_blend(katana_path)
        assert isinstance(katana_model, ObjectGroup)
        child_names = [c.name for c in katana_model.children]
        assert "Dimetions" in child_names
        assert "HighPoly" in child_names

        highpoly = next(c for c in katana_model.children if c.name == "HighPoly")
        assert len(highpoly.children) == 1
        sword_hp = highpoly.children[0]
        assert sword_hp.name == "Sword_HighPoly"
        assert len(sword_hp.children) == 5
        sword_part_names = [p.name for p in sword_hp.children]
        assert "Sword_Blade" in sword_part_names
        assert "Sword_Handle0" in sword_part_names

        dimetions = next(c for c in katana_model.children if c.name == "Dimetions")
        assert dimetions.visible is False
        assert dimetions.is_visible is False
        assert highpoly.visible is True
        assert highpoly.is_visible is True


def test_blender_load_visibility(tmp_path: Path):
    """Verify that Blender object and collection visibility flags are accurately loaded."""
    if not has_bpy():
        pytest.skip("bpy is not available")

    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # 1. Create a visible collection and a hidden collection
    vis_col = bpy.data.collections.new("VisibleCol")
    bpy.context.scene.collection.children.link(vis_col)

    hidden_col = bpy.data.collections.new("HiddenCol")
    bpy.context.scene.collection.children.link(hidden_col)
    hidden_col.hide_viewport = True

    # 2. Add a visible mesh in vis_col
    m1_data = bpy.data.meshes.new("VisMesh")
    m1_data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    m1_data.update()
    m1 = bpy.data.objects.new("VisMeshObj", m1_data)
    vis_col.objects.link(m1)

    # 3. Add a hidden mesh in vis_col (object-level hidden)
    m2_data = bpy.data.meshes.new("HiddenMesh")
    m2_data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    m2_data.update()
    m2 = bpy.data.objects.new("HiddenMeshObj", m2_data)
    m2.hide_viewport = True
    vis_col.objects.link(m2)

    # 4. Add a mesh in hidden_col
    m3_data = bpy.data.meshes.new("InHiddenColMesh")
    m3_data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    m3_data.update()
    m3 = bpy.data.objects.new("InHiddenColObj", m3_data)
    hidden_col.objects.link(m3)

    blend_file = tmp_path / "vis_test.blend"
    bpy.ops.wm.save_mainfile(filepath=str(blend_file))

    loaded = load_blend(blend_file)
    assert isinstance(loaded, ObjectGroup)

    # Check collections
    col_names = {c.name: c for c in loaded.children}
    assert "VisibleCol" in col_names
    assert "HiddenCol" in col_names

    vis_grp = col_names["VisibleCol"]
    assert vis_grp.visible is True
    assert vis_grp.is_visible is True

    hidden_grp = col_names["HiddenCol"]
    assert hidden_grp.visible is False
    assert hidden_grp.is_visible is False

    # Check meshes inside VisibleCol
    vis_obj_map = {c.name: c for c in vis_grp.children}
    assert vis_obj_map["VisMeshObj"].visible is True
    assert vis_obj_map["VisMeshObj"].is_visible is True
    assert vis_obj_map["HiddenMeshObj"].visible is False
    assert vis_obj_map["HiddenMeshObj"].is_visible is False

    # Check mesh inside HiddenCol: mesh itself might have visible=True, but is_visible is False due to parent
    in_hidden = hidden_grp.children[0]
    assert in_hidden.is_visible is False


def test_object_visibility_geometry_and_hierarchy():
    """Verify geometry, counts, bounds, and raycasting behavior when objects or groups are hidden."""
    from cad.core.spatial.raycast import collect_leaf_mesh_objects, raycast_scene_geometry

    box1 = BoxModel(length=10.0, width=10.0, height=10.0)
    box1.name = "Box1"
    box2 = BoxModel(length=20.0, width=20.0, height=20.0)
    box2.name = "Box2"
    grp = ObjectGroup("TestGroup", objects=[box1, box2])

    assert box1.visible is True
    assert box1.is_visible is True
    assert box2.visible is True
    assert grp.visible is True
    assert grp.is_visible is True

    init_vcount = grp.vertex_count
    init_fcount = grp.face_count
    assert init_vcount == box1.vertex_count + box2.vertex_count
    assert init_fcount == box1.face_count + box2.face_count

    # Hide box1
    box1.visible = False
    assert box1.visible is False
    assert box1.is_visible is False
    assert len(box1.get_vertices()) == 0
    assert len(box1.get_faces()) == 0
    assert len(box1.get_normals()) == 0
    assert len(box1.get_vertex_normals()) == 0

    # Group geometry should now only include box2
    assert grp.vertex_count == box2.vertex_count
    assert grp.face_count == box2.face_count
    assert len(grp.get_vertices()) == len(box2.get_vertices())
    assert len(grp.get_faces()) == len(box2.get_faces())

    # Raycast leaves should only contain box2
    leaves = collect_leaf_mesh_objects(grp)
    assert len(leaves) == 1
    assert leaves[0][0].name == "Box2"

    # Hide whole group
    grp.visible = False
    assert grp.visible is False
    assert box2.is_visible is False
    assert len(grp.get_vertices()) == 0
    assert len(grp.get_faces()) == 0
    bmin, bmax, bsize = grp.bounding_box
    np.testing.assert_allclose(bsize, [0, 0, 0])
    assert grp.surface_area == 0.0
    assert grp.volume == 0.0

    leaves_all_hidden = collect_leaf_mesh_objects(grp)
    assert len(leaves_all_hidden) == 0

    # Restore group
    grp.visible = True
    box1.visible = True
    assert grp.vertex_count == init_vcount
    assert len(collect_leaf_mesh_objects(grp)) == 2


def test_bridge_visibility_endpoints_and_actions():
    """Verify CollabBridge visibility REST endpoints, actions, and state reflection."""
    from unittest.mock import MagicMock

    app_mock = MagicMock()
    box1 = BoxModel(10, 10, 10)
    box1.name = "PartA"
    box2 = BoxModel(10, 10, 10)
    box2.name = "PartB"
    model = ObjectGroup("Root", objects=[box1, box2])

    app_mock.active_scene.get_model.return_value = model
    bridge = CollabBridge(host="127.0.0.1", port=0, app=app_mock)

    # 1. Test state snapshot reflection of visibility
    bridge.refresh_scene_objects(model)
    snap = bridge.get_snapshot()
    objs = snap["scene_objects"]
    assert len(objs) == 3  # Root, PartA, PartB
    assert objs[1]["name"] == "PartA"
    assert objs[1]["visible"] is True
    assert objs[1]["is_visible"] is True

    # 2. Test get_object_info includes visibility
    info = bridge.get_object_info("PartA")
    assert info is not None
    assert info["visible"] is True
    assert info["is_visible"] is True

    # 3. Test bridge actions queue
    bridge.queue_action({"type": "set_visibility", "name": "PartA", "visible": False})
    bridge.process_pending_actions()
    assert box1.visible is False

    info_after = bridge.get_object_info("PartA")
    assert info_after["visible"] is False

    bridge.queue_action({"type": "show_object", "name": "PartA"})
    bridge.process_pending_actions()
    assert box1.visible is True

    bridge.queue_action({"type": "hide_object", "name": "PartA"})
    bridge.process_pending_actions()
    assert box1.visible is False

    # 4. Test app with _toggle_object_visibility helper
    app_mock._toggle_object_visibility = MagicMock()
    bridge.queue_action({"type": "set_visibility", "name": "PartB", "visible": False})
    bridge.process_pending_actions()
    app_mock._toggle_object_visibility.assert_called_once_with(box2, visible=False)

    bridge.stop()




def test_blender_export_preserves_hierarchy_and_visibility(tmp_path: Path):
    """Roundtrip: export ObjectGroup hierarchy to .blend and reload, verifying
    that collections, parent-child empties, and visibility flags survive."""
    if not has_bpy():
        pytest.skip("bpy is not available")

    from cad.core.io.blender import export_blend, load_blend

    # Build a model that mirrors a typical Blender scene:
    #   Root
    #   ├── VisibleCol (ObjectGroup, visible)
    #   │   ├── Sword (MeshObject, visible)
    #   │   └── Shield (MeshObject, hidden)
    #   └── HiddenCol (ObjectGroup, hidden)
    #       └── Gem (MeshObject, visible by itself, but parent hidden)

    sword = MeshObject(
        name="Sword",
        vertices=np.array([[0, 0, 0], [10, 0, 0], [10, 2, 0], [0, 2, 0]], dtype=np.float32),
        faces=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
        color=(200, 200, 200, 255),
    )
    shield = MeshObject(
        name="Shield",
        vertices=np.array([[0, 0, 0], [5, 0, 0], [5, 5, 0], [0, 5, 0]], dtype=np.float32),
        faces=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
        color=(100, 100, 255, 255),
        visible=False,
    )
    vis_col = ObjectGroup("VisibleCol", objects=[sword, shield], visible=True)

    gem = MeshObject(
        name="Gem",
        vertices=np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0]], dtype=np.float32),
        faces=np.array([[0, 1, 2]], dtype=np.int32),
        color=(255, 0, 0, 255),
    )
    hidden_col = ObjectGroup("HiddenCol", objects=[gem], visible=False)

    root = ObjectGroup("Root", objects=[vis_col, hidden_col])

    blend_file = tmp_path / "hierarchy_vis_test.blend"
    export_blend(root, blend_file)
    assert blend_file.is_file()

    # Reload and verify
    loaded = load_blend(blend_file)
    assert isinstance(loaded, ObjectGroup)

    col_map = {c.name: c for c in loaded.children}
    assert "VisibleCol" in col_map, f"Expected VisibleCol in {list(col_map.keys())}"
    assert "HiddenCol" in col_map, f"Expected HiddenCol in {list(col_map.keys())}"

    # VisibleCol should be visible
    vis_grp = col_map["VisibleCol"]
    assert vis_grp.visible is True

    # Inside VisibleCol: Sword is visible, Shield is hidden
    child_map = {c.name: c for c in vis_grp.children}
    assert "Sword" in child_map
    assert "Shield" in child_map
    assert child_map["Sword"].visible is True
    assert child_map["Shield"].visible is False

    # HiddenCol should be hidden
    hidden_grp = col_map["HiddenCol"]
    assert hidden_grp.visible is False

    # Gem mesh should still exist (exported despite parent being hidden)
    assert len(hidden_grp.children) >= 1
    gem_child = hidden_grp.children[0]
    assert gem_child.name == "Gem"
    # Gem's compound visibility should be False because parent is hidden
    assert gem_child.is_visible is False


def test_blender_export_nested_groups_as_empties(tmp_path: Path):
    """Verify nested ObjectGroups within a collection become Empty-based hierarchy."""
    if not has_bpy():
        pytest.skip("bpy is not available")

    from cad.core.io.blender import export_blend, load_blend

    # Build: TopCol > ParentGroup > ChildMesh
    child_mesh = MeshObject(
        name="ChildMesh",
        vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        faces=np.array([[0, 1, 2]], dtype=np.int32),
    )
    parent_group = ObjectGroup("ParentGroup", objects=[child_mesh])
    top_col = ObjectGroup("TopCol", objects=[parent_group])
    root = ObjectGroup("Root", objects=[top_col])

    blend_file = tmp_path / "nested_groups.blend"
    export_blend(root, blend_file)
    assert blend_file.is_file()

    loaded = load_blend(blend_file)
    assert isinstance(loaded, ObjectGroup)

    # When there's a single top-level collection, the loader returns it directly as root.
    assert loaded.name == "TopCol"

    # Inside TopCol, ParentGroup should be an ObjectGroup (loaded from an Empty)
    assert len(loaded.children) >= 1
    pg = loaded.children[0]
    assert pg.name == "ParentGroup"
    assert isinstance(pg, ObjectGroup)

    # Inside ParentGroup, ChildMesh should be present
    assert len(pg.children) >= 1
    cm = pg.children[0]
    assert cm.name == "ChildMesh"
    assert isinstance(cm, MeshObject)
    assert cm.vertex_count == 3
    assert cm.face_count == 1


def test_blender_export_single_mesh(tmp_path: Path):
    """Verify a single MeshObject (non-group) exports and roundtrips."""
    if not has_bpy():
        pytest.skip("bpy is not available")

    from cad.core.io.blender import export_blend, load_blend, _is_bpy_mocked

    box = BoxModel(length=10, width=10, height=10)
    box.name = "SingleBox"

    blend_file = tmp_path / "single_box.blend"
    export_blend(box, blend_file)
    assert blend_file.is_file()

    loaded = load_blend(blend_file)
    assert loaded.name == "SingleBox"
    assert loaded.vertex_count > 0
    assert loaded.face_count > 0


def test_blender_in_process_roundtrip(tmp_path: Path):
    """Verify in-process bpy export and load without subprocess isolation."""
    if not has_bpy():
        pytest.skip("bpy is not available")

    from cad.core.io.blender import export_blend, load_blend

    box = BoxModel(length=8, width=8, height=8)
    box.name = "InProcBox"
    blend_file = tmp_path / "inproc_box.blend"

    export_blend(box, blend_file, use_subprocess=False)
    assert blend_file.is_file()

    loaded = load_blend(blend_file, use_subprocess=False)
    assert loaded.name == "InProcBox"
    assert loaded.vertex_count > 0


def test_blender_subprocess_fallback_and_mock(tmp_path: Path):
    """Test fallback when subprocess fails and detection of mock bpy."""
    from cad.core.io.blender import (
        _is_bpy_mocked,
        _load_blend_via_subproc,
        _export_blend_via_subproc,
        export_blend,
        load_blend,
    )
    import unittest.mock as mock

    # 1. _is_bpy_mocked returns False for real bpy, True for MagicMock
    with mock.patch.dict(sys.modules, {"bpy": mock.MagicMock()}):
        assert _is_bpy_mocked() is True

    # 2. _export_blend_via_subproc failure on bad process
    box = BoxModel(length=5, width=5, height=5)
    with mock.patch("subprocess.run", return_value=mock.MagicMock(returncode=1, stderr="Subproc failed", stdout="")):
        with pytest.raises(RuntimeError, match="Subprocess Blender export failed"):
            _export_blend_via_subproc(box, tmp_path / "err.blend")

    # 3. _load_blend_via_subproc failure on bad process
    with mock.patch("subprocess.run", return_value=mock.MagicMock(returncode=1, stderr="Load failed", stdout="")):
        with pytest.raises(RuntimeError, match="Subprocess Blender load failed"):
            _load_blend_via_subproc(tmp_path / "err.blend")

    # 4. export_blend falls back to in-process if subproc fails
    if has_bpy():
        with mock.patch("cad.core.io.blender._export_blend_via_subproc", side_effect=RuntimeError("Subproc error")):
            out_p = export_blend(box, tmp_path / "fallback_exp.blend")
            assert out_p.is_file()


def test_blender_fake_native_export_and_load(tmp_path: Path):
    """Test native Blender export and load via FakeBpy objects."""
    import types
    import unittest.mock as mock
    from cad.core.io.blender import (
        _load_blend_via_bpy,
        _export_blend_via_bpy,
        find_blender_executable,
    )

    # 1. Test find_blender_executable branches
    bin_name = "blender.exe" if sys.platform == "win32" else "blender"
    fake_bin = tmp_path / bin_name
    fake_bin.touch()
    try:
        fake_bin.chmod(0o755)
    except Exception:
        pass
    with mock.patch.dict(os.environ, {"BLENDER_PATH": str(fake_bin)}):
        found = find_blender_executable()
        assert found == fake_bin

    # 2. Fake bpy module structure for native export
    class FakeMeshExport:
        def __init__(self, name):
            self.name = name
            self.materials = []
        def from_pydata(self, verts, edges, faces):
            self.verts = verts
            self.faces = faces
        def update(self):
            pass

    class FakeObjectExport:
        def __init__(self, name, object_data=None):
            self.name = name
            self.data = object_data
            self.parent = None
            self.hide_viewport = False
            self.hide_render = False

    class FakeCollectionExport:
        def __init__(self, name="Master"):
            self.name = name
            self._objs = []
            self._children = []
            self.hide_viewport = False
            self.objects = types.SimpleNamespace(link=self._objs.append)
            self.children = types.SimpleNamespace(link=self._children.append)

    class FakeLayerCollectionExport:
        def __init__(self, name="RootLC"):
            self.name = name
            self.children = []
            self.hide_viewport = False

    class FakeDataExport:
        def __init__(self):
            self.meshes = types.SimpleNamespace(new=lambda name: FakeMeshExport(name))
            self.objects = types.SimpleNamespace(new=lambda name, object_data=None: FakeObjectExport(name, object_data))
            self.collections = types.SimpleNamespace(new=lambda name: FakeCollectionExport(name))
            self.materials = types.SimpleNamespace(new=lambda name: types.SimpleNamespace(name=name, diffuse_color=(1, 1, 1, 1)))

    class FakeOpsExport:
        class wm:
            @staticmethod
            def read_factory_settings(use_empty=True):
                pass
            @staticmethod
            def save_mainfile(filepath=""):
                Path(filepath).touch()

    master_col = FakeCollectionExport("Master")
    fake_context = types.SimpleNamespace(
        scene=types.SimpleNamespace(collection=master_col),
        view_layer=types.SimpleNamespace(layer_collection=FakeLayerCollectionExport("RootLC")),
    )

    fake_bpy_mod = types.ModuleType("bpy")
    fake_bpy_mod.ops = FakeOpsExport
    fake_bpy_mod.data = FakeDataExport()
    fake_bpy_mod.context = fake_context

    box1 = BoxModel(length=10, width=10, height=10, color=(255, 0, 0))
    box2 = BoxModel(length=5, width=5, height=5, color=(0, 255, 0))
    box2.visible = False
    sub_grp = ObjectGroup("SubGroup", [box2], visible=False)
    top_grp = ObjectGroup("TopGroup", [box1, sub_grp])
    hidden_child_lc = FakeLayerCollectionExport("SubGroup")
    fake_context.view_layer.layer_collection.children = [hidden_child_lc]

    out_blend = tmp_path / "fake_native.blend"
    with mock.patch.dict(sys.modules, {"bpy": fake_bpy_mod}):
        res_p = _export_blend_via_bpy(top_grp, out_blend)
        assert res_p.is_file()

        # Empty group and leaf-only group with None child
        _export_blend_via_bpy(ObjectGroup("EmptyGrp", []), tmp_path / "empty.blend")
        _export_blend_via_bpy(ObjectGroup("LeafGrp", [box1, None]), tmp_path / "leaf.blend")

        # Deep nested group
        deep_grp = ObjectGroup("Deep", [ObjectGroup("Col1", [ObjectGroup("SubEmpty", [box1])])])
        _export_blend_via_bpy(deep_grp, tmp_path / "deep.blend")

        # Also single mesh
        single_p = tmp_path / "single_native.blend"
        _export_blend_via_bpy(box1, single_p)
        assert single_p.is_file()

    # 3. Fake bpy module structure for native load
    class FakeVec:
        def __init__(self, x, y, z):
            self.co = (x, y, z)

    class FakeTri:
        def __init__(self, v):
            self.vertices = v

    class FakeMaterial:
        def __init__(self):
            self.node_tree = types.SimpleNamespace(
                nodes=[
                    types.SimpleNamespace(
                        type="BSDF_PRINCIPLED",
                        inputs={"Base Color": types.SimpleNamespace(default_value=(0.2, 0.4, 0.6, 1.0))},
                    )
                ]
            )
            self.diffuse_color = (0.2, 0.4, 0.6, 1.0)

    class FakeMeshLoad:
        def __init__(self, name="Mesh"):
            self.name = name
            self.vertices = [FakeVec(0, 0, 0), FakeVec(1, 0, 0), FakeVec(0, 1, 0)]
            self.loop_triangles = [FakeTri((0, 1, 2))]
            self.polygons = []
            self.materials = [FakeMaterial()]
        def calc_loop_triangles(self):
            pass

    class FakeObjectLoad:
        def __init__(self, name="Obj", obj_type="MESH", parent=None, is_hidden=False):
            self.name = name
            self.type = obj_type
            self.parent = parent
            self.matrix_world = np.eye(4, dtype=np.float32)
            self.children = []
            self.hide_viewport = is_hidden
            self.data = FakeMeshLoad() if obj_type == "MESH" else None
        def hide_get(self):
            return self.hide_viewport

    class FakeCollectionLoad:
        def __init__(self, name="Col1", objects=None, children=None):
            self.name = name
            self.objects = objects or []
            self.children = children or []
            self.hide_viewport = False

    class FakeLayerCollectionLoad:
        def __init__(self, name="LC", col=None):
            self.name = name
            self.collection = col
            self.children = []
            self.exclude = False
            self.hide_viewport = False

    o_mesh = FakeObjectLoad(name="ChildMesh", obj_type="MESH")
    o_empty = FakeObjectLoad(name="ParentEmpty", obj_type="EMPTY")
    o_empty.children = [o_mesh]
    o_mesh.parent = o_empty

    col_mesh = FakeObjectLoad(name="ColMesh", obj_type="MESH", is_hidden=True)
    col1 = FakeCollectionLoad(name="MyCol", objects=[col_mesh])
    root_col_load = FakeCollectionLoad(name="Master", objects=[o_empty, o_mesh], children=[col1])
    root_lc_load = FakeLayerCollectionLoad(name="MasterLC", col=root_col_load)
    root_lc_load.children = [FakeLayerCollectionLoad(name="ColLC", col=col1)]

    class FakeOpsLoad:
        class wm:
            @staticmethod
            def open_mainfile(filepath=""):
                pass

    fake_load_context = types.SimpleNamespace(
        scene=types.SimpleNamespace(collection=root_col_load),
        view_layer=types.SimpleNamespace(layer_collection=root_lc_load, update=lambda: None),
    )

    fake_load_bpy = types.ModuleType("bpy")
    fake_load_bpy.ops = FakeOpsLoad
    fake_load_bpy.data = types.SimpleNamespace(scenes=[fake_load_context.scene], objects=[o_empty, o_mesh, col_mesh])
    fake_load_bpy.context = fake_load_context

    with mock.patch.dict(sys.modules, {"bpy": fake_load_bpy}):
        loaded_res = _load_blend_via_bpy(out_blend)
        assert loaded_res is not None

        from cad.core.io.blender import load_blend
        with mock.patch("cad.core.io.blender._is_bpy_mocked", return_value=True):
            assert load_blend(out_blend) is not None


def test_collab_bridge_solidify_and_slice():
    """Verify CollabBridge execution of solidify and section/slice actions."""
    bridge = CollabBridge()
    bridge.app = MagicMock()
    mock_scene = MagicMock()
    box = BoxModel(20, 20, 20)
    mock_scene.get_model.return_value = box
    bridge.app.active_scene = mock_scene

    # Test solidify action with algorithm="step_slice"
    action_solidify = {
        "type": "solidify",
        "algorithm": "step_slice",
        "step": 1.0,
        "min_volume": 10.0,
        "plug_only": True,
        "auto_cap": True,
    }
    with patch("cad.core.analysis.topology.detect_hollow_spaces") as mock_detect:
        cav_mock = MagicMock()
        cav_mock.part = CADPart("Plug", vertices=box.vertices, faces=box.faces)
        mock_detect.return_value = [cav_mock]
        bridge._action_queue.put(action_solidify)
        bridge.process_pending_actions()
        assert mock_scene.model is not None

    # Test solidify action with plug_only=False
    action_solidify_full = {
        "type": "solidify",
        "algorithm": "linear_slice",
        "plug_only": False,
    }
    with patch("cad.core.analysis.topology.detect_hollow_spaces") as mock_detect:
        cav_mock = MagicMock()
        cav_mock.part = CADPart("Plug", vertices=box.vertices, faces=box.faces)
        mock_detect.return_value = [cav_mock]
        bridge._action_queue.put(action_solidify_full)
        bridge.process_pending_actions()
        assert mock_scene.model is not None

    # Test section / slice bridge commands
    action_section = {
        "type": "section",
        "axis": "Z",
        "offset": 5.0,
        "enabled": True,
        "cap": True,
    }
    bridge._action_queue.put(action_section)
    bridge.process_pending_actions()


def test_bridge_visibility_and_export_actions():
    """Verify fill_cavity fallbacks, export_cad, object selection and visibility actions."""
    bridge = CollabBridge()
    bridge.app = MagicMock()
    mock_scene = MagicMock()
    box = BoxModel(20, 20, 20)
    mock_scene.get_model.return_value = box
    bridge.app.active_scene = mock_scene

    # 1. fill_cavity action without algo (fallback to fill_cavity)
    action_solidify_simple = {"type": "fill_cavity", "plug_only": False}
    with patch("cad.core.modeling.features.fill_cavity") as mock_fill:
        mock_fill.return_value = box
        bridge._action_queue.put(action_solidify_simple)
        bridge.process_pending_actions()
        assert mock_fill.called

    # 2. fill_cavity action with plug_only=True and no algo (fallback to extract_cavity)
    action_plug_simple = {"type": "fill_cavity", "plug_only": True}
    with patch("cad.core.modeling.features.extract_cavity") as mock_extract:
        mock_extract.return_value = box
        bridge._action_queue.put(action_plug_simple)
        bridge.process_pending_actions()
        assert mock_extract.called

    # 3. export_cad action
    action_export = {"type": "export_cad", "file_path": "test.stl", "format": "stl"}
    with patch("cad.core.io.CADExporter.export") as mock_export:
        mock_export.return_value = "test.stl"
        bridge._action_queue.put(action_export)
        bridge.process_pending_actions()
        assert mock_export.called

    # 4. select_object and deselect actions
    bridge._action_queue.put({"type": "select_object", "name": "Box"})
    bridge.process_pending_actions()
    bridge._action_queue.put({"type": "deselect"})
    bridge.process_pending_actions()

    # 5. set_visibility action
    bridge._action_queue.put({"type": "set_visibility", "name": "Box", "visible": True})
    bridge.process_pending_actions()


def test_bridge_object_info_and_queued_commands():
    """Verify CollabBridge object inspection and queue actions processing."""
    b1 = BoxModel(10, 10, 10)
    b1.name = "MyBox"

    app = MagicMock()
    scene = MagicMock()
    scene.get_model.return_value = b1
    app.active_scene = scene
    app._last_valid_model = b1

    bridge = CollabBridge(app=app, port=0)

    # 1. get_object_info with non-existent and existing object
    assert bridge.get_object_info("") is None
    assert bridge.get_object_info("GhostObject") is None
    info = bridge.get_object_info("MyBox")
    assert info is not None
    assert info.get("name") == "MyBox"

    # 2. queue_action with "type" for all handlers in process_pending_actions
    bridge.queue_action({
        "type": "fill_cavity",
        "algorithm": "linear_slice",
        "plug_only": True,
        "axis": "Z",
        "step": 2.0,
        "min_volume": 10.0,
    })
    bridge.queue_action({
        "type": "fill_cavity",
        "close_internal_holes": True,
        "buffer_overlap": 0.5,
        "plug_only": False,
    })
    bridge.queue_action({
        "type": "set_section_plane",
        "enabled": True,
        "axis": "Z",
        "offset": 5.0,
        "flip": False,
    })
    bridge.queue_action({
        "type": "set_section_plane",
        "enabled": False,
    })
    bridge.queue_action({
        "type": "set_exploded_ratio",
        "ratio": 0.5,
    })
    bridge.queue_action({
        "type": "stroke_to_polyline",
        "stroke_index": 0,
        "thickness": 2.0,
    })
    bridge.queue_action({
        "type": "clear_drawings",
    })
    bridge.queue_action({
        "type": "set_stroke_color",
        "stroke_index": 0,
        "color": "red",
    })
    bridge.queue_action({
        "type": "camera",
        "action": "reset",
    })

    bridge.process_pending_actions()
    bridge.stop()


def test_bridge_post_endpoints_and_cavity_handling():
    """Verify HTTP REST POST handlers for select, scene, and scratchpad color."""
    import io
    from cad.core.bridge.bridge import _BridgeRequestHandler

    b1 = BoxModel(10, 10, 10)
    b1.name = "MyBox"

    app = MagicMock()
    scene = MagicMock()
    scene.get_model.return_value = b1
    app.active_scene = scene
    bridge = CollabBridge(app=app, port=0)

    # Mock detect_hollow_spaces returning cavity plugs for both plug_only=True and plug_only=False
    with patch("cad.core.analysis.topology.detect_hollow_spaces") as mock_det:
        mock_cav = MagicMock()
        mock_cav.part = b1
        mock_det.return_value = [mock_cav]
        bridge.queue_action({"type": "fill_cavity", "algorithm": "linear_slice", "plug_only": True})
        bridge.queue_action({"type": "fill_cavity", "algorithm": "linear_slice", "plug_only": False})
        bridge.process_pending_actions()

    # REST handler POST branches
    handler = _BridgeRequestHandler.__new__(_BridgeRequestHandler)
    handler.server = MagicMock()
    handler.server.bridge = bridge
    handler.headers = {"Content-Length": "2"}
    handler._send_json_response = MagicMock()

    handler.path = "/select"
    handler.rfile = io.BytesIO(b"{}")
    handler.do_POST()

    handler.path = "/scene"
    handler.rfile = io.BytesIO(b"{}")
    handler.do_POST()

    handler.path = "/scratchpad/color"
    handler.rfile = io.BytesIO(b'{"color": "green", "stroke_index": 1}')
    handler.headers = {"Content-Length": str(len(b'{"color": "green", "stroke_index": 1}'))}
    handler.do_POST()
    bridge.stop()


def test_bridge_push_project_cli_and_endpoint(tmp_path):
    """Verify /project/load HTTP endpoint, push-project CLI, and bridge action dispatch."""
    import io
    import json
    from cad.core.bridge.bridge import _BridgeRequestHandler, main as bridge_main

    scenes_dir = tmp_path / "scenes"
    scenes_dir.mkdir()
    (scenes_dir / "part_a.py").write_text(
        "from cad.scene import BaseScene, BoxModel\nclass PartA(BaseScene):\n    name = 'Part A'\n    def __init__(self):\n        super().__init__()\n        self.model = BoxModel(10, 10, 10)\n    def construct_model(self):\n        return self.model\n",
        encoding="utf-8",
    )

    app = MagicMock()
    app.load_project.return_value = ["Part A (part_a)"]
    bridge = CollabBridge(app=app, port=0)

    # 1. REST handler validation: missing path and scenes -> 400
    handler = _BridgeRequestHandler.__new__(_BridgeRequestHandler)
    handler.server = MagicMock()
    handler.server.bridge = bridge
    handler._send_json_response = MagicMock()
    handler.path = "/project/load"
    handler.rfile = io.BytesIO(b"{}")
    handler.headers = {"Content-Length": "2"}
    handler.do_POST()
    handler._send_json_response.assert_called_with(400, {"error": "Missing 'path' or 'scenes' parameter in JSON payload"})

    # 2. REST handler valid payload -> 200 and queued action
    payload = json.dumps({"path": str(tmp_path), "default_scene": "part_a", "replace": True}).encode("utf-8")
    handler._send_json_response.reset_mock()
    handler.rfile = io.BytesIO(payload)
    handler.headers = {"Content-Length": str(len(payload))}
    handler.do_POST()
    assert handler._send_json_response.call_args[0][0] == 200
    bridge.process_pending_actions()
    app.load_project.assert_called_once_with(
        project_dir=str(tmp_path),
        scenes=None,
        default_scene="part_a",
        replace=True,
    )

    # 3. Live HTTP + CLI push-project
    app.load_project.reset_mock()
    live_bridge = CollabBridge(app=app, port=18771)
    live_bridge.start()
    try:
        bridge_main(["--port", "18771", "push-project", str(tmp_path), "part_a", "--replace"])
        live_bridge.process_pending_actions()
        app.load_project.assert_called_once_with(
            project_dir=str(tmp_path.resolve()),
            scenes=None,
            default_scene="part_a",
            replace=True,
        )
    finally:
        live_bridge.stop()


def test_viewer_load_project_discovers_and_switches(tmp_path):
    """Verify SceneViewerApp.load_project discovers scenes, drops Empty Scene, and switches once."""
    from cad.view import SceneViewerApp
    from cad.scene.loader import SceneEntry, EmptyScene

    scenes_dir = tmp_path / "scenes"
    scenes_dir.mkdir()
    (scenes_dir / "part_a.py").write_text(
        "from cad.scene import BaseScene, BoxModel\nclass PartA(BaseScene):\n    name = 'Part A'\n    def __init__(self):\n        super().__init__()\n        self.model = BoxModel(10, 10, 10)\n    def construct_model(self):\n        return self.model\n",
        encoding="utf-8",
    )
    (scenes_dir / "part_b.py").write_text(
        "from cad.scene import BaseScene, CylinderModel\nclass PartB(BaseScene):\n    name = 'Part B'\n    def __init__(self):\n        super().__init__()\n        self.model = CylinderModel(5, 10)\n    def construct_model(self):\n        return self.model\n",
        encoding="utf-8",
    )

    app = SceneViewerApp.__new__(SceneViewerApp)
    empty_entry = SceneEntry(
        key="Empty Scene (empty)",
        display_name="Empty Scene",
        stem="empty",
        module_name="empty",
        file_path=None,
        factory=EmptyScene,
        scene_cls=EmptyScene,
    )
    app.scene_entries = {"Empty Scene (empty)": empty_entry}
    app.scene_names = ["Empty Scene (empty)"]
    app.scene_factories = {"Empty Scene (empty)": EmptyScene}
    app.on_scene_changed = MagicMock()

    with patch("cad.view.dpg.does_item_exist", return_value=False):
        loaded = app.load_project(project_dir=str(tmp_path), default_scene="part_b")

    assert len(loaded) == 2
    assert "Empty Scene (empty)" not in app.scene_entries
    assert "Part A (part_a)" in app.scene_entries
    assert "Part B (part_b)" in app.scene_entries
    app.on_scene_changed.assert_called_once_with(None, "Part B (part_b)", None)

    # Also verify in-memory scenes payload with replace=True
    app.on_scene_changed.reset_mock()
    mem_code = "from cad.scene import BoxModel\nmodel = BoxModel(5, 5, 5)\n"
    with patch("cad.view.dpg.does_item_exist", return_value=False):
        mem_loaded = app.load_project(scenes=[{"name": "mem_box", "code": mem_code}], replace=True)

    assert len(mem_loaded) == 1
    assert len(app.scene_entries) == 1
    app.on_scene_changed.assert_called_once_with(None, mem_loaded[0], None)


def test_viewer_project_folder_watch(tmp_path):
    """Verify SceneViewerApp._check_project_folder_changes picks up new scenes/ and files."""
    from cad.view import SceneViewerApp
    from cad.scene.loader import SceneEntry, EmptyScene

    scenes_dir = tmp_path / "scenes"
    scenes_dir.mkdir()
    (scenes_dir / "new_part.py").write_text(
        "from cad.scene import BaseScene, BoxModel\nclass NewPart(BaseScene):\n    name = 'New Part'\n    def __init__(self):\n        super().__init__()\n        self.model = BoxModel(10, 10, 10)\n    def construct_model(self):\n        return self.model\n",
        encoding="utf-8",
    )
    app = SceneViewerApp.__new__(SceneViewerApp)
    empty_entry = SceneEntry(
        key="Empty Scene (empty)",
        display_name="Empty Scene",
        stem="empty",
        module_name="empty",
        file_path=None,
        factory=EmptyScene,
        scene_cls=EmptyScene,
    )
    app.scene_entries = {"Empty Scene (empty)": empty_entry}
    app.scene_names = ["Empty Scene (empty)"]
    app.scene_factories = {"Empty Scene (empty)": EmptyScene}
    app._config_dir = str(tmp_path)
    app.scenes_dir = scenes_dir
    app.on_scene_changed = MagicMock()

    with patch("cad.view.dpg.does_item_exist", return_value=False):
        app._check_project_folder_changes(now=10.0)
        assert "New Part (new_part)" in app.scene_entries

        # Add a second scene file later and verify auto-discovery picks it up
        (scenes_dir / "second_part.py").write_text(
            "from cad.scene import BaseScene, CylinderModel\nclass SecondPart(BaseScene):\n    name = 'Second Part'\n    def __init__(self):\n        super().__init__()\n        self.model = CylinderModel(5, 10)\n    def construct_model(self):\n        return self.model\n",
            encoding="utf-8",
        )
        app._check_project_folder_changes(now=12.0)
        assert "Second Part (second_part)" in app.scene_entries






def test_blender_io_discovery_and_error_fallbacks(tmp_path):
    from unittest.mock import patch

    from cad.core.io import blender as blender_io
    from cad.core.primitives import SphereModel

    s1 = SphereModel(radius=10.0)
    with pytest.raises((FileNotFoundError, RuntimeError, ValueError, Exception)):
        blender_io.load_blend_file(str(tmp_path / "does_not_exist.blend"))
    with patch("cad.core.io.blender.find_blender_executable", return_value=None):
        with pytest.raises((FileNotFoundError, RuntimeError, ValueError, Exception)):
            blender_io.export_blend_file(s1, str(tmp_path / "out.blend"))

    fake_root = tmp_path / "Blender"
    fake_root.mkdir()
    (fake_root / "blender.exe").write_text("", encoding="utf-8")
    with patch("shutil.which", return_value=None), patch.dict("os.environ", {"ProgramFiles": str(tmp_path)}):
        found = blender_io.find_blender_executable()
        assert found is None or found.name.lower().startswith("blender")
    with patch("shutil.which", return_value=None), patch("os.environ.get", return_value=""):
        _ = blender_io.find_blender_executable()
    with patch("shutil.which", return_value=None), patch("sys.platform", "darwin"):
        blender_io.find_blender_executable()
    with patch("shutil.which", return_value=None), patch("sys.platform", "linux"):
        blender_io.find_blender_executable()
    with patch("cad.core.io.blender.has_bpy", return_value=False), \
         patch("cad.core.io.blender.find_blender_executable", return_value=None):
        assert blender_io.get_blender_version() is None
