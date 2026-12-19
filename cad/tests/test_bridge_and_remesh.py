"""
High-coverage test suite for CollabBridge CLI, Custom Remesher Edge Cases, and PreviewRenderer Advanced Branching.
Provides 100% headless execution without network binds or GUI windows.
"""

from __future__ import annotations
import io
import json
import sys
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

CAD_DIR = Path(__file__).resolve().parent.parent
if str(CAD_DIR) not in sys.path:
    sys.path.insert(0, str(CAD_DIR))

from cad.core.geometry.object import MeshObject
from cad.core.geometry.object_group import ObjectGroup
from cad.core.geometry.part import CADPart
from cad.core.primitives import BoxModel
from cad.core.bridge.bridge import main
from cad.core.modeling.remesh_custom import CustomMeshSimplifier, point_in_polygon_2d
from cad.core.rendering.preview import PreviewRenderer
from cad.core.rendering.gizmo import GizmoMode


# ==============================================================================
# 1. CollabBridge CLI main() Tests
# ==============================================================================

def run_bridge_main_args(args_list: list[str]):
    with patch("sys.argv", ["bridge.py"] + args_list):
        with patch("sys.stdout", new_callable=io.StringIO) as mock_out:
            try:
                main()
            except SystemExit:
                pass
            return mock_out.getvalue()


def test_bridge_cli_commands():
    status_mock = {
        "active_scene": "default",
        "available_scenes": ["default", "test_scene"],
        "selected_object": {
            "name": "Box1",
            "type": "BoxModel",
            "position": [10, 20, 30],
            "size": [50, 50, 50],
            "properties": {"color": [255, 0, 0, 255]},
        },
        "ui_tweaks": {"wall_thickness": 2.5},
        "drawings": {
            "stroke_count": 1,
            "strokes": [
                {
                    "stroke_id": 1,
                    "point_count": 4,
                    "length_mm": 120.0,
                    "bounds_3d": {"size_mm": [20, 20, 0]},
                    "centroid_3d": [10, 10, 0],
                    "floor_uv": {"u_min": 0.1, "u_max": 0.3, "v_min": 0.1, "v_max": 0.3, "u_centroid": 0.2, "v_centroid": 0.2},
                    "intersected_zones": ["Kitchen"],
                    "closed": True,
                }
            ],
        },
        "measurements": [
            {"point1": [0, 0, 0], "point2": [10, 0, 0], "distance_mm": 10.0}
        ],
    }

    cmd_resp = {"status": "ok", "success": True}

    with patch("cad.core.bridge.bridge.query_status", return_value=status_mock), \
         patch("cad.core.bridge.bridge.send_command", return_value=cmd_resp), \
         patch("cad.core.bridge.bridge.query_object", return_value={
             "object": {
                 "name": "Box1",
                 "type": "BoxModel",
                 "parent": "Root",
                 "position": [0, 0, 0],
                 "size": [10, 10, 10],
                 "min_xyz": [-5, -5, -5],
                 "max_xyz": [5, 5, 5],
                 "floor_zone": {"u": 0.2, "v": 0.2, "width_du": 0.1, "height_dv": 0.1},
                 "properties": {"material": "PLA"},
             }
         }):

        # status
        out = run_bridge_main_args(["status"])
        assert "active_scene" in out

        # scenes
        out = run_bridge_main_args(["scenes"])
        assert "default" in out

        # selected (with object)
        out = run_bridge_main_args(["selected"])
        assert "Box1" in out

        # tweaks
        out = run_bridge_main_args(["tweaks"])
        assert "wall_thickness" in out

        # get / inspect (with name, and json flag)
        out = run_bridge_main_args(["get", "Box1"])
        assert "Floor Zone UV" in out
        out_json = run_bridge_main_args(["inspect", "Box1", "--json"])
        assert '"Box1"' in out_json

        # scene, select, deselect, reload, camera
        assert "ok" in run_bridge_main_args(["scene", "test_scene"]).lower()
        assert "ok" in run_bridge_main_args(["select", "Box1"]).lower()
        assert "ok" in run_bridge_main_args(["deselect"]).lower()
        assert "ok" in run_bridge_main_args(["reload"]).lower()
        assert "ok" in run_bridge_main_args(["camera"]).lower()

        # drawings & clear-drawings
        out = run_bridge_main_args(["drawings"])
        assert "Kitchen" in out
        assert "closed loop" in out
        assert "ok" in run_bridge_main_args(["drawings", "clear"]).lower()
        assert "ok" in run_bridge_main_args(["clear-drawings"]).lower()

        # tool & measure
        assert "ok" in run_bridge_main_args(["tool", "rotate"]).lower()
        out = run_bridge_main_args(["measure"])
        assert "10.00 mm" in out
        assert "ok" in run_bridge_main_args(["measure", "clear"]).lower()

        # translate, rotate, scale
        assert "ok" in run_bridge_main_args(["translate", "Box1", "10,20,30"]).lower()
        assert "ok" in run_bridge_main_args(["rotate", "Box1", "0,0,45"]).lower()
        assert "ok" in run_bridge_main_args(["scale", "Box1", "2.0"]).lower()
        assert "ok" in run_bridge_main_args(["scale", "Box1", "1,2,3"]).lower()

        # sweep & polyline
        assert "ok" in run_bridge_main_args(["sweep", "3.0"]).lower()
        assert "ok" in run_bridge_main_args(["polyline", "2.0"]).lower()

        # explode
        assert "ok" in run_bridge_main_args(["explode", "0.5"]).lower()

        # auto-orient & export
        assert "ok" in run_bridge_main_args(["auto-orient", "bambu"]).lower()
        assert "ok" in run_bridge_main_args(["export", "output.glb"]).lower()

        # section & fill-cavity
        assert "ok" in run_bridge_main_args(["section", "Z", "5.0"]).lower()
        assert "ok" in run_bridge_main_args(["section", "--clear"]).lower()
        assert "ok" in run_bridge_main_args(["fill-cavity", "--close-holes"]).lower()


def test_bridge_cli_missing_args_and_errors():
    # Empty status with no selected, no drawings, no measures, no tweaks
    empty_status = {"selected_object": None, "ui_tweaks": {}, "drawings": {"stroke_count": 0}, "measurements": []}

    with patch("cad.core.bridge.bridge.query_status", return_value=empty_status):
        out = run_bridge_main_args(["selected"])
        assert "No object currently selected" in out

        out = run_bridge_main_args(["tweaks"])
        assert "No UI tweaks recorded" in out

        out = run_bridge_main_args(["drawings"])
        assert "No scratchpad drawings" in out

        out = run_bridge_main_args(["measure"])
        assert "No active measurements" in out

    # Missing targets for commands that require target
    assert "Specify object name" in run_bridge_main_args(["get"])
    assert "Specify target scene name" in run_bridge_main_args(["scene"])
    assert "Specify object name" in run_bridge_main_args(["select"])
    assert "Specify translation delta" in run_bridge_main_args(["translate"])
    assert "Specify rotation delta" in run_bridge_main_args(["rotate"])
    assert "Specify scale factor" in run_bridge_main_args(["scale"])
    assert "Specify exploded ratio" in run_bridge_main_args(["explode"])
    assert "Specify output file path" in run_bridge_main_args(["export"])

    # Query object returning error
    with patch("cad.core.bridge.bridge.query_object", return_value={"error": "Object not found"}):
        out = run_bridge_main_args(["get", "NonExistent"])
        assert "Error: Object not found" in out

    # URLError connection refused handling
    with patch("cad.core.bridge.bridge.query_status", side_effect=urllib.error.URLError("Connection Refused")):
        out = run_bridge_main_args(["status"])
        assert "Connection Refused" in out

    # Generic exception handling
    with patch("cad.core.bridge.bridge.query_status", side_effect=RuntimeError("Generic Failure")):
        out = run_bridge_main_args(["status"])
        assert "Generic Failure" in out


def test_bridge_print_check_cli():
    fake_resp = {
        "bed_spec": {"name": "Bambu Lab X1C", "dimensions": [256, 256, 256]},
        "part_name": "TestPart",
        "is_watertight": True,
        "is_manifold": True,
        "euler_number": 2,
        "dimensions_mm": [50.0, 50.0, 50.0],
        "fits_bed": True,
        "total_surface_area_mm2": 15000.0,
        "overhang_angle_threshold_deg": 45.0,
        "overhang_area_mm2": 0.0,
        "overhang_percentage": 0.0,
        "overhang_faces_count": 0,
        "estimated_support_volume_mm3": 0.0,
        "bed_contact_area_mm2": 2500.0,
        "min_wall_thickness_mm": 5.0,
        "has_thin_walls": False,
        "warnings": [],
    }

    mock_urlopen = MagicMock()
    mock_urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(fake_resp).encode("utf-8")

    with patch("urllib.request.urlopen", mock_urlopen):
        out_summary = run_bridge_main_args(["print-check"])
        assert "Bambu Lab X1C" in out_summary
        assert "Printability Diagnostics" in out_summary

        out_json = run_bridge_main_args(["print-check", "--json"])
        assert '"TestPart"' in out_json


# ==============================================================================
# 2. Custom Mesh Simplifier Edge Cases
# ==============================================================================

def test_custom_mesh_simplifier_edge_cases():
    # 1. point_in_polygon_2d edge cases
    assert point_in_polygon_2d([0, 0], [[0, 0], [1, 1]]) is False  # len < 3

    poly_deg = np.array([[0, 0], [0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)  # Zero length edge
    assert point_in_polygon_2d([0, 0], poly_deg, strictly_inside=False) is True
    assert point_in_polygon_2d([0.5, 0], poly_deg, strictly_inside=False) is True  # on edge

    # 2. CustomMeshSimplifier.simplify_mesh convenience classmethod
    box = BoxModel(length=10, width=10, height=10)
    sv, sf = CustomMeshSimplifier.simplify_mesh(box.vertices, box.faces)
    assert len(sv) > 0 and len(sf) > 0

    # 3. extract_planar_polygons with triangulate=False and verbose=True
    # Create a grid of coplanar triangles (12 faces)
    pts = []
    fcs = []
    for j in range(4):
        for i in range(4):
            pts.append([float(i), float(j), 0.0])
    for j in range(3):
        for i in range(3):
            v00 = j * 4 + i
            v10 = j * 4 + (i + 1)
            v01 = (j + 1) * 4 + i
            v11 = (j + 1) * 4 + (i + 1)
            fcs.append([v00, v10, v11])
            fcs.append([v00, v11, v01])
    grid_v = np.array(pts, dtype=np.float32)
    grid_f = np.array(fcs, dtype=np.int32)

    simplifier = CustomMeshSimplifier(collinear_angle_deg=2.0)
    polys_v, polys_f = simplifier.merge_flat_surfaces(grid_v, grid_f, triangulate=False, verbose=True)
    assert len(polys_v) > 0 and len(polys_f) > 0

    # triangulate=True with verbose=True
    polys_v2, polys_f2 = simplifier.merge_flat_surfaces(grid_v, grid_f, triangulate=True, verbose=True)
    assert len(polys_v2) > 0 and len(polys_f2) > 0

    # 4. _extract_cluster_boundary_loops cycle tracing
    loops = simplifier._extract_cluster_boundary_loops(grid_f, list(range(len(grid_f))))
    assert len(loops) > 0

    # 5. _triangulate_planar_polygon with hole loops
    # Outer square: 0, 10 in X and Y. Hole: 3, 7 in X and Y.
    v_outer = np.array([
        [0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0],
        [3, 3, 0], [7, 3, 0], [7, 7, 0], [3, 7, 0],
    ], dtype=np.float32)
    outer_loop = [0, 1, 2, 3]
    hole_loop = [4, 5, 6, 7]
    tris = simplifier._triangulate_planar_polygon(v_outer, [outer_loop, hole_loop], np.array([0, 0, 1], dtype=np.float32))
    assert len(tris) > 0


# ==============================================================================
# 3. PreviewRenderer Advanced Branching Tests
# ==============================================================================

def test_preview_renderer_advanced_branches():
    mock_dpg = {
        "does_item_exist": MagicMock(return_value=True),
        "get_item_rect_size": MagicMock(return_value=(800, 600)),
        "get_item_pos": MagicMock(return_value=(0, 0)),
        "get_mouse_pos": MagicMock(return_value=(400, 300)),
        "is_mouse_button_down": MagicMock(return_value=False),
        "is_key_down": MagicMock(return_value=False),
        "configure_item": MagicMock(),
        "delete_item": MagicMock(),
        "add_raw_texture": MagicMock(side_effect=RuntimeError("Texture error")),
        "add_texture_registry": MagicMock(),
        "add_drawlist": MagicMock(),
        "draw_line": MagicMock(),
        "draw_polygon": MagicMock(),
        "draw_polyline": MagicMock(),
        "draw_text": MagicMock(),
        "draw_circle": MagicMock(),
        "draw_rectangle": MagicMock(),
        "draw_triangle": MagicMock(),
        "draw_arrow": MagicMock(),
    }

    with patch.multiple("dearpygui.dearpygui", **mock_dpg):
        renderer = PreviewRenderer(width=800, height=600, drawlist_tag="viewport_drawlist")
        box = BoxModel(length=15, width=15, height=15)
        grp = ObjectGroup("ContainerGroup", [box])

        # 1. set_use_opengl failure fallback
        renderer.gl_renderer = None
        with patch("cad.core.rendering.preview.HAS_OPENGL", True), \
             patch("cad.core.rendering.preview.OpenGLOffscreenRenderer", side_effect=RuntimeError("OpenGL not available")):
            renderer.set_use_opengl(True)
            assert renderer.use_opengl is False

        # 2. _ensure_texture exception safety
        renderer._ensure_texture()

        # 3. select_by_object on container group
        assert renderer.select_by_object(grp) is True
        assert renderer.selected_object is grp

        # 4. on_object_selected callback raising exception
        renderer.on_object_selected = MagicMock(side_effect=RuntimeError("Callback boom"))
        renderer.select_object(box, "Box1")
        renderer.deselect()

        # 5. refresh_selected_object_transform
        renderer.selected_object = None
        renderer.refresh_selected_object_transform()  # None check
        renderer.selected_object = box
        renderer._current_model = None
        renderer._cached_model_ref = None
        renderer.refresh_selected_object_transform()  # Model None check
        renderer._current_model = grp
        renderer.refresh_selected_object_transform()  # Match found

        # 6. pick_at_screen with empty leaf objects
        empty_grp = ObjectGroup("EmptyGroup")
        renderer._current_model = empty_grp
        assert renderer.pick_at_screen(400, 300) is None

        # 7. Scratchpad HUD indicator
        renderer.is_ctrl_down = True
        renderer.draw_hud(0.0, 0.0, box)
        assert mock_dpg["draw_text"].call_count > 0

        # 8. Test set_use_opengl toggling with mock gl renderer
        mock_gl = MagicMock()
        renderer.gl_renderer = mock_gl
        renderer.set_use_opengl(False)
        assert renderer.use_opengl is False
        renderer.set_use_opengl(True)
        assert renderer.use_opengl is True

        # 9. Test _ensure_texture creating registry & texture when not existing
        mock_dpg["does_item_exist"].return_value = False
        mock_dpg["add_raw_texture"].side_effect = None
        renderer._ensure_texture()
        assert mock_dpg["add_texture_registry"].call_count > 0
        assert mock_dpg["add_raw_texture"].call_count > 0

        # 10. update_selected_object_info with empty mesh vertices
        empty_mesh = MeshObject(name="EmptyMesh")
        renderer.selected_object = empty_mesh
        callback_mock = MagicMock()
        renderer.on_object_selected = callback_mock
        renderer.update_selected_object_info(rebuild_props=True)
        assert callback_mock.call_count > 0
        assert renderer.selected_object_info["centroid"] == [0.0, 0.0, 0.0]



# ==============================================================================
# 4. CollabBridge Server & Remesh Delegation Tests
# ==============================================================================

def test_collab_bridge_server_and_remesh_delegation(tmp_path):
    from cad.core.bridge.bridge import CollabBridge
    from cad.core.modeling.remesh import MeshSimplifier

    box = BoxModel(length=10, width=10, height=10, name="MyBox")
    scene_mock = MagicMock()
    scene_mock.get_model.return_value = box
    scene_mock.floor_zones = {"MyBox": [0.1, 0.2, 0.3, 0.4, (255, 0, 0, 255)]}

    app_mock = MagicMock()
    app_mock.active_scene = scene_mock
    app_mock.scene_names = ["SceneA", "SceneB"]
    app_mock.renderer = MagicMock()
    app_mock.renderer.selected_object = box
    app_mock.renderer.scratchpad = MagicMock()
    app_mock.renderer.scratchpad.stroke_to_sweep.return_value = box
    app_mock.renderer.scratchpad.stroke_to_polyline.return_value = box
    app_mock.renderer.measure_tool = MagicMock()

    state_file = tmp_path / "bridge_state.json"
    bridge = CollabBridge(app=None, state_file=state_file)

    # 1. State updates
    bridge.update_scene("SceneA", tmp_path / "sceneA.py", available_scenes=["SceneA", "SceneB"], model=box)
    assert state_file.exists()
    bridge.update_status_message("Working")
    assert bridge.get_snapshot()["status_message"] == "Working"

    # Attach app_mock for action processing
    bridge.app = app_mock
    assert bridge.get_active_model() is box

    # 2. get_object_info
    assert bridge.get_object_info("") is None
    info = bridge.get_object_info("MyBox")
    assert info is not None
    assert "floor_zone" in info

    # Object without active model (searches cached scene_objects)
    bridge.app.active_scene.get_model.side_effect = RuntimeError("No model")
    meta_info = bridge.get_object_info("MyBox")
    assert meta_info is not None
    bridge.app.active_scene.get_model.side_effect = None
    bridge.app.active_scene.get_model.return_value = box

    # 3. Action queue & process_pending_actions
    bridge.app = None
    assert bridge.process_pending_actions() == []
    bridge.app = app_mock

    bridge.queue_action({"type": "switch_scene", "scene": "SceneA"})
    bridge.queue_action({"type": "switch_scene", "scene": "UnknownScene"})
    bridge.queue_action({"type": "select_object", "name": "MyBox"})
    bridge.queue_action({"type": "select_object", "name": "NonExistent"})
    bridge.queue_action({"type": "deselect"})
    bridge.queue_action({"type": "reload", "force": True, "reset_camera": True})
    bridge.queue_action({"type": "camera", "action": "reset"})
    bridge.queue_action({"type": "clear_drawings"})
    bridge.queue_action({"type": "set_tool_mode", "mode": "translate"})
    bridge.queue_action({"type": "translate_object", "name": "MyBox", "delta": [1, 2, 3]})
    bridge.queue_action({"type": "rotate_object", "name": "MyBox", "delta": [0, 0, 90]})
    bridge.queue_action({"type": "scale_object", "name": "MyBox", "scale": 1.5})
    bridge.queue_action({"type": "clear_measurements"})
    bridge.queue_action({"type": "add_measurement", "point1": [0, 0, 0], "point2": [1, 1, 1]})
    bridge.queue_action({"type": "stroke_to_solid", "stroke_index": 0})
    bridge.queue_action({"type": "stroke_to_polyline", "stroke_index": 0})
    bridge.queue_action({"type": "set_exploded_ratio", "ratio": 0.5})
    bridge.queue_action({"type": "auto_orient", "bed_spec": "bambu"})
    bridge.queue_action({"type": "set_section_plane", "axis": "Z", "offset": 5.0, "flip": False, "enabled": True})
    bridge.queue_action({"type": "set_section_plane", "enabled": False})
    bridge.queue_action({"type": "fill_cavity", "target": "MyBox", "close_internal_holes": True, "plug_only": False})
    bridge.queue_action({"type": "fill_cavity", "target": "MyBox", "close_internal_holes": True, "plug_only": True})
    bridge.queue_action({"type": "export_cad", "file_path": str(tmp_path / "test.stl")})
    bridge.queue_action({"type": "failing_action_test"})  # Tests exception logging

    executed = bridge.process_pending_actions()
    assert len(executed) > 0

    # 4. Remesh delegation & helpers
    simplifier = MeshSimplifier()
    v, f = box.vertices, box.faces
    cleaned_v, cleaned_f = simplifier.clean_mesh(v, f)
    assert len(cleaned_v) > 0

    del simplifier._custom
    with pytest.raises(AttributeError):
        _ = simplifier.nonexistent_attribute

    # Static helper delegation
    assert len(MeshSimplifier._remove_duplicate_faces(f)) > 0
    fn, pd = MeshSimplifier._compute_face_planes(v, f)
    clusters = MeshSimplifier._cluster_coplanar_faces(v, f, fn, pd, 2.0, 0.1)
    assert len(clusters) > 0


def test_bridge_topology_section_and_cavity_routes():
    """Verify CollabBridge HTTP routes for /analysis/topology, /section, and /model/fill_cavity."""
    import urllib.request
    import time
    from cad.core.bridge.bridge import CollabBridge

    cube = BoxModel(10.0, 10.0, 10.0)
    mock_app = MagicMock()
    mock_scene = MagicMock()
    mock_scene.name = "TestScene"
    mock_scene.get_model.return_value = cube
    mock_app.active_scene = mock_scene
    mock_app._last_valid_model = cube

    mock_renderer = MagicMock()
    mock_renderer.set_clip_plane = MagicMock()
    mock_renderer.clear_clip_plane = MagicMock()
    mock_app.renderer = mock_renderer

    bridge = CollabBridge(host="127.0.0.1", port=18766)
    bridge.app = mock_app
    bridge.start()
    time.sleep(0.15)

    try:
        # 1. GET /analysis/topology
        with urllib.request.urlopen("http://127.0.0.1:18766/analysis/topology") as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["is_watertight"] is True
            assert data["shell_count"] == 1
            assert data["genus"] == 0

        # 2. POST /section
        req_sec = urllib.request.Request(
            "http://127.0.0.1:18766/section",
            data=json.dumps({"axis": "z", "offset": 10.0, "flip": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_sec) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["status"] == "queued"
            assert data["axis"] == "z"

        # 3. POST /model/fill_cavity
        req_fill = urllib.request.Request(
            "http://127.0.0.1:18766/model/fill_cavity",
            data=json.dumps({"close_holes": True, "plug_only": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_fill) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["status"] == "queued"
            assert data["action"] == "fill_cavity"

    finally:
        bridge.stop()


