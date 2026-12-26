"""
High-coverage test suite for Viewport, Interaction, Scratchpad, Gizmo, Camera, ImageRenderer, and Progress.
Provides 100% headless execution with DearPyGui fully mocked to prevent any native GUI or context calls.
"""

from __future__ import annotations
import math
import os
import sys
import tempfile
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
from cad.core.rendering.camera import FlyingCamera
from cad.core.rendering.gizmo import TransformGizmo, GizmoMode
from cad.core.rendering.grid import GridPlane
from cad.core.rendering.preview import PreviewRenderer
from cad.core.rendering.image_renderer import (
    parse_orientation,
    setup_camera_for_scene,
    render_scene_to_file,
)
from cad.core.scratchpad.scratchpad import DrawStroke, SceneScratchpad
from cad.core.common.progress import ProgressManager, NullProgress


def create_dpg_mock():
    return {
        "does_item_exist": MagicMock(return_value=True),
        "get_item_rect_size": MagicMock(return_value=(800, 600)),
        "get_item_pos": MagicMock(return_value=(0, 0)),
        "get_mouse_pos": MagicMock(return_value=(400, 300)),
        "is_mouse_button_down": MagicMock(return_value=False),
        "is_key_down": MagicMock(return_value=False),
        "configure_item": MagicMock(),
        "delete_item": MagicMock(),
        "add_raw_texture": MagicMock(),
        "add_texture_registry": MagicMock(),
        "add_drawlist": MagicMock(),
        "set_value": MagicMock(),
        "draw_line": MagicMock(),
        "draw_polygon": MagicMock(),
        "draw_polyline": MagicMock(),
        "draw_text": MagicMock(),
        "draw_circle": MagicMock(),
        "draw_rectangle": MagicMock(),
        "draw_triangle": MagicMock(),
        "draw_arrow": MagicMock(),
        "draw_image": MagicMock(),
        "mvKey_W": 1,
        "mvKey_S": 2,
        "mvKey_A": 3,
        "mvKey_D": 4,
        "mvKey_E": 5,
        "mvKey_Q": 6,
        "mvKey_Spacebar": 7,
        "mvKey_LShift": 8,
        "mvKey_LControl": 9,
        "mvKey_RControl": 10,
        "mvFormat_Float_rgba": 0,
    }


# ==============================================================================
# 1. Scratchpad Tests
# ==============================================================================

def test_draw_stroke_properties():
    stroke = DrawStroke(stroke_id=42, color=(255, 0, 0, 255), thickness=4.0)
    assert stroke.stroke_id == 42
    assert stroke.point_count == 0
    assert stroke.total_length_mm() == 0.0

    min_b, max_b = stroke.get_bounds_3d()
    assert np.all(min_b == 0) and np.all(max_b == 0)
    assert np.all(stroke.get_centroid_3d() == 0)

    # < 2 points sweep raises ValueError
    with pytest.raises(ValueError):
        stroke.to_sweep()

    # Add points
    stroke.add_point((10.0, 20.0), np.array([0.0, 0.0, 0.0]))
    stroke.add_point((30.0, 40.0), np.array([10.0, 0.0, 0.0]))
    stroke.add_point((50.0, 60.0), np.array([10.0, 10.0, 0.0]))

    assert stroke.point_count == 3
    assert stroke.total_length_mm() == pytest.approx(20.0, abs=1e-3)

    min_b, max_b = stroke.get_bounds_3d()
    assert np.allclose(min_b, [0.0, 0.0, 0.0])
    assert np.allclose(max_b, [10.0, 10.0, 0.0])

    poly = stroke.to_polyline(thickness=2.0, closed=True, name="CustomPoly")
    assert poly.name == "CustomPoly"
    assert poly.thickness == 2.0
    assert poly.closed is True

    sweep = stroke.to_sweep(radius=1.5, segments=8)
    assert sweep is not None
    assert len(sweep.vertices) > 0


def test_scene_scratchpad_interactions_and_rendering():
    pad = SceneScratchpad(ground_z=0.0)
    cam = FlyingCamera(eye=(0, -100, 50), target=(0, 0, 0))

    mock_dpg = create_dpg_mock()
    with patch.multiple("dearpygui.dearpygui", **mock_dpg):
        # 1. Disabled mode
        pad.is_enabled = False
        pad.on_mouse_down((100, 100), cam, 800, 600)
        assert not pad.is_drawing
        pad.is_enabled = True

        # 2. Camera without screen_point_to_ray fallback
        class DumbCam:
            target = np.array([5.0, 6.0, 7.0], dtype=np.float32)
        dumb_pt = pad.raycast_screen_to_scene(DumbCam(), 100, 100, 800, 600)
        assert np.allclose(dumb_pt, [5.0, 6.0, 7.0])

        # 3. Model geometry hit vs plane fallback
        box = BoxModel(length=50, width=50, height=50)
        hit_pt = pad.raycast_screen_to_scene(cam, 400, 300, 800, 600, model=box)
        assert hit_pt is not None

        # Active scene ref with get_model
        class MockScene:
            def get_model(self):
                return box
        pad.set_active_scene(MockScene())
        hit_pt2 = pad.raycast_screen_to_scene(cam, 400, 300, 800, 600)
        assert hit_pt2 is not None

        # Scene raising exception in get_model
        class BadScene:
            def get_model(self):
                raise RuntimeError("Scene error")
        pad.set_active_scene(BadScene())
        pad.raycast_screen_to_scene(cam, 400, 300, 800, 600)

        # 4. Multi-point stroke drawing
        pad.set_active_scene(None)
        pad.on_mouse_down((100, 100), cam, 800, 600)
        assert pad.is_drawing
        pad.on_mouse_drag((105, 105), cam, 800, 600)
        pad.on_mouse_drag((110, 110), cam, 800, 600)
        pad.on_mouse_up()
        assert len(pad.strokes) == 1
        assert not pad.is_drawing

        # 5. Single point stroke (should add offset point)
        pad.on_mouse_down((200, 200), cam, 800, 600)
        pad.on_mouse_up()
        assert len(pad.strokes) == 2
        assert pad.strokes[1].point_count == 2

        # 6. Closed loop stroke (< 18 px)
        pad.on_mouse_down((300, 300), cam, 800, 600)
        pad.on_mouse_drag((350, 300), cam, 800, 600)
        pad.on_mouse_drag((350, 350), cam, 800, 600)
        pad.on_mouse_drag((302, 302), cam, 800, 600)  # Close to start
        pad.on_mouse_up()
        assert len(pad.strokes) == 3
        assert pad.strokes[2].closed is True

        # 7. Render strokes
        pad.render(cam, 800, 600, origin_x=0.0, origin_y=0.0, drawlist_tag="dl")
        assert mock_dpg["draw_line"].call_count > 0
        assert mock_dpg["draw_circle"].call_count > 0

        # Render during active drawing
        pad.on_mouse_down((50, 50), cam, 800, 600)
        pad.render(cam, 800, 600, drawlist_tag="dl")
        pad.on_mouse_up()

        # 8. Undo and clear
        assert pad.undo_last_stroke() is True
        assert len(pad.strokes) == 3
        pad.clear()
        assert len(pad.strokes) == 0
        assert pad.undo_last_stroke() is False

        # 9. Serialization to_dict with custom annotations and architectural scene
        stroke = DrawStroke(1)
        stroke.add_point((0, 0), np.array([-10, -10, 0]))
        stroke.add_point((10, 10), np.array([10, 10, 0]))
        pad.strokes.append(stroke)

        class ArchScene:
            room_length = 100.0
            room_width = 100.0
            floor_zones = {"Living": [0.2, 0.2, 0.6, 0.6]}

            def get_semantic_annotations(self, s):
                return {"type": "furniture_zone"}

        d1 = pad.get_annotations_summary(active_scene=ArchScene())
        assert d1["stroke_count"] == 1
        assert d1["strokes"][0]["type"] == "furniture_zone"

        class ArchSceneOnlyUV:
            room_length = 100.0
            room_width = 100.0
            floor_zones = {"Zone1": [0.4, 0.4, 0.3, 0.3]}

        d2 = pad.get_annotations_summary(active_scene=ArchSceneOnlyUV())
        assert "floor_uv" in d2["strokes"][0]

        # 10. Stroke conversions
        poly_mod = pad.stroke_to_polyline(0)
        assert poly_mod is not None
        assert pad.stroke_to_polyline(99) is None

        sweep_mod = pad.stroke_to_sweep(0)
        assert sweep_mod is not None
        assert pad.stroke_to_sweep(99) is None

        pad.clear()
        assert pad.stroke_to_polyline() is None
        assert pad.stroke_to_sweep() is None


# ==============================================================================
# 2. Camera Tests
# ==============================================================================

def test_camera_edge_cases():
    cam = FlyingCamera(eye=(0, 0, 0.05), target=(0, 0, 0))
    # Distance < 0.1 trigger
    cam.recompute_angles_from_eye_target()
    assert cam.distance >= 0.1

    # Zero norm vectors
    cam.eye = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    cam.target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    assert cam.forward is not None
    assert cam.right is not None
    assert cam.up is not None

    # Orbit, pan, zoom, fly, reset_view
    cam.reset_view(center=[10, 20, 30], extent=100.0)
    assert np.allclose(cam.target, [10, 20, 30])
    assert cam.distance > 100

    cam.orbit(10.0, 15.0)
    cam.look(10.0, -15.0)
    cam.pan(5.0, -5.0, viewport_height=600.0)
    cam.zoom(1.0)
    cam.zoom(-1.0)
    cam.fly(1.0, -1.0, 1.0, dt=0.016)

    # Empty points projection
    sc, depths, val = cam.project_points(np.empty((0, 3)), 800, 600)
    assert len(sc) == 0

    # Screen point to ray
    orig, r_dir = cam.screen_point_to_ray(400, 300, 800, 600)
    assert orig.shape == (3,)
    assert r_dir.shape == (3,)
    assert pytest.approx(np.linalg.norm(r_dir), abs=1e-4) == 1.0


# ==============================================================================
# 3. Gizmo Tests
# ==============================================================================

def test_transform_gizmo_full_interaction():
    gizmo = TransformGizmo()
    gizmo.enabled = True
    box = BoxModel(length=20, width=20, height=20)
    cam = FlyingCamera(eye=(0, -100, 50), target=(0, 0, 0))

    mock_dpg = create_dpg_mock()
    with patch.multiple("dearpygui.dearpygui", **mock_dpg):
        # 1. Translate mode
        gizmo.mode = GizmoMode.TRANSLATE
        gizmo.render(box, cam, 800, 600, drawlist_tag="dl")
        assert mock_dpg["draw_arrow"].call_count > 0 or mock_dpg["draw_line"].call_count > 0

        # Hit tests
        center_screen, _, _ = cam.project_points(np.array([[0, 0, 0]]), 800, 600)
        px, py = float(center_screen[0, 0]), float(center_screen[0, 1])

        # Drag translation plane handle
        gizmo.active_handle = "xy"
        gizmo.is_dragging = True
        gizmo.initial_obj_pos = box.position.copy()
        gizmo.initial_hit_point = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        fb = gizmo.on_mouse_drag((px + 20, py - 20), box, cam, 800, 600)
        assert fb is not None
        assert "delta" in fb

        # With snap enabled
        gizmo.snap_enabled = True
        gizmo.snap_step_translate = 5.0
        gizmo.active_handle = "x"
        gizmo.initial_hit_point = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        fb_x = gizmo.on_mouse_drag((px + 50, py), box, cam, 800, 600)
        assert fb_x is not None

        gizmo.on_mouse_up()
        assert not gizmo.is_dragging

        # 2. Rotate mode
        gizmo.mode = GizmoMode.ROTATE
        gizmo.render(box, cam, 800, 600, drawlist_tag="dl")

        gizmo.active_handle = "rot_z"
        gizmo.is_dragging = True
        gizmo.initial_obj_pos = box.position.copy()
        gizmo.initial_obj_rot = box.rotation.copy()
        gizmo.initial_angle = 0.0
        gizmo.snap_step_rotate = 15.0
        fb_rot = gizmo.on_mouse_drag((px + 30, py + 30), box, cam, 800, 600)
        assert fb_rot is not None
        assert "delta_deg" in fb_rot
        gizmo.on_mouse_up()

        # 3. Scale mode
        gizmo.mode = GizmoMode.SCALE
        gizmo.render(box, cam, 800, 600, drawlist_tag="dl")

        # Uniform scale
        gizmo.active_handle = "scale_uniform"
        gizmo.is_dragging = True
        gizmo.drag_start_screen = (px, py)
        gizmo.initial_obj_scale = box.scale.copy()
        gizmo.snap_step_scale = 0.5
        fb_sc = gizmo.on_mouse_drag((px, py - 40), box, cam, 800, 600)
        assert fb_sc is not None
        assert "factor" in fb_sc

        # Axis scale
        gizmo.active_handle = "scale_x"
        gizmo.initial_hit_point = np.array([10.0, 0.0, 0.0], dtype=np.float32)
        fb_scx = gizmo.on_mouse_drag((px + 50, py), box, cam, 800, 600)
        assert fb_scx is not None

        gizmo.on_mouse_up()

        # Hit test returning None
        res_none = gizmo.on_mouse_down((-9999, -9999), box, cam, 800, 600)
        assert res_none is False


# ==============================================================================
# 4. Image Renderer & Camera Framing Tests
# ==============================================================================

def test_image_renderer_orientations_and_export():
    # Presets
    for key in ["top", "bottom", "front", "back", "left", "right", "iso", "isometric", "iso_nw", "iso_se", "iso_sw"]:
        vec = parse_orientation(key)
        assert len(vec) == 3
        assert pytest.approx(np.linalg.norm(vec), abs=1e-4) == 1.0

    # Float strings
    v1 = parse_orientation("0, 0, -1")
    assert np.allclose(v1, [0, 0, -1])
    v2 = parse_orientation("45 30")
    assert len(v2) == 3

    # Fallbacks
    v_bad = parse_orientation("invalid_orientation_preset")
    assert np.allclose(v_bad, [0, 0, -1])

    v_zero = parse_orientation([0.0, 0.0, 0.0])
    assert np.allclose(v_zero, [0, 0, -1])

    # setup_camera_for_scene scenarios
    box = BoxModel(length=30, width=30, height=30)

    # 1. pos None, ori None
    c1 = setup_camera_for_scene(box)
    assert c1 is not None

    # 2. pos None, ori set
    c2 = setup_camera_for_scene(box, orientation="iso")
    assert c2 is not None

    # 3. pos set, ori None
    c3 = setup_camera_for_scene(box, position=[100, -100, 80])
    assert c3 is not None

    # 4. pos set, ori set
    c4 = setup_camera_for_scene(box, position=[100, -100, 80], orientation="front")
    assert c4 is not None

    # 5. Empty model bounds fallback
    empty_model = MeshObject(name="Empty")
    c5 = setup_camera_for_scene(empty_model)
    assert c5 is not None

    # Render scene to file formats
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        p_png = tmp_path / "test.png"
        p_jpg = tmp_path / "test.jpg"
        p_bmp = tmp_path / "test.bmp"
        p_webp = tmp_path / "test.webp"

        render_scene_to_file(p_png, box, camera=c1, width=64, height=64)
        assert p_png.exists() and p_png.stat().st_size > 0

        render_scene_to_file(p_jpg, box, camera=c1, width=64, height=64)
        assert p_jpg.exists() and p_jpg.stat().st_size > 0

        render_scene_to_file(p_bmp, box, camera=c1, width=64, height=64)
        assert p_bmp.exists() and p_bmp.stat().st_size > 0

        render_scene_to_file(p_webp, box, camera=c1, width=64, height=64)
        assert p_webp.exists() and p_webp.stat().st_size > 0


# ==============================================================================
# 5. PreviewRenderer Interaction Tests
# ==============================================================================

def test_preview_renderer_inputs_and_cpu_render():
    mock_dpg = create_dpg_mock()
    with patch.multiple("dearpygui.dearpygui", **mock_dpg):
        renderer = PreviewRenderer(width=800, height=600, drawlist_tag="viewport_drawlist")
        box = BoxModel(length=20, width=20, height=20)

        # 1. Flight input (right mouse down)
        mock_dpg["is_mouse_button_down"].side_effect = lambda btn: btn == 1
        mock_dpg["is_key_down"].side_effect = lambda k: k in (1, 3, 5)  # W, A, E
        renderer.handle_flight_input(0.016)
        assert renderer.fly_mode is True

        # Flight input (right mouse not down)
        mock_dpg["is_mouse_button_down"].side_effect = lambda btn: False
        renderer.handle_flight_input(0.016)

        # 2. Mouse input: Scratchpad mode (Ctrl + left down)
        mock_dpg["is_key_down"].side_effect = lambda k: k == 9  # LControl
        mock_dpg["is_mouse_button_down"].side_effect = lambda btn: btn == 0
        mock_dpg["get_mouse_pos"].return_value = (400, 300)
        renderer.handle_mouse_input()
        assert renderer.scratchpad.is_drawing is True

        # Continue drag in scratchpad
        mock_dpg["get_mouse_pos"].return_value = (410, 310)
        renderer.handle_mouse_input()

        # Release mouse in scratchpad
        mock_dpg["is_mouse_button_down"].side_effect = lambda btn: False
        renderer.handle_mouse_input()
        assert renderer.scratchpad.is_drawing is False

        # 3. Gizmo dragging input
        renderer.select_by_object(box)
        renderer.gizmo.is_dragging = True
        renderer.gizmo.active_handle = "x"
        renderer.gizmo.initial_obj_pos = box.position.copy().astype(np.float32)
        renderer.gizmo.initial_hit_point = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        renderer.gizmo.initial_obj_rot = box.rotation.copy().astype(np.float32)
        renderer.gizmo.initial_obj_scale = box.scale.copy().astype(np.float32)
        mock_dpg["is_key_down"].side_effect = lambda k: False
        mock_dpg["is_mouse_button_down"].side_effect = lambda btn: btn == 0
        mock_dpg["get_mouse_pos"].return_value = (450, 300)
        renderer.handle_mouse_input()

        # Release gizmo drag
        mock_dpg["is_mouse_button_down"].side_effect = lambda btn: False
        renderer.handle_mouse_input()
        assert not renderer.gizmo.is_dragging

        # 4. Gizmo hover detection
        renderer.gizmo.enabled = True
        renderer.gizmo.mode = GizmoMode.TRANSLATE
        mock_dpg["get_mouse_pos"].return_value = (400, 300)
        renderer.handle_mouse_input()

        # 5. Camera orbit drag (Left mouse down in viewport)
        renderer._was_left_down = False
        mock_dpg["is_mouse_button_down"].side_effect = lambda btn: btn == 0
        mock_dpg["get_mouse_pos"].return_value = (400, 300)
        renderer.handle_mouse_input()  # Mouse down
        assert renderer.is_dragging is True

        mock_dpg["get_mouse_pos"].return_value = (420, 310)
        renderer.handle_mouse_input()  # Drag orbit

        # 6. Stationary click (< 5px) -> object picking
        renderer.last_mouse_pos = (401, 301)
        renderer._click_start_pos = (400, 300)
        renderer._click_max_drag = 1.0
        renderer._was_left_down = True
        mock_dpg["is_mouse_button_down"].side_effect = lambda btn: False
        renderer.handle_mouse_input()
        assert not renderer.is_dragging

        # 7. Camera pan drag (Right mouse down)
        mock_dpg["is_mouse_button_down"].side_effect = lambda btn: btn == 1
        mock_dpg["get_mouse_pos"].return_value = (400, 300)
        renderer.handle_mouse_input()
        mock_dpg["get_mouse_pos"].return_value = (420, 320)
        renderer.handle_mouse_input()
        mock_dpg["is_mouse_button_down"].side_effect = lambda btn: False
        renderer.handle_mouse_input()

        # 8. Mouse wheel zoom
        mock_dpg["get_mouse_pos"].return_value = (500, 300)
        renderer.on_mouse_wheel(1.0)
        renderer.on_mouse_wheel(-1.0)

        # 9. CPU scene render modes
        renderer.render_mode = "Shaded Wireframe"
        renderer._render_cpu_scene(box, 0.0, 0.0)

        renderer.render_mode = "Shaded"
        renderer._render_cpu_scene(box, 0.0, 0.0)

        renderer.render_mode = "Wireframe"
        renderer.backface_culling = False
        box.color = (100, 150, 200, 255)
        renderer._render_cpu_scene(box, 0.0, 0.0)

        # 10. Drawlist setup and cleanup
        renderer.setup_drawlist("parent_container")
        renderer.cleanup()


# ==============================================================================
# 6. ProgressManager Tests
# ==============================================================================

def test_progress_manager_branches():
    # Rich vs non-rich
    err_cb = MagicMock(side_effect=RuntimeError("Callback failure"))
    pm = ProgressManager(total=10, description="TestTask", unit="items", use_rich=False, callback=err_cb)

    with pm:
        assert ProgressManager.get_current() is pm
        sub_id = pm.start_task("SubTask", total=5)
        pm.set_stage("Phase 1", total=5)
        pm.update(advance=1.0, task_id=sub_id, message="Step 1")
        pm.update(completed=5.0, task_id=sub_id)
        pm.finish_task(sub_id, message="Done")

        # Track generator without len
        gen = (x * 2 for x in range(3))
        results = list(pm.track(gen, description="GenTask"))
        assert results == [0, 2, 4]

    assert ProgressManager.get_current() is None
    pm.close()  # Double close test

    # NullProgress
    np_prog = NullProgress()
    with np_prog:
        t_id = np_prog.start_task("Silent", 10)
        assert t_id == 0
        np_prog.set_stage("Stage")
        np_prog.update(advance=1)
        np_prog.finish_task(0)
        items = list(np_prog.track([1, 2, 3]))
        assert items == [1, 2, 3]
        np_prog.close()


# ==============================================================================
# 7. SceneViewerApp Multi-Format File Management Tests
# ==============================================================================

def test_scene_viewer_file_management(tmp_path):
    """Verify SceneViewerApp multi-format file management (save/load GLB, STL, OBJ, BLEND, PLY, DXF)."""
    from cad.view import SceneViewerApp
    from cad.scene.base import ModelWrapperScene
    from cad.core.primitives import BoxModel
    from cad.core.io import CADExporter, CADLoader

    viewer = SceneViewerApp.__new__(SceneViewerApp)
    viewer.renderer = MagicMock()
    viewer.status_message = ""
    viewer.default_stl_path = str(tmp_path / "default.stl")
    viewer.default_file_path = str(tmp_path / "default.glb")
    viewer.scene_entries = {}
    viewer.scene_names = []
    viewer.active_scene = None
    viewer.active_scene_name = "TestScene"
    viewer.update_stats_ui = MagicMock()
    viewer.get_model_safe = MagicMock(return_value=BoxModel(10, 10, 10))

    with patch("cad.view.dpg.set_value") as mock_set_val, \
         patch("cad.view.dpg.configure_item") as mock_cfg:

        # 1. Status reporting
        with patch("cad.view.dpg.does_item_exist", return_value=True):
            viewer._set_file_status("Ready", color=(100, 200, 100, 255))
            assert viewer.status_message == "Ready"
            viewer._set_stl_status("Legacy Ready")
            assert viewer.status_message == "Legacy Ready"

        # 2. File selection & extension auto-sync
        with patch("cad.view.dpg.does_item_exist", return_value=True):
            # Single selection with .blend
            viewer._file_selected("dialog", {"file_path_name": str(tmp_path / "robot.blend")})
            assert any(call.args[1] == "BLEND" for call in mock_set_val.call_args_list)

            # Dictionary selections with .stl
            mock_set_val.reset_mock()
            viewer._stl_file_selected("dialog", {"selections": {"0": str(tmp_path / "gear.stl")}})
            assert any(call.args[1] == "STL" for call in mock_set_val.call_args_list)

        # 3. Format dropdown changed
        with patch("cad.view.dpg.does_item_exist", return_value=True), \
             patch("cad.view.dpg.get_value", return_value=str(tmp_path / "model.glb")):
            viewer._on_file_format_changed("combo", "OBJ")
            assert any("model.obj" in str(call.args[1]) for call in mock_set_val.call_args_list)

            mock_set_val.reset_mock()
            viewer._on_file_format_changed("combo", "AUTO")
            mock_set_val.assert_not_called()

        # 4. Save file callback (STL, OBJ, GLB, BLEND, locked fallback, error handling)
        # 4a. Error when no model geometry
        viewer.get_model_safe.return_value = None
        with patch("cad.view.dpg.does_item_exist", return_value=False):
            viewer.save_file_callback()
            assert "Error: No 3D model geometry" in viewer.status_message

        # Restore valid model
        box = BoxModel(10, 10, 10)
        viewer.get_model_safe.return_value = box

        # 4b. Save to STL via save_file_callback and save_stl_callback
        stl_target = tmp_path / "box_saved.stl"
        with patch("cad.view.dpg.does_item_exist", side_effect=lambda tag: tag in ("input_file_path", "combo_file_format")), \
             patch("cad.view.dpg.get_value", side_effect=lambda tag: str(stl_target) if tag == "input_file_path" else "STL"):
            viewer.save_file_callback()
            assert stl_target.is_file()
            assert "Saved STL" in viewer.status_message

        # 4c. Save to OBJ
        obj_target = tmp_path / "box_saved.obj"
        with patch("cad.view.dpg.does_item_exist", side_effect=lambda tag: tag in ("input_file_path", "combo_file_format")), \
             patch("cad.view.dpg.get_value", side_effect=lambda tag: str(obj_target) if tag == "input_file_path" else "OBJ"):
            viewer.save_file_callback()
            assert obj_target.is_file()
            assert "Saved OBJ" in viewer.status_message

        # 4d. Save to GLB via export_cad_callback
        glb_target = tmp_path / "box_saved.glb"
        with patch("cad.view.dpg.does_item_exist", side_effect=lambda tag: tag in ("input_file_path", "combo_file_format")), \
             patch("cad.view.dpg.get_value", side_effect=lambda tag: str(glb_target) if tag == "input_file_path" else "GLB"):
            viewer.export_cad_callback()
            assert glb_target.is_file()
            assert "Saved GLB" in viewer.status_message

        # 4e. Save to BLEND
        blend_target = tmp_path / "box_saved.blend"
        with patch("cad.view.dpg.does_item_exist", side_effect=lambda tag: tag in ("input_file_path", "combo_file_format")), \
             patch("cad.view.dpg.get_value", side_effect=lambda tag: str(blend_target) if tag == "input_file_path" else "BLEND"):
            from cad.core.io.blender import is_blender_available
            if not is_blender_available():
                def _fake_export(model, path, **kwargs):
                    path.write_bytes(b"BLEND")
                    return path
                with patch("cad.core.io.exporter.CADExporter.export", side_effect=_fake_export):
                    viewer.save_file_callback()
                    assert blend_target.is_file()
                    assert "Saved BLEND" in viewer.status_message
            else:
                viewer.save_file_callback()
                assert blend_target.is_file()
                assert "Saved BLEND" in viewer.status_message

        # 4f. Locked-file fallback on PermissionError
        locked_target = tmp_path / "locked.stl"
        with patch("cad.view.dpg.does_item_exist", side_effect=lambda tag: tag == "input_file_path"), \
             patch("cad.view.dpg.get_value", return_value=str(locked_target)), \
             patch("cad.core.io.exporter.CADExporter.export", side_effect=[PermissionError("File in use"), locked_target]):
            viewer.save_file_callback()
            assert "was locked by external app" in viewer.status_message

        # 4g. PermissionError on alternate path failure
        with patch("cad.view.dpg.does_item_exist", side_effect=lambda tag: tag == "input_file_path"), \
             patch("cad.view.dpg.get_value", return_value=str(locked_target)), \
             patch("cad.core.io.exporter.CADExporter.export", side_effect=[PermissionError("File in use"), PermissionError("Alt failed")]):
            viewer.save_file_callback()
            assert "Permission error saving" in viewer.status_message

        # 4h. Generic export error
        with patch("cad.view.dpg.does_item_exist", side_effect=lambda tag: tag == "input_file_path"), \
             patch("cad.view.dpg.get_value", return_value=str(locked_target)), \
             patch("cad.core.io.exporter.CADExporter.export", side_effect=RuntimeError("Disk failure")):
            viewer.save_file_callback()
            assert "Error saving" in viewer.status_message

        # 5. Load file callback (STL, BLEND, OBJ, GLB, missing, error)
        # 5a. File not found
        with patch("cad.view.dpg.does_item_exist", side_effect=lambda tag: tag == "input_file_path"), \
             patch("cad.view.dpg.get_value", return_value=str(tmp_path / "nonexistent.stl")):
            viewer.load_file_callback()
            assert "Error: File not found" in viewer.status_message

        # 5b. Load valid STL file
        viewer.register_in_memory_scene = MagicMock()
        with patch("cad.view.dpg.does_item_exist", side_effect=lambda tag: tag == "input_file_path"), \
             patch("cad.view.dpg.get_value", return_value=str(stl_target)):
            viewer.load_file_callback()
            assert viewer.register_in_memory_scene.called
            assert "Loaded STL" in viewer.status_message

        # 5c. Load valid BLEND file via load_stl_callback alias
        viewer.register_in_memory_scene.reset_mock()
        with patch("cad.view.dpg.does_item_exist", side_effect=lambda tag: tag == "input_file_path"), \
             patch("cad.view.dpg.get_value", return_value=str(blend_target)):
            if not is_blender_available():
                fake_entry = MagicMock()
                with patch("cad.core.common.capabilities.is_blender_installed", return_value=True), \
                     patch("cad.view.load_scene_from_file", return_value=fake_entry):
                    viewer.load_stl_callback()
                    assert viewer.register_in_memory_scene.called
                    assert "Loaded BLEND" in viewer.status_message
            else:
                viewer.load_stl_callback()
                assert viewer.register_in_memory_scene.called
                assert "Loaded BLEND" in viewer.status_message

        # 5d. Load valid OBJ file
        viewer.register_in_memory_scene.reset_mock()
        with patch("cad.view.dpg.does_item_exist", side_effect=lambda tag: tag == "input_file_path"), \
             patch("cad.view.dpg.get_value", return_value=str(obj_target)):
            viewer.load_file_callback()
            assert viewer.register_in_memory_scene.called
            assert "Loaded OBJ" in viewer.status_message

        # 5e. Load error exception handling
        with patch("cad.view.dpg.does_item_exist", side_effect=lambda tag: tag == "input_file_path"), \
             patch("cad.view.dpg.get_value", return_value=str(stl_target)), \
             patch("cad.view.load_scene_from_file", side_effect=RuntimeError("Corrupt STL")):
            viewer.load_file_callback()
            assert "Error loading" in viewer.status_message


def test_cad_file_manager_defaults_to_cwd(tmp_path, monkeypatch):
    """Verify CAD file manager uses current working directory by default instead of package root."""
    from cad.view import SceneViewerApp

    monkeypatch.chdir(tmp_path)
    viewer = SceneViewerApp.__new__(SceneViewerApp)

    current_dir = Path.cwd().resolve()
    viewer.default_stl_path = str((current_dir / "export.stl").resolve())
    viewer.default_file_path = str((current_dir / "export.glb").resolve())
    viewer._last_browsed_dir = str(current_dir)

    assert Path(viewer.default_file_path).parent == tmp_path.resolve()
    assert Path(viewer.default_stl_path).parent == tmp_path.resolve()

    with patch("cad.view.dpg.does_item_exist", return_value=True), \
         patch("cad.view.dpg.configure_item") as mock_cfg, \
         patch("cad.view.dpg.show_item") as mock_show, \
         patch("cad.view.dpg.get_value", return_value=""):
        viewer._show_cad_file_dialog()
        mock_cfg.assert_any_call("cad_file_dialog", default_path=str(tmp_path.resolve()))
        mock_show.assert_called_with("cad_file_dialog")


def test_default_stl_path_property_compatibility(tmp_path):
    """Verify default_stl_path backwards compatibility property derives from default_file_path and updates it."""
    from cad.view import SceneViewerApp

    viewer = SceneViewerApp.__new__(SceneViewerApp)
    # Default behavior when default_file_path is set
    viewer.default_file_path = str(tmp_path / "model.glb")
    assert viewer.default_stl_path == str(tmp_path / "model.stl")

    # Setting custom STL updates default_file_path
    custom_stl = str(tmp_path / "custom.stl")
    viewer.default_stl_path = custom_stl
    assert viewer.default_stl_path == custom_stl
    assert viewer.default_file_path == custom_stl

    # Fallback when default_file_path is not defined
    delattr(viewer, "default_file_path")
    assert viewer.default_stl_path.endswith(".stl")


def test_camera_first_person_look_navigation():
    """Verify right-click first person look navigation vs middle-click pan navigation."""
    from cad.core.rendering.camera import FlyingCamera
    from cad.core.rendering.preview import PreviewRenderer
    from unittest.mock import patch

    cam = FlyingCamera(eye=(0.0, -100.0, 50.0), target=(0.0, 0.0, 0.0))
    initial_eye = cam.eye.copy()
    initial_target = cam.target.copy()

    # 1. FlyingCamera.look rotates target while keeping eye fixed in place
    cam.look(15.0, 10.0)
    assert np.allclose(cam.eye, initial_eye), "Camera eye must stay fixed during look"
    assert not np.allclose(cam.target, initial_target), "Camera target must rotate during look"

    # 2. Clamping pitch during extreme look up/down
    cam.look(0.0, 100000.0)
    assert cam.pitch <= math.radians(89.0)
    cam.look(0.0, -200000.0)
    assert cam.pitch >= -math.radians(89.0)

    # 3. Test PreviewRenderer mouse input with right drag (Look) and middle drag (Pan)
    mock_dpg = {
        "get_mouse_pos": lambda **kwargs: (400, 300),
        "is_mouse_button_down": lambda btn: False,
        "is_key_down": lambda k: False,
        "does_item_exist": lambda tag: False,
        "delete_item": lambda tag, **kwargs: None,
    }
    with patch.multiple("dearpygui.dearpygui", **mock_dpg):
        renderer = PreviewRenderer(width=800, height=600, drawlist_tag="viewport_drawlist")
        renderer.camera = FlyingCamera(eye=(0.0, -100.0, 50.0), target=(0.0, 0.0, 0.0))
        eye_before = renderer.camera.eye.copy()
        target_before = renderer.camera.target.copy()

        # Frame 1: Right-Click Down at (400, 300) inside viewport
        with patch("dearpygui.dearpygui.get_mouse_pos", return_value=(400, 300)), \
             patch("dearpygui.dearpygui.is_mouse_button_down", side_effect=lambda btn: btn == 1):
            renderer.handle_mouse_input()
        assert renderer.is_dragging is True
        assert renderer.drag_button == 1

        # Frame 2: Move mouse to (420, 310) while holding right click
        with patch("dearpygui.dearpygui.get_mouse_pos", return_value=(420, 310)), \
             patch("dearpygui.dearpygui.is_mouse_button_down", side_effect=lambda btn: btn == 1):
            renderer.handle_mouse_input()

        assert renderer.fly_mode is True
        assert np.allclose(renderer.camera.eye, eye_before), "Right-drag must rotate without translating eye"
        assert not np.allclose(renderer.camera.target, target_before), "Right-drag must update target look direction"

        # Frame 3: Mouse released
        with patch("dearpygui.dearpygui.get_mouse_pos", return_value=(420, 310)), \
             patch("dearpygui.dearpygui.is_mouse_button_down", return_value=False):
            renderer.handle_mouse_input()
        assert renderer.is_dragging is False

        # Middle-Click Drag (button == 2) -> Panning
        eye_before_pan = renderer.camera.eye.copy()
        target_before_pan = renderer.camera.target.copy()

        # Frame 4: Middle-Click Down at (400, 300)
        with patch("dearpygui.dearpygui.get_mouse_pos", return_value=(400, 300)), \
             patch("dearpygui.dearpygui.is_mouse_button_down", side_effect=lambda btn: btn == 2):
            renderer.handle_mouse_input()
        assert renderer.is_dragging is True
        assert renderer.drag_button == 2

        # Frame 5: Move mouse to (430, 320) while holding middle click
        with patch("dearpygui.dearpygui.get_mouse_pos", return_value=(430, 320)), \
             patch("dearpygui.dearpygui.is_mouse_button_down", side_effect=lambda btn: btn == 2):
            renderer.handle_mouse_input()

        assert not np.allclose(renderer.camera.eye, eye_before_pan), "Middle-drag pan must translate camera eye"
        assert not np.allclose(renderer.camera.target, target_before_pan), "Middle-drag pan must translate target"


def test_scene_viewer_on_object_selected_binding():
    """Verify PreviewRenderer.on_object_selected is hooked to SceneViewerApp and updates UI."""
    from cad.view import SceneViewerApp
    from cad.core.primitives import BoxModel
    from unittest.mock import patch, MagicMock

    app = SceneViewerApp(start_bridge=False, use_opengl=False)
    assert app.renderer.on_object_selected == app.on_object_selected, (
        "PreviewRenderer.on_object_selected callback must be hooked to SceneViewerApp"
    )

    box = BoxModel(length=20, width=30, height=10, name="Test_Box")
    info = {
        "class": "BoxModel",
        "parent": "None",
        "size": [20.0, 30.0, 10.0],
        "position": [0.0, 0.0, 5.0],
        "min_xyz": [-10.0, -15.0, 0.0],
        "max_xyz": [10.0, 15.0, 10.0],
        "color": [1.0, 0.5, 0.2, 1.0],
        "face_count": 12,
        "vertex_count": 8,
    }

    mock_values = {}
    with patch("cad.view.dpg") as mock_dpg:
        mock_dpg.does_item_exist.return_value = True
        mock_dpg.set_value.side_effect = lambda tag, val: mock_values.update({tag: val})

        # Trigger object selection on the renderer
        app.renderer.select_object(box, "Test_Box", info)

        assert mock_values.get("prop_obj_name") == "Test_Box"
        assert mock_values.get("prop_obj_type") == "BoxModel"
        assert mock_values.get("prop_obj_dim") == "20.0 x 30.0 x 10.0 mm"
        assert mock_values.get("prop_obj_pos") == "[0.0, 0.0, 5.0] mm"
        mock_dpg.show_item.assert_any_call("group_selected_details")

        # Deselect
        app.renderer.deselect()
        assert mock_values.get("prop_obj_name") == "(None - Click object in 3D view)"


def test_gizmo_scale_full_lifecycle():
    """Verify TransformGizmo click-and-drag scaling lifecycle for all handles and renderer info updates."""
    from cad.core.primitives import BoxModel
    from cad.core.rendering.gizmo import TransformGizmo, GizmoMode
    from cad.core.rendering.camera import FlyingCamera
    from cad.core.rendering.preview import PreviewRenderer
    from unittest.mock import patch, MagicMock

    box = BoxModel(length=20.0, width=20.0, height=20.0, name="ScaleBox")
    cam = FlyingCamera(eye=(0.0, -100.0, 0.0), target=(0.0, 0.0, 0.0))
    gizmo = TransformGizmo(mode=GizmoMode.SCALE)

    # 1. Click on scale_x handle
    center = box.position.copy()
    world_len = gizmo.compute_world_scale(center, cam, 800, 600)
    sc_pts, _, val = cam.project_points(
        np.array([center, center + [world_len, 0.0, 0.0]]), 800, 600
    )
    click_pos = (float(sc_pts[1, 0]), float(sc_pts[1, 1]))

    grabbed = gizmo.on_mouse_down(click_pos, box, cam, 800, 600)
    assert grabbed is True
    assert gizmo.active_handle == "scale_x"
    assert gizmo.initial_hit_point is not None

    # Drag scale_x outward
    drag_pos = (click_pos[0] + 50.0, click_pos[1])
    feedback = gizmo.on_mouse_drag(drag_pos, box, cam, 800, 600)
    assert feedback is not None
    assert "factor" in feedback
    assert box.scale[0] > 1.0
    assert box.scale[1] == 1.0
    assert box.scale[2] == 1.0

    gizmo.on_mouse_up()
    assert gizmo.is_dragging is False
    assert gizmo.active_handle is None

    # 2. Click on scale_uniform handle
    box.scale = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    sc_c, _, _ = cam.project_points(np.array([center]), 800, 600)
    click_uni = (float(sc_c[0, 0]), float(sc_c[0, 1]))

    grabbed_uni = gizmo.on_mouse_down(click_uni, box, cam, 800, 600)
    assert grabbed_uni is True
    assert gizmo.active_handle == "scale_uniform"

    # Drag uniform up / right to enlarge
    feedback_uni = gizmo.on_mouse_drag((click_uni[0] + 30.0, click_uni[1] - 30.0), box, cam, 800, 600)
    assert feedback_uni is not None
    assert feedback_uni["factor"] > 1.0
    assert np.all(box.scale > 1.0)

    gizmo.on_mouse_up()

    # 3. Test PreviewRenderer.update_selected_object_info
    box.scale = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    renderer = PreviewRenderer(width=800, height=600, use_opengl=False)
    renderer.select_object(box, "ScaleBox")
    orig_size = renderer.selected_object_info["size"][0]

    box.scale = np.array([2.0, 2.0, 2.0], dtype=np.float32)
    renderer.update_selected_object_info(rebuild_props=False)
    new_size = renderer.selected_object_info["size"][0]
    assert np.isclose(new_size, orig_size * 2.0, rtol=1e-3)


def test_import_and_export_file_selector_dialog_filters(tmp_path):
    """Verify Import and Export file selector window includes All Supported Files and 3D Models filters."""
    from cad.view import SceneViewerApp

    viewer = SceneViewerApp.__new__(SceneViewerApp)
    viewer.default_file_path = str(tmp_path / "model.3mf")

    # Verify helper methods exist and trigger dialog configuration
    with patch("cad.view.dpg.does_item_exist", return_value=True), \
         patch("cad.view.dpg.configure_item") as mock_cfg, \
         patch("cad.view.dpg.show_item") as mock_show, \
         patch("cad.view.dpg.get_value", return_value=str(tmp_path / "model.3mf")):
        viewer._show_import_file_dialog()
        mock_cfg.assert_any_call("cad_file_dialog", default_path=str(tmp_path.resolve()))
        mock_show.assert_called_with("cad_file_dialog")

        mock_show.reset_mock()
        viewer._show_export_file_dialog()
        mock_show.assert_called_with("cad_file_dialog")

    # Verify file selection updates inputs and format dropdown
    test_file = str(tmp_path / "assembly.3mf")
    with patch("cad.view.dpg.does_item_exist", return_value=True), \
         patch("cad.view.dpg.configure_item"), \
         patch("cad.view.dpg.set_value") as mock_set:
        viewer._file_selected("cad_file_dialog", {"file_path_name": test_file})
        mock_set.assert_any_call("input_file_path", str(Path(test_file).resolve()))
        mock_set.assert_any_call("combo_file_format", "3MF")

        mock_set.reset_mock()
        fbx_file = str(tmp_path / "model.fbx")
        viewer._file_selected("cad_file_dialog", {"file_path_name": fbx_file})
        mock_set.assert_any_call("input_file_path", str(Path(fbx_file).resolve()))
        mock_set.assert_any_call("combo_file_format", "FBX")


def test_live_slicing_inspector_controls():
    """Verify live slicing inspector plane positioning, stepping, flipping, and renderer updates."""
    from cad.view import SceneViewerApp
    from cad.core.rendering.preview import PreviewRenderer
    from cad.core.rendering.camera import FlyingCamera

    viewer = SceneViewerApp.__new__(SceneViewerApp)
    cam = FlyingCamera()
    viewer.renderer = PreviewRenderer(width=400, height=300, camera=cam)
    box = BoxModel(30.0, 30.0, 30.0)
    viewer.get_model_safe = MagicMock(return_value=box)
    viewer.status_message = ""

    dpg_vals = {
        "chk_slice_enable": True,
        "chk_slice_flip": False,
        "combo_slice_axis": "Z (Horizontal / Layers)",
        "slider_slice_pos": 5.0,
        "input_slice_step": 0.2,
    }

    with patch("cad.view.dpg.does_item_exist", return_value=True), \
         patch("cad.view.dpg.get_value", side_effect=lambda tag: dpg_vals.get(tag, 0.0)), \
         patch("cad.view.dpg.set_value") as mock_set, \
         patch("cad.view.dpg.configure_item") as mock_cfg:

        # 1. Apply slicing plane
        viewer._apply_slicing_plane(enabled=True)
        assert viewer.renderer.clip_plane_enabled is True
        assert viewer.renderer.clip_plane is not None
        np.testing.assert_allclose(viewer.renderer.clip_plane[0], [0.0, 0.0, 1.0])
        # Offset is relative to object center (box 30mm height -> center z=15.0, offset=5.0 -> 20.0)
        assert viewer.renderer.clip_plane[1] == 20.0

        # 2. Flip normal
        dpg_vals["chk_slice_flip"] = True
        viewer._on_slice_flip_toggled()
        np.testing.assert_allclose(viewer.renderer.clip_plane[0], [0.0, 0.0, -1.0])
        assert viewer.renderer.clip_plane[1] == -20.0

        # 3. Change axis to X
        dpg_vals["combo_slice_axis"] = "X (Side / Sagittal)"
        viewer._on_slice_axis_changed(app_data="X (Side / Sagittal)")
        assert mock_cfg.called

        # 4. Step slice position forward and backward
        viewer._on_slice_step_clicked(sign=1)
        mock_set.assert_any_call("slider_slice_pos", 5.2)

        viewer._on_slice_step_clicked(sign=-1)
        mock_set.assert_any_call("slider_slice_pos", 4.8)

        # 5. Disable slicing plane
        viewer._on_live_slicing_toggled(app_data=False)
        assert viewer.renderer.clip_plane_enabled is False
        assert viewer.renderer.clip_plane is None

        # 6. Reset slicing plane
        viewer._on_slice_reset_clicked()
        assert viewer.renderer.clip_plane_enabled is False


def test_live_slicing_layer_analysis_and_cavity_filling(tmp_path):
    """Verify layer contour analysis, cavity detection, filling, and SVG export."""
    from cad.view import SceneViewerApp
    from cad.core.rendering.preview import PreviewRenderer
    from cad.core.rendering.camera import FlyingCamera
    import trimesh

    viewer = SceneViewerApp.__new__(SceneViewerApp)
    cam = FlyingCamera()
    viewer.renderer = PreviewRenderer(width=400, height=300, camera=cam)
    viewer.active_scene = MagicMock()
    viewer.rebuild_scene_objects_tree = MagicMock()
    viewer.update_stats_ui = MagicMock()
    viewer.status_message = ""

    # Create solid box
    box = BoxModel(20.0, 20.0, 20.0)
    viewer.get_model_safe = MagicMock(return_value=box)

    dpg_vals = {
        "chk_slice_enable": True,
        "chk_slice_flip": False,
        "combo_slice_axis": "Z (Horizontal / Layers)",
        "slider_slice_pos": 0.0,
    }

    with patch("cad.view.dpg.does_item_exist", return_value=True), \
         patch("cad.view.dpg.get_value", side_effect=lambda tag: dpg_vals.get(tag, 0.0)), \
         patch("cad.view.dpg.set_value") as mock_set, \
         patch("cad.view.dpg.configure_item") as mock_cfg:

        # 1. Analyze solid layer -> should pass solid
        viewer._on_analyze_layer_clicked()
        mock_set.assert_any_call("text_slice_status", "✅ PASS: Solid Layer")

        # 2. Analyze model with an internal cavity
        # Outer box 40mm, inner void box 20mm (inverted normals)
        outer_box = trimesh.creation.box(extents=(40.0, 40.0, 40.0))
        inner_box = trimesh.creation.box(extents=(20.0, 20.0, 20.0))
        inner_box.invert()
        hollow_mesh = outer_box + inner_box
        hollow_obj = CADPart("hollow", vertices=hollow_mesh.vertices, faces=hollow_mesh.faces)
        viewer.get_model_safe = MagicMock(return_value=hollow_obj)

        viewer._on_analyze_layer_clicked()
        # Should detect cavity / void
        assert any("CAVITY DETECTED" in str(call) for call in mock_set.call_args_list)

        # 3. Fill cavity button
        viewer._on_slice_fill_cavity_clicked()
        assert viewer.rebuild_scene_objects_tree.called
        assert "Filled interior cavity" in viewer.status_message

        # 4. SVG export at slice plane
        original_cwd = Path.cwd()
        try:
            import os
            os.chdir(tmp_path)
            viewer._on_slice_export_svg_clicked()
            assert "Exported slice SVG" in viewer.status_message
            exported_svgs = list(tmp_path.glob("*.svg"))
            assert len(exported_svgs) >= 1
            assert exported_svgs[0].stat().st_size > 0
        finally:
            os.chdir(original_cwd)


def test_live_slicing_flip_and_assembly_screws_preservation():
    """Verify Z-axis flip does not double-negate offset and fill_cavity preserves assembly fasteners."""
    from cad.view import SceneViewerApp
    from cad.core.rendering.preview import PreviewRenderer
    from cad.core.rendering.gl_preview import OpenGLOffscreenRenderer
    from cad.core.rendering.camera import FlyingCamera
    from cad.scenes.assembly_demo import AssemblyDemoScene

    viewer = SceneViewerApp.__new__(SceneViewerApp)
    cam = FlyingCamera()
    viewer.renderer = PreviewRenderer(width=400, height=300, camera=cam)
    # Attach a mock gl_renderer with set_clip_plane
    gl_mock = MagicMock()
    viewer.renderer.gl_renderer = gl_mock
    viewer.status_message = ""

    # 1. Verify set_clip_plane passes raw_offset to gl_renderer when flip=True
    viewer.renderer.set_clip_plane(axis="Z", offset=15.0, flip=True, enabled=True, cap=True)
    assert viewer.renderer.clip_plane_enabled is True
    # CPU clip plane: normal is [0, 0, -1], offset is -15.0
    np.testing.assert_allclose(viewer.renderer.clip_plane[0], [0.0, 0.0, -1.0])
    assert viewer.renderer.clip_plane[1] == -15.0
    # GL renderer must receive raw_offset=15.0, flip=True, so it does not double negate!
    gl_mock.set_clip_plane.assert_called_with(axis="Z", offset=15.0, flip=True, enabled=True, cap=True)

    # 2. Verify OpenGLOffscreenRenderer itself sets the exact same normal and offset
    with patch("cad.core.rendering.gl_preview.glfw"):
        gl_renderer = OpenGLOffscreenRenderer.__new__(OpenGLOffscreenRenderer)
        gl_renderer.invalidate_geometry = MagicMock()
        gl_renderer.set_clip_plane(axis="Z", offset=15.0, flip=True, enabled=True, cap=True)
        np.testing.assert_allclose(gl_renderer.clip_plane[0], [0.0, 0.0, -1.0])
        assert gl_renderer.clip_plane[1] == -15.0

    # 3. Verify fill_cavity on an assembly demo preserves all screws and lid
    scene = AssemblyDemoScene()
    asm = scene.construct_model()
    viewer.active_scene = scene
    viewer.rebuild_scene_objects_tree = MagicMock()
    viewer.update_stats_ui = MagicMock()
    viewer.get_model_safe = MagicMock(return_value=asm)
    viewer._on_analyze_layer_clicked = MagicMock()

    part_names_before = [p.name for p in asm.parts]
    assert "Screw_M3_1" in part_names_before
    assert "Enclosure_Lid" in part_names_before
    assert len(part_names_before) == 6

    with patch("cad.view.dpg.does_item_exist", return_value=True), \
         patch("cad.view.dpg.get_value", return_value="Z"), \
         patch("cad.view.dpg.set_value"):
        viewer._on_slice_fill_cavity_clicked()

    part_names_after = [p.name for p in asm.parts]
    # Screws and lid MUST remain intact in the assembly!
    assert "Screw_M3_1" in part_names_after
    assert "Screw_M3_2" in part_names_after
    assert "Screw_M3_3" in part_names_after
    assert "Screw_M3_4" in part_names_after
    assert "Enclosure_Lid" in part_names_after
    assert len(part_names_after) == 6
    assert "preserved" in viewer.status_message

    # Ensure no doubled transforms / floating parts
    lid_after = next(p for p in asm.parts if p.name == "Enclosure_Lid")
    assert np.isclose(lid_after.position[2], 24.0, atol=0.1)
    assert lid_after.get_vertices()[:, 2].max() <= 28.0
    base_after = next(p for p in asm.parts if "Enclosure_Base" in p.name)
    assert np.isclose(base_after.position[2], 0.0, atol=0.1)


# ==============================================================================
# 11. Distance-Dependent Navigation Speed & Anchor Tests
# ==============================================================================

def test_camera_distance_dependent_navigation_speed():
    """Verify camera movement speed scales with distance(camera_pos, anchor_pos_) for WASD and Pan."""
    from cad.core.rendering.camera import FlyingCamera, distance

    # 1. Standalone distance helper
    p1 = np.array([10.0, 0.0, 0.0], dtype=np.float32)
    p2 = np.array([10.0, 30.0, 40.0], dtype=np.float32)
    assert pytest.approx(distance(p1, p2), abs=1e-4) == 50.0

    # 2. Distance-dependent WASD flight speed
    # Camera at distance 50 vs Camera at distance 100
    cam_close = FlyingCamera(eye=np.array([0.0, -50.0, 0.0]), target=np.array([0.0, 0.0, 0.0]), speed_coef=1.0)
    cam_far = FlyingCamera(eye=np.array([0.0, -100.0, 0.0]), target=np.array([0.0, 0.0, 0.0]), speed_coef=1.0)

    eye_close_init = cam_close.eye.copy()
    eye_far_init = cam_far.eye.copy()

    dt = 0.1
    cam_close.fly(forward=1.0, right=0.0, up=0.0, dt=dt)
    cam_far.fly(forward=1.0, right=0.0, up=0.0, dt=dt)

    moved_close = float(np.linalg.norm(cam_close.eye - eye_close_init))
    moved_far = float(np.linalg.norm(cam_far.eye - eye_far_init))

    # Expect: moved = distance * speed_coef * dt
    # Close: 50 * 1.0 * 0.1 = 5.0
    # Far: 100 * 1.0 * 0.1 = 10.0
    assert pytest.approx(moved_close, abs=1e-3) == 5.0
    assert pytest.approx(moved_far, abs=1e-3) == 10.0
    assert pytest.approx(moved_far, abs=1e-3) == 2.0 * moved_close

    # Test speed_coef multiplier
    cam_boosted = FlyingCamera(eye=np.array([0.0, -100.0, 0.0]), target=np.array([0.0, 0.0, 0.0]), speed_coef=2.5)
    eye_boosted_init = cam_boosted.eye.copy()
    cam_boosted.fly(forward=1.0, right=0.0, up=0.0, dt=dt)
    moved_boosted = float(np.linalg.norm(cam_boosted.eye - eye_boosted_init))
    assert pytest.approx(moved_boosted, abs=1e-3) == 25.0

    # 3. Distance-dependent Middle-Button Pan Speed
    cam_pan_close = FlyingCamera(eye=np.array([0.0, -50.0, 0.0]), target=np.array([0.0, 0.0, 0.0]), speed_coef=1.0)
    cam_pan_far = FlyingCamera(eye=np.array([0.0, -100.0, 0.0]), target=np.array([0.0, 0.0, 0.0]), speed_coef=1.0)

    eye_pan_c0 = cam_pan_close.eye.copy()
    eye_pan_f0 = cam_pan_far.eye.copy()

    cam_pan_close.pan(delta_x=10.0, delta_y=10.0, viewport_height=600.0)
    cam_pan_far.pan(delta_x=10.0, delta_y=10.0, viewport_height=600.0)

    panned_close = float(np.linalg.norm(cam_pan_close.eye - eye_pan_c0))
    panned_far = float(np.linalg.norm(cam_pan_far.eye - eye_pan_f0))

    # Panning twice as far from anchor produces exactly twice the world displacement
    assert pytest.approx(panned_far, abs=1e-3) == 2.0 * panned_close

    # Pan speed coefficient scaling
    cam_pan_custom = FlyingCamera(eye=np.array([0.0, -100.0, 0.0]), target=np.array([0.0, 0.0, 0.0]), pan_speed_coef=3.0)
    eye_pan_cust0 = cam_pan_custom.eye.copy()
    cam_pan_custom.pan(delta_x=10.0, delta_y=10.0, viewport_height=600.0)
    panned_custom = float(np.linalg.norm(cam_pan_custom.eye - eye_pan_cust0))
    assert pytest.approx(panned_custom, abs=1e-3) == 3.0 * panned_far


def test_camera_anchor_properties_and_accessors():
    """Verify camera anchor, anchor_pos, camera_pos aliases and move_speed property."""
    from cad.core.rendering.camera import FlyingCamera
    from cad.core.rendering.preview import PreviewRenderer

    cam = FlyingCamera(eye=np.array([0.0, 0.0, 120.0]), target=np.array([0.0, 0.0, 20.0]), speed_coef=1.5)
    assert pytest.approx(cam.distance_to_anchor(), abs=1e-3) == 100.0
    assert np.allclose(cam.anchor, [0.0, 0.0, 20.0])
    assert np.allclose(cam.anchor_pos, [0.0, 0.0, 20.0])
    assert np.allclose(cam.camera_pos, [0.0, 0.0, 120.0])
    assert pytest.approx(cam.get_movement_speed(), abs=1e-3) == 150.0  # dist 100 * coef 1.5

    # Move speed getter and setter backwards compatibility
    assert pytest.approx(cam.move_speed, abs=1e-3) == 150.0
    cam.move_speed = 300.0
    assert pytest.approx(cam.speed_coef, abs=1e-3) == 3.0

    # Set anchor / anchor_pos updates target and recomputes distance
    cam.anchor = np.array([0.0, 0.0, 70.0])
    assert np.allclose(cam.target, [0.0, 0.0, 70.0])
    assert pytest.approx(cam.distance_to_anchor(), abs=1e-3) == 50.0

    cam.camera_pos = np.array([0.0, 0.0, 170.0])
    assert np.allclose(cam.eye, [0.0, 0.0, 170.0])
    assert pytest.approx(cam.distance_to_anchor(), abs=1e-3) == 100.0

    # PreviewRenderer forwarding
    renderer = PreviewRenderer(width=400, height=300, camera=cam)
    assert pytest.approx(renderer.speed_coef, abs=1e-3) == 3.0
    renderer.speed_coef = 2.0
    assert pytest.approx(cam.speed_coef, abs=1e-3) == 2.0

    assert renderer.pan_speed_coef is None
    renderer.pan_speed_coef = 1.25
    assert pytest.approx(cam.pan_speed_coef, abs=1e-3) == 1.25
    assert pytest.approx(cam.effective_pan_speed_coef, abs=1e-3) == 1.25


def test_orbit_selected_object_center():
    """Verify turntable orbit rotates around the selected object center without centering the camera view on it."""
    from cad.core.rendering.camera import FlyingCamera
    from cad.core.rendering.preview import PreviewRenderer
    from cad.core.primitives import BoxModel
    from unittest.mock import patch

    initial_eye = np.array([0.0, -150.0, 50.0], dtype=np.float32)
    initial_target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    cam = FlyingCamera(eye=initial_eye.copy(), target=initial_target.copy())
    renderer = PreviewRenderer(width=800, height=600, camera=cam, use_opengl=False)
    renderer.gizmo.enabled = False

    # 1. Option is True by default
    assert renderer.orbit_selected_object is True

    # Create a box offset from the origin: position (40, 60, 10), height 20 -> centroid at (40, 60, 20)
    box = BoxModel(length=20.0, width=20.0, height=20.0, name="OffsetBox")
    box.position = np.array([40.0, 60.0, 10.0], dtype=np.float32)
    renderer._current_model = box

    # 2. Selecting the object sets camera.orbit_pivot (anchor) to the object's center WITHOUT centering camera.target
    renderer.select_by_object(box)
    expected_center = np.array([40.0, 60.0, 20.0], dtype=np.float32)
    assert np.allclose(renderer.get_selected_object_center(), expected_center, atol=1e-3)
    assert np.allclose(renderer.camera.orbit_pivot, expected_center, atol=1e-3)
    assert np.allclose(renderer.camera.anchor, expected_center, atol=1e-3)
    # Camera target and eye must NOT jump or re-center on selection!
    assert np.allclose(renderer.camera.target, initial_target, atol=1e-3)
    assert np.allclose(renderer.camera.eye, initial_eye, atol=1e-3)

    # 3. Look around with Right-Drag (look mode), then Orbit with Left-Drag (turntable mode)
    renderer.camera.look(delta_x=40.0, delta_y=-20.0)
    look_forward_after_right_drag = renderer.camera.forward.copy()
    dist_to_pivot_before_orbit = float(np.linalg.norm(renderer.camera.eye - expected_center))

    with patch("dearpygui.dearpygui.does_item_exist", return_value=True), \
         patch("dearpygui.dearpygui.get_item_pos", return_value=(0.0, 0.0)), \
         patch("dearpygui.dearpygui.get_item_rect_size", return_value=(800.0, 600.0)), \
         patch("dearpygui.dearpygui.is_key_down", return_value=False):

        # Start left drag
        with patch("dearpygui.dearpygui.get_mouse_pos", return_value=(400.0, 300.0)), \
             patch("dearpygui.dearpygui.is_mouse_button_down", side_effect=lambda btn: btn == 0):
            renderer.handle_mouse_input()

        # Continue left drag (Turntable Orbit around expected_center)
        with patch("dearpygui.dearpygui.get_mouse_pos", return_value=(430.0, 315.0)), \
             patch("dearpygui.dearpygui.is_mouse_button_down", side_effect=lambda btn: btn == 0):
            renderer.handle_mouse_input()

        # Distance from camera.eye to the selected object's center is preserved during orbit!
        dist_to_pivot_after_orbit = float(np.linalg.norm(renderer.camera.eye - expected_center))
        assert pytest.approx(dist_to_pivot_after_orbit, abs=1e-2) == dist_to_pivot_before_orbit
        # And camera.target is NOT snapped to expected_center
        assert not np.allclose(renderer.camera.target, expected_center, atol=1e-2)

        # Release mouse
        with patch("dearpygui.dearpygui.get_mouse_pos", return_value=(430.0, 315.0)), \
             patch("dearpygui.dearpygui.is_mouse_button_down", return_value=False):
            renderer.handle_mouse_input()

    # 4. Moving the selected object updates the orbit_pivot without snapping camera.target
    target_before_move = renderer.camera.target.copy()
    box.position = np.array([-30.0, 20.0, 0.0], dtype=np.float32)
    renderer.update_selected_object_info(rebuild_props=False)
    new_expected_center = np.array([-30.0, 20.0, 10.0], dtype=np.float32)
    assert np.allclose(renderer.camera.orbit_pivot, new_expected_center, atol=1e-3)
    assert np.allclose(renderer.camera.target, target_before_move, atol=1e-3)

    # 5. Disabling orbit_selected_object clears orbit_pivot so anchor falls back to camera.target
    renderer.set_orbit_selected_object(False)
    assert renderer.orbit_selected_object is False
    assert renderer.camera.orbit_pivot is None
    assert np.allclose(renderer.camera.anchor, renderer.camera.target, atol=1e-3)

    # 6. Re-enabling orbit_selected_object restores orbit_pivot to current selection's center
    renderer.set_orbit_selected_object(True)
    assert renderer.orbit_selected_object is True
    assert np.allclose(renderer.camera.orbit_pivot, new_expected_center, atol=1e-3)


def test_slice_axis_camera_forward_live_and_fixed():
    """Verify 'Camera Forward (Live)' updates clip normal on camera move and 'Camera Forward (Fixed)' locks it."""
    from cad.view import SceneViewerApp
    from cad.core.rendering.preview import PreviewRenderer
    from cad.core.rendering.camera import FlyingCamera
    from cad.core.primitives import BoxModel

    viewer = SceneViewerApp.__new__(SceneViewerApp)
    cam = FlyingCamera(eye=np.array([0.0, -100.0, 0.0], dtype=np.float32), target=np.array([0.0, 0.0, 0.0], dtype=np.float32))
    viewer.renderer = PreviewRenderer(width=400, height=300, camera=cam, use_opengl=False)
    box = BoxModel(30.0, 30.0, 30.0)
    viewer.get_model_safe = MagicMock(return_value=box)
    viewer.status_message = ""

    dpg_vals = {
        "chk_slice_enable": True,
        "chk_slice_flip": False,
        "chk_slice_cap": True,
        "combo_slice_axis": "Camera Forward (Live)",
        "slider_slice_pos": 0.0,
    }

    with patch("cad.view.dpg.does_item_exist", return_value=True), \
         patch("cad.view.dpg.get_value", side_effect=lambda tag: dpg_vals.get(tag, 0.0)), \
         patch("cad.view.dpg.set_value", side_effect=lambda tag, val: dpg_vals.__setitem__(tag, val)), \
         patch("cad.view.dpg.configure_item"):

        # 1. Camera Forward (Live): initial normal is collinear with camera.forward ([0, 1, 0])
        dpg_vals["slider_slice_pos"] = 7.5
        viewer._on_slice_axis_changed(app_data="Camera Forward (Live)")
        assert dpg_vals["slider_slice_pos"] == 7.5
        assert viewer.renderer.clip_plane_enabled is True
        assert viewer.renderer.clip_plane_live_camera is True
        assert viewer.renderer.clip_plane_fixed_camera is False
        n_initial = viewer.renderer.clip_plane[0].copy()
        # Collinear check: |dot(n, cam.forward)| == 1.0
        assert pytest.approx(abs(float(np.dot(n_initial, cam.forward))), abs=1e-4) == 1.0

        # Move/rotate camera -> Live normal MUST update automatically to stay collinear with new camera.forward
        cam.orbit(delta_x=60.0, delta_y=25.0)
        n_after_orbit = viewer.renderer.clip_plane[0].copy()
        assert not np.allclose(n_after_orbit, n_initial, atol=1e-2)
        assert pytest.approx(abs(float(np.dot(n_after_orbit, cam.forward))), abs=1e-4) == 1.0

        cam.look(delta_x=-30.0, delta_y=15.0)
        n_after_look = viewer.renderer.clip_plane[0].copy()
        assert pytest.approx(abs(float(np.dot(n_after_look, cam.forward))), abs=1e-4) == 1.0
        offset_before_mode_switch = viewer.renderer.clip_plane[1]

        # 2. Switch to Camera Forward (Fixed): normal and plane position are preserved at selection time
        dpg_vals["combo_slice_axis"] = "Camera Forward (Fixed)"
        viewer._on_slice_axis_changed(app_data="Camera Forward (Fixed)")
        assert dpg_vals["slider_slice_pos"] == 7.5
        assert pytest.approx(viewer.renderer.clip_plane[1], abs=1e-5) == offset_before_mode_switch
        assert viewer.renderer.clip_plane_enabled is True
        assert viewer.renderer.clip_plane_live_camera is False
        assert viewer.renderer.clip_plane_fixed_camera is True
        n_fixed = viewer.renderer.clip_plane[0].copy()
        assert pytest.approx(abs(float(np.dot(n_fixed, cam.forward))), abs=1e-4) == 1.0

        # Move/rotate camera -> Fixed normal MUST NOT change!
        cam.orbit(delta_x=80.0, delta_y=-35.0)
        cam.look(delta_x=45.0, delta_y=20.0)
        cam.fly(forward=1.0, right=0.5, up=0.0, dt=0.2)
        assert not np.allclose(abs(float(np.dot(n_fixed, cam.forward))), 1.0, atol=1e-2)
        np.testing.assert_allclose(viewer.renderer.clip_plane[0], n_fixed, atol=1e-6)

        # Moving slider in Fixed mode shifts plane offset along the locked normal without changing the normal direction
        dpg_vals["slider_slice_pos"] = 10.0
        viewer._on_slice_pos_changed()
        np.testing.assert_allclose(viewer.renderer.clip_plane[0], n_fixed, atol=1e-6)


def test_slice_whole_scene_when_no_object_selected():
    """Verify that when no object is selected, slicing clips the entire scene, and selecting an object clips only that object."""
    from cad.view import SceneViewerApp
    from cad.core.rendering.preview import PreviewRenderer
    from cad.core.rendering.camera import FlyingCamera
    from cad.core.primitives import BoxModel
    from cad.core.modeling.assembly import CADAssembly

    viewer = SceneViewerApp.__new__(SceneViewerApp)
    cam = FlyingCamera(eye=np.array([0.0, -150.0, 50.0], dtype=np.float32), target=np.array([0.0, 0.0, 10.0], dtype=np.float32))
    viewer.renderer = PreviewRenderer(width=400, height=300, camera=cam, use_opengl=False)

    part_a = BoxModel(20.0, 20.0, 40.0, name="PartA")
    part_a.position = np.array([-25.0, 0.0, 0.0], dtype=np.float32)
    part_b = BoxModel(20.0, 20.0, 40.0, name="PartB")
    part_b.position = np.array([25.0, 0.0, 0.0], dtype=np.float32)
    asm = CADAssembly(name="TwoPartScene")
    asm.add_part(part_a)
    asm.add_part(part_b)

    viewer.get_model_safe = MagicMock(return_value=asm)
    viewer._sync_scene_tree_selection = MagicMock()
    viewer.status_message = ""

    dpg_vals = {
        "chk_slice_enable": True,
        "chk_slice_flip": False,
        "chk_slice_cap": False,
        "combo_slice_axis": "Z (Horizontal / Layers)",
        "slider_slice_pos": -50.0,  # Well below the boxes (center z=20, offset=-50 -> z=-30) so all faces above z=-30 are clipped
    }

    with patch("cad.view.dpg.does_item_exist", return_value=True), \
         patch("cad.view.dpg.get_value", side_effect=lambda tag: dpg_vals.get(tag, 0.0)), \
         patch("cad.view.dpg.set_value"), \
         patch("cad.view.dpg.configure_item"), \
         patch("cad.view.dpg.hide_item"), \
         patch("dearpygui.dearpygui.does_item_exist", return_value=True), \
         patch("dearpygui.dearpygui.delete_item"), \
         patch("dearpygui.dearpygui.draw_line"), \
         patch("dearpygui.dearpygui.draw_triangle") as mock_draw_tri:

        # 1. No object selected -> target is the whole scene (asm), and ALL parts are clipped
        assert viewer.renderer.selected_object is None
        target, center, _ = viewer._get_slice_target_info()
        assert target is asm
        viewer._apply_slicing_plane(enabled=True)
        viewer.renderer.render_mesh(asm)
        assert mock_draw_tri.call_count == 0  # Whole scene clipped away

        # 2. Select PartA -> only PartA is clipped, PartB is still drawn
        mock_draw_tri.reset_mock()
        viewer.renderer.selected_object = part_a
        viewer._apply_slicing_plane(enabled=True)
        viewer.renderer.render_mesh(asm)
        assert mock_draw_tri.call_count > 0  # PartB triangles are still rendered

        # 3. Deselect -> back to slicing the whole scene
        mock_draw_tri.reset_mock()
        viewer.deselect_object()
        assert viewer.renderer.selected_object is None
        viewer.renderer.render_mesh(asm)
        assert mock_draw_tri.call_count == 0


def test_pick_custom_orbit_pivot_surface_bone_orbit_and_zoom():
    """Verify pointing on a 3D mesh surface or bone pins the camera's orbit/zoom pivot cleanly."""
    from cad.core.rendering.preview import PreviewRenderer
    from cad.core.rendering.camera import FlyingCamera
    from cad.core.primitives import BoxModel
    from cad.core.geometry import Bone, ObjectGroup

    cam = FlyingCamera(
        eye=np.array([0.0, -150.0, 30.0], dtype=np.float32),
        target=np.array([0.0, 0.0, 20.0], dtype=np.float32),
    )
    renderer = PreviewRenderer(camera=cam, width=800, height=600, use_opengl=False)

    # Box centered at (40, 0, 20) with extents 20x20x20 -> front face is at y=-10, x in [30, 50], z in [10, 30]
    box = BoxModel(20.0, 20.0, 20.0, name="TargetBox").translate(40.0, 0.0, 20.0)
    bone = Bone.from_points("PinBone", [-35.0, 0.0, 15.0], [-35.0, 0.0, 35.0], radius=2.5)
    scene = ObjectGroup(objects=[box, bone], name="PivotScene")
    renderer._current_model = scene

    cb_events = []
    renderer.on_pivot_changed = lambda pt: cb_events.append(None if pt is None else pt.copy())

    # 1. Pick pivot directly on box front surface at (45, -10, 25)
    surf_pt = np.array([45.0, -10.0, 25.0], dtype=np.float32)
    sc_surf, _, val_surf = cam.project_points(surf_pt.reshape(1, 3), 800, 600)
    assert bool(val_surf[0])

    picked = renderer.pick_orbit_pivot_at_screen(float(sc_surf[0][0]), float(sc_surf[0][1]))
    assert picked is not None
    np.testing.assert_allclose(picked, surf_pt, atol=1.0)
    np.testing.assert_allclose(renderer.custom_orbit_pivot, picked, atol=1e-4)
    np.testing.assert_allclose(cam.orbit_pivot, picked, atol=1e-4)
    assert len(cb_events) == 1

    # 2. Orbiting preserves constant distance to custom_orbit_pivot even when another object is selected/deselected!
    renderer.select_by_object(box)
    renderer.sync_camera_target_to_selection()
    np.testing.assert_allclose(cam.orbit_pivot, picked, atol=1e-4)

    dist_before = float(np.linalg.norm(cam.eye - picked))
    cam.orbit(60.0, 25.0)
    dist_after = float(np.linalg.norm(cam.eye - picked))
    assert dist_after == pytest.approx(dist_before, rel=1e-3)

    # 3. Zooming moves camera directly toward custom_orbit_pivot (preserving direction from pivot to eye)
    eye_dir_before = (cam.eye - picked) / np.linalg.norm(cam.eye - picked)
    cam.zoom(1.0)
    dist_zoomed = float(np.linalg.norm(cam.eye - picked))
    eye_dir_after = (cam.eye - picked) / np.linalg.norm(cam.eye - picked)
    assert dist_zoomed < dist_before
    np.testing.assert_allclose(eye_dir_after, eye_dir_before, atol=1e-4)

    # 4. Deselecting does NOT wipe out the user-pinned custom pivot
    renderer.deselect()
    np.testing.assert_allclose(renderer.custom_orbit_pivot, picked, atol=1e-4)
    np.testing.assert_allclose(cam.orbit_pivot, picked, atol=1e-4)

    # 5. Pick pivot on a Bone joint head snaps cleanly to bone.world_head
    sc_bone, _, val_bone = cam.project_points(bone.world_head.reshape(1, 3), 800, 600)
    assert bool(val_bone[0])
    picked_bone = renderer.pick_orbit_pivot_at_screen(float(sc_bone[0][0]), float(sc_bone[0][1]))
    assert picked_bone is not None
    np.testing.assert_allclose(picked_bone, bone.world_head, atol=1e-3)

    # 6. Visual marker renders cleanly via mocked dpg
    mock_dpg = MagicMock()
    mock_dpg.does_item_exist.return_value = True
    with patch("cad.core.rendering.preview.dpg", mock_dpg):
        renderer.draw_orbit_pivot_marker()
    assert mock_dpg.draw_circle.call_count >= 2
    assert mock_dpg.draw_line.call_count >= 4

    # 7. Clearing custom pivot restores automatic behavior
    renderer.clear_custom_orbit_pivot()
    assert renderer.custom_orbit_pivot is None
    assert cam.orbit_pivot is None
    assert cb_events[-1] is None


def test_scratchpad_eraser_removes_individual_strokes_and_renders_cursor():
    """Verify hit_test_stroke, remove_stroke, erase_at_screen_pos, and eraser hover/cursor rendering."""
    from cad.core.scratchpad import SceneScratchpad, DrawStroke
    from cad.core.rendering.camera import FlyingCamera

    cam = FlyingCamera(
        eye=np.array([0.0, -150.0, 20.0], dtype=np.float32),
        target=np.array([0.0, 0.0, 20.0], dtype=np.float32),
    )
    sp = SceneScratchpad()
    events = []
    sp.on_strokes_changed = lambda ev, payload: events.append((ev, payload))

    # Build 3 distinct 3D strokes spaced along X: left (-40), middle (0), right (+40)
    def _make_stroke(sid, x_coord):
        s = DrawStroke(stroke_id=sid)
        s.add_point((0.0, 0.0), np.array([x_coord, 0.0, 10.0], dtype=np.float32))
        s.add_point((0.0, 0.0), np.array([x_coord, 0.0, 30.0], dtype=np.float32))
        return s

    s1 = _make_stroke(1, -40.0)
    s2 = _make_stroke(2, 0.0)
    s3 = _make_stroke(3, 40.0)
    sp.strokes = [s1, s2, s3]

    # Project midpoint of middle stroke s2 (0, 0, 20)
    sc_mid, _, val = cam.project_points(np.array([[0.0, 0.0, 20.0]], dtype=np.float32), 800, 600)
    assert bool(val[0])
    mx, my = float(sc_mid[0][0]), float(sc_mid[0][1])

    # 1. Hit-test at s2 midpoint hits ONLY s2
    hit = sp.hit_test_stroke((mx, my), cam, 800, 600)
    assert hit is s2

    # Hit-test far away returns None
    assert sp.hit_test_stroke((10.0, 10.0), cam, 800, 600) is None

    # 2. Hover highlight + eraser cursor ring render cleanly via mocked dpg
    sp.set_eraser_mode(True)
    sp.hovered_stroke_id = s2.stroke_id
    sp.eraser_cursor_pos = (mx, my)
    mock_dpg = MagicMock()
    mock_dpg.does_item_exist.return_value = True
    with patch("cad.core.scratchpad.scratchpad.dpg", mock_dpg):
        sp.render(cam, 800, 600)
    # Hovered stroke draws extra highlight halo line + 2 circles for eraser brush ring
    assert mock_dpg.draw_line.call_count >= 7
    assert mock_dpg.draw_circle.call_count >= 8

    # 3. Erase middle stroke by screen pos -> only s2 removed; s1 and s3 preserved intact!
    erased = sp.erase_at_screen_pos((mx, my), cam, 800, 600)
    assert erased is s2
    assert sp.strokes == [s1, s3]
    assert sp.hovered_stroke_id is None
    assert events[-1][0] == "remove"
    assert events[-1][1]["stroke"] is s2
    assert events[-1][1]["index"] == 1

    # 4. Removing again at same empty screen pos returns None
    assert sp.erase_at_screen_pos((mx, my), cam, 800, 600) is None

    # 5. Remove by explicit stroke_id removes s3 without touching s1
    removed_s3 = sp.remove_stroke(3)
    assert removed_s3 is s3
    assert sp.strokes == [s1]

    # 6. Disabling eraser mode resets hover & cursor state
    sp.set_eraser_mode(False)
    assert sp.eraser_mode is False
    assert sp.eraser_cursor_pos is None
    assert sp.hovered_stroke_id is None


def test_drag_started_outside_viewport_ignored_when_entering_viewport():
    """Pressing a mouse button outside the viewport and dragging into it must not orbit, pan, fly, draw, or erase."""
    mock_dpg = create_dpg_mock()
    # Viewport sits at x in [380, 1180], y in [0, 600]
    mock_dpg["get_item_pos"].return_value = (380, 0)
    mock_dpg["get_item_rect_size"].return_value = (800, 600)

    with patch.multiple("dearpygui.dearpygui", **mock_dpg):
        renderer = PreviewRenderer(width=800, height=600, drawlist_tag="viewport_drawlist", use_opengl=False)
        renderer.camera = FlyingCamera(eye=(0.0, -100.0, 50.0), target=(0.0, 0.0, 0.0))

        # --- Left, Right, and Middle mouse buttons pressed outside viewport then dragged inside ---
        for btn in (0, 1, 2):
            eye_before = renderer.camera.eye.copy()
            target_before = renderer.camera.target.copy()

            # Press outside viewport (x=100 < 380)
            mock_dpg["get_mouse_pos"].return_value = (100, 300)
            mock_dpg["is_mouse_button_down"].side_effect = lambda b, cur=btn: b == cur
            renderer.handle_mouse_input()
            assert renderer.is_dragging is False

            # Drag into viewport and move around
            mock_dpg["get_mouse_pos"].return_value = (500, 300)
            renderer.handle_mouse_input()
            assert renderer.is_dragging is False

            mock_dpg["get_mouse_pos"].return_value = (600, 350)
            renderer.handle_mouse_input()
            assert renderer.is_dragging is False
            assert renderer.fly_mode is False
            assert np.allclose(renderer.camera.eye, eye_before)
            assert np.allclose(renderer.camera.target, target_before)

            # For right-click pressed outside, WASD flight must also be ignored
            if btn == 1:
                mock_dpg["is_key_down"].side_effect = lambda k: k == mock_dpg["mvKey_W"]
                renderer.handle_flight_input(0.1)
                assert renderer.fly_mode is False
                assert np.allclose(renderer.camera.eye, eye_before)
                mock_dpg["is_key_down"].side_effect = lambda k: False

            # Release inside viewport
            mock_dpg["is_mouse_button_down"].side_effect = lambda b: False
            renderer.handle_mouse_input()
            assert renderer.is_dragging is False

        # --- Ctrl + Left pressed outside viewport and dragged inside must not start scratchpad drawing ---
        mock_dpg["is_key_down"].side_effect = lambda k: k == mock_dpg["mvKey_LControl"]
        mock_dpg["get_mouse_pos"].return_value = (100, 300)
        mock_dpg["is_mouse_button_down"].side_effect = lambda b: b == 0
        renderer.handle_mouse_input()
        assert renderer.scratchpad.is_drawing is False

        mock_dpg["get_mouse_pos"].return_value = (550, 300)
        renderer.handle_mouse_input()
        assert renderer.scratchpad.is_drawing is False

        mock_dpg["is_mouse_button_down"].side_effect = lambda b: False
        mock_dpg["is_key_down"].side_effect = lambda k: False
        renderer.handle_mouse_input()

        # --- Eraser mode + Left pressed outside viewport and dragged inside must not start erasing ---
        renderer.scratchpad.set_eraser_mode(True)
        mock_dpg["get_mouse_pos"].return_value = (100, 300)
        mock_dpg["is_mouse_button_down"].side_effect = lambda b: b == 0
        renderer.handle_mouse_input()
        assert renderer.scratchpad.is_erasing is False

        mock_dpg["get_mouse_pos"].return_value = (550, 300)
        renderer.handle_mouse_input()
        assert renderer.scratchpad.is_erasing is False

        mock_dpg["is_mouse_button_down"].side_effect = lambda b: False
        renderer.handle_mouse_input()
        renderer.scratchpad.set_eraser_mode(False)

        # --- Sanity check: pressing INSIDE viewport still initiates drag and orbits normally ---
        eye_before = renderer.camera.eye.copy()
        mock_dpg["get_mouse_pos"].return_value = (500, 300)
        mock_dpg["is_mouse_button_down"].side_effect = lambda b: b == 0
        renderer.handle_mouse_input()
        assert renderer.is_dragging is True

        mock_dpg["get_mouse_pos"].return_value = (560, 330)
        renderer.handle_mouse_input()
        assert not np.allclose(renderer.camera.eye, eye_before)


def test_flying_camera_mode_blocks_gizmo_shortcuts():
    """WASD/QE/R/M/P shortcuts must not change gizmo or tool mode while in Flying Camera mode."""
    from cad.view import SceneViewerApp

    app = SceneViewerApp(start_bridge=False, use_opengl=False)
    app.renderer.set_tool_mode("scale")
    assert app.renderer.tool_mode == "scale"
    assert app.renderer.gizmo.mode == GizmoMode.SCALE

    mock_dpg = MagicMock()
    mock_dpg.is_key_down.return_value = False
    mock_dpg.get_focused_item.return_value = None
    mock_dpg.does_item_exist.return_value = False
    mock_dpg.mvMouseButton_Right = 1
    mock_dpg.is_mouse_button_down.return_value = False

    with patch("cad.viewer.window.input_handlers.dpg", mock_dpg):
        # 1. Active via renderer.fly_mode = True
        app.renderer.fly_mode = True
        app._on_key_w_pressed()
        app._on_key_e_pressed()
        app._on_key_q_pressed()
        app._on_key_r_pressed()
        app._on_key_m_pressed()
        app._on_key_p_pressed()
        assert app.renderer.tool_mode == "scale"
        assert app.renderer.gizmo.mode == GizmoMode.SCALE

        # 2. Active via right mouse button held (before mouse movement sets fly_mode)
        app.renderer.fly_mode = False
        mock_dpg.is_mouse_button_down.side_effect = lambda btn: btn == 1
        app._on_key_w_pressed()
        app._on_key_e_pressed()
        app._on_key_q_pressed()
        assert app.renderer.tool_mode == "scale"
        assert app.renderer.gizmo.mode == GizmoMode.SCALE

        # 3. Released -> shortcuts work normally again
        mock_dpg.is_mouse_button_down.side_effect = lambda btn: False
        app._on_key_w_pressed()
        assert app.renderer.tool_mode == "translate"
        assert app.renderer.gizmo.mode == GizmoMode.TRANSLATE

        app._on_key_e_pressed()
        assert app.renderer.tool_mode == "rotate"
        assert app.renderer.gizmo.mode == GizmoMode.ROTATE

        app._on_key_q_pressed()
        assert app.renderer.tool_mode == "select"
        assert app.renderer.gizmo.mode == GizmoMode.NONE





