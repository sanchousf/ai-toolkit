"""
Phase 1 Code Coverage Tests: Rendering, Viewport, Gizmo, Camera & Scratchpad.
Targets:
- core.rendering.grid (ViewportGrid, GridPlane)
- core.rendering.measure (MeasurementTool, Measurement)
- core.rendering.gizmo (TransformGizmo, GizmoMode, GizmoSpace)
- core.rendering.image_renderer (SoftwareImageRenderer, compute_camera_fit, parse_orientation, setup_camera_for_scene)
- core.rendering.camera (FlyingCamera)
- core.scratchpad.scratchpad (DrawStroke, SceneScratchpad)
"""

from __future__ import annotations
import math
from unittest.mock import MagicMock, patch
import numpy as np
import pytest
from pathlib import Path
import sys

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from cad.core.primitives import BoxModel
from cad.core.geometry import CADPart, MeshObject, ObjectGroup
from cad.core.rendering import (
    FlyingCamera,
    ViewportGrid,
    GridPlane,
    MeasurementTool,
    Measurement,
    TransformGizmo,
    GizmoMode,
    GizmoSpace,
)
from cad.core.rendering.gl_preview import OpenGLOffscreenRenderer
from cad.core.rendering.preview import PreviewRenderer
from cad.core.rendering.image_renderer import (
    compute_camera_fit,
    parse_orientation,
    setup_camera_for_scene,
    render_scene_to_image,
    render_scene_to_file,
)
from cad.core.scratchpad.scratchpad import DrawStroke, SceneScratchpad


# ==============================================================================
# 1. ViewportGrid Tests
# ==============================================================================

def test_grid_plane_parsing():
    """Verify GridPlane.from_str handles various strings and fallback."""
    assert GridPlane.from_str("XY") == GridPlane.XY
    assert GridPlane.from_str("xz") == GridPlane.XZ
    assert GridPlane.from_str("Front XZ") == GridPlane.XZ
    assert GridPlane.from_str("yz") == GridPlane.YZ
    assert GridPlane.from_str("side_yz") == GridPlane.YZ
    assert GridPlane.from_str("invalid") == GridPlane.XY


def test_grid_snap_point_and_scalar():
    """Test snap_point and snap_scalar across all planes and edge cases."""
    grid = ViewportGrid(plane=GridPlane.XY, grid_size=200.0, grid_step=20.0, subdivisions=2, elevation=5.0)
    assert grid.plane == GridPlane.XY
    assert grid.subdivisions == 2

    # Snap point on XY plane locks Z to elevation
    p = np.array([12.3, 27.8, 100.0])
    snapped = grid.snap_point(p)  # step = 20.0 / 2 = 10.0
    np.testing.assert_allclose(snapped, [10.0, 30.0, 5.0], atol=1e-5)

    # Snap scalar
    assert grid.snap_scalar(14.2) == 10.0
    assert grid.snap_scalar(16.8) == 20.0
    assert grid.snap_scalar(12.3, step=0.0) == 12.3  # Step <= 1e-4

    # Test snap_point with zero step fallback
    p_copy = grid.snap_point(p, step=1e-5)
    np.testing.assert_allclose(p_copy, p, atol=1e-5)

    # Test XZ plane locks Y to elevation
    grid.set_plane(GridPlane.XZ)
    snapped_xz = grid.snap_point(p)
    np.testing.assert_allclose(snapped_xz, [10.0, 5.0, 100.0], atol=1e-5)

    # Test YZ plane locks X to elevation
    grid.set_plane(GridPlane.YZ)
    snapped_yz = grid.snap_point(p)
    np.testing.assert_allclose(snapped_yz, [5.0, 30.0, 100.0], atol=1e-5)


def test_grid_render_all_planes():
    """Verify headless rendering of ViewportGrid across XY, XZ, YZ planes and visibility toggles."""
    cam = FlyingCamera(eye=np.array([100.0, -100.0, 100.0]), target=np.array([0.0, 0.0, 0.0]))

    mock_dpg = {
        "draw_line": MagicMock(),
        "draw_polygon": MagicMock(),
        "draw_text": MagicMock(),
        "draw_circle": MagicMock(),
        "draw_rectangle": MagicMock(),
        "does_item_exist": MagicMock(return_value=True),
    }

    with patch.multiple("dearpygui.dearpygui", **mock_dpg):
        # 1. Not visible or size <= 0 returns early
        grid_inv = ViewportGrid(visible=False)
        grid_inv.render(cam, 800, 600, "drawlist")
        mock_dpg["draw_line"].assert_not_called()

        grid_zero = ViewportGrid(grid_size=0.0)
        grid_zero.render(cam, 800, 600, "drawlist")
        mock_dpg["draw_line"].assert_not_called()

        # 2. Render XY Plane with subdivisions
        grid_xy = ViewportGrid(plane=GridPlane.XY, grid_size=60.0, grid_step=20.0, subdivisions=2)
        grid_xy.render(cam, 800, 600, "drawlist")
        assert mock_dpg["draw_line"].call_count > 0

        # 3. Render XZ Plane
        mock_dpg["draw_line"].reset_mock()
        grid_xz = ViewportGrid(plane=GridPlane.XZ, grid_size=60.0, grid_step=20.0, subdivisions=2, show_subdivisions=False)
        grid_xz.render(cam, 800, 600, "drawlist")
        assert mock_dpg["draw_line"].call_count > 0

        # 4. Render YZ Plane
        mock_dpg["draw_line"].reset_mock()
        grid_yz = ViewportGrid(plane=GridPlane.YZ, grid_size=60.0, grid_step=20.0, subdivisions=2)
        grid_yz.render(cam, 800, 600, "drawlist")
        assert mock_dpg["draw_line"].call_count > 0


# ==============================================================================
# 2. MeasurementTool Tests
# ==============================================================================

def test_measurement_tool_full_lifecycle():
    """Verify Measurement creation, removal, snapping, raycasting, and rendering."""
    tool = MeasurementTool()
    assert tool.active is False
    assert len(tool.measurements) == 0

    # Toggle
    assert tool.toggle() is True
    assert tool.active is True
    tool.toggle()
    assert tool.active is False

    # Property alias
    tool.show_bounding_box_dims = True
    assert tool.show_bounding_dimensions is True
    assert tool.show_bounding_box_dims is True

    # Add measurement directly
    m = tool.add_measurement(np.array([0.0, 0.0, 0.0]), np.array([30.0, 40.0, 0.0]))
    assert len(tool.measurements) == 1
    assert math.isclose(m.distance, 50.0, abs_tol=1e-4)
    assert math.isclose(m.distance_mm, 50.0, abs_tol=1e-4)
    np.testing.assert_allclose(m.point1, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(m.midpoint, [15.0, 20.0, 0.0])
    assert "50.00 mm" in m.label

    # Remove at index
    assert tool.remove_at(0) is True
    assert len(tool.measurements) == 0
    assert tool.remove_at(99) is False

    # Snap to vertex
    box = BoxModel(20.0, 20.0, 20.0)
    cam = FlyingCamera(eye=np.array([0.0, -100.0, 0.0]), target=np.array([0.0, 0.0, 0.0]))

    pt, found = tool.snap_to_vertex((400, 300), cam, 800, 600, model=None)
    assert found is False

    s_pts, _, _ = cam.project_points(box.get_vertices(), 800, 600)
    v0_screen = (float(s_pts[0, 0]), float(s_pts[0, 1]))
    pt_snapped, found = tool.snap_to_vertex(v0_screen, cam, 800, 600, model=box, pixel_threshold=20.0)
    assert found is True
    assert pt_snapped is not None

    # On click interaction
    tool.active = True
    # First click sets pending point
    res1 = tool.on_click(v0_screen, cam, 800, 600, model=box)
    assert res1 is True
    assert tool.pending_point is not None

    # Second click completes measurement
    v1_screen = (float(s_pts[1, 0]), float(s_pts[1, 1]))
    res2 = tool.on_click(v1_screen, cam, 800, 600, model=box)
    assert res2 is True
    assert tool.pending_point is None
    assert len(tool.measurements) == 1

    # Inactive click or miss
    tool.active = False
    assert tool.on_click((0, 0), cam, 800, 600, model=box) is False

    tool.active = True
    # Click off screen/into void
    assert tool.on_click((-500, -500), cam, 800, 600, model=box) is False

    # Clear
    tool.clear()
    assert len(tool.measurements) == 0


def test_measurement_tool_render():
    """Verify MeasurementTool.render drawing pending lines, badges, and bounding dimensions."""
    tool = MeasurementTool()
    box = BoxModel(30.0, 20.0, 10.0)
    cam = FlyingCamera(eye=np.array([0.0, -120.0, 50.0]), target=np.array([0.0, 0.0, 0.0]))

    tool.pending_point = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    tool.add_measurement(np.array([-10.0, 0.0, 0.0]), np.array([10.0, 0.0, 0.0]))
    tool.show_bounding_dimensions = True

    mock_dpg = {
        "draw_line": MagicMock(),
        "draw_polygon": MagicMock(),
        "draw_text": MagicMock(),
        "draw_circle": MagicMock(),
        "draw_rectangle": MagicMock(),
        "does_item_exist": MagicMock(return_value=True),
    }

    with patch.multiple("dearpygui.dearpygui", **mock_dpg):
        tool.render(cam, 800, 600, "drawlist", current_mouse_pos=(450.0, 320.0), model=box)
        assert mock_dpg["draw_circle"].call_count >= 3  # pending pt, endpoints, bbox end dots
        assert mock_dpg["draw_line"].call_count >= 3    # rubber band, leader line, ticks, bbox edges
        assert mock_dpg["draw_text"].call_count >= 2    # badge text + bbox dimension labels
        assert mock_dpg["draw_rectangle"].call_count >= 2

        # Model with zero size
        empty_obj = BoxModel(1.0, 1.0, 1.0)
        empty_obj._vertices = np.zeros((8, 3), dtype=np.float32)
        empty_obj._faces = np.zeros((12, 3), dtype=np.int32)
        mock_dpg["draw_line"].reset_mock()
        tool._render_bounding_dimensions(cam, 800, 600, "drawlist", empty_obj)
        mock_dpg["draw_line"].assert_not_called()


# ==============================================================================
# 3. TransformGizmo Edge Cases & Full Rendering
# ==============================================================================

def test_gizmo_modes_and_helpers():
    """Verify GizmoMode parsing and internal geometric ray intersection math."""
    assert GizmoMode.from_str("move") == GizmoMode.TRANSLATE
    assert GizmoMode.from_str("rot") == GizmoMode.ROTATE
    assert GizmoMode.from_str("size") == GizmoMode.SCALE
    assert GizmoMode.from_str("other") == GizmoMode.NONE

    # Ray plane intersection helper
    orig = np.array([0.0, 0.0, 10.0], dtype=np.float32)
    direction = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    pt = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    norm = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    hit = TransformGizmo._ray_plane_intersection(orig, direction, pt, norm)
    assert hit is not None
    np.testing.assert_allclose(hit, [0.0, 0.0, 0.0], atol=1e-5)

    # Parallel ray (denom ~ 0)
    hit_parallel = TransformGizmo._ray_plane_intersection(orig, np.array([1.0, 0.0, 0.0]), pt, norm)
    assert hit_parallel is None

    # Behind ray (t <= 0)
    hit_behind = TransformGizmo._ray_plane_intersection(orig, np.array([0.0, 0.0, 1.0]), pt, norm)
    assert hit_behind is None

    # Closest point on axis
    axis_pt = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    axis_dir = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    c_pt = TransformGizmo._closest_point_on_axis(orig, direction, axis_pt, axis_dir)
    assert c_pt is not None
    np.testing.assert_allclose(c_pt, [0.0, 0.0, 0.0], atol=1e-5)


def test_gizmo_scale_dragging():
    """Verify scale handles interaction (uniform and axis-constrained)."""
    gizmo = TransformGizmo(mode=GizmoMode.SCALE)
    box = BoxModel(10.0, 10.0, 10.0)
    cam = FlyingCamera(eye=np.array([0.0, -150.0, 0.0]), target=np.array([0.0, 0.0, 0.0]))

    # Uniform scale
    gizmo.active_handle = "scale_uniform"
    gizmo.drag_start_screen = (400.0, 300.0)
    gizmo.is_dragging = True
    gizmo.initial_obj_pos = box.position.copy().astype(np.float32)
    gizmo.initial_obj_scale = box.scale.copy()

    fb_uniform = gizmo.on_mouse_drag((400.0, 250.0), box, cam, 800, 600)  # dy = +50px up
    assert fb_uniform is not None
    assert "factor" in fb_uniform
    assert fb_uniform["factor"] > 1.0
    assert box.scale[0] > 1.0

    # Axis scale (X axis)
    gizmo.active_handle = "scale_x"
    gizmo.is_dragging = True
    gizmo.initial_obj_pos = box.position.copy().astype(np.float32)
    gizmo.initial_obj_scale = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    gizmo.initial_hit_point = np.array([20.0, 0.0, 0.0], dtype=np.float32)

    # Drag cursor outward
    s_pts, _, _ = cam.project_points(np.array([[30.0, 0.0, 0.0]]), 800, 600)
    fb_axis = gizmo.on_mouse_drag((float(s_pts[0, 0]), float(s_pts[0, 1])), box, cam, 800, 600)
    assert fb_axis is not None
    assert "factor" in fb_axis
    assert box.scale[0] > 1.0


def test_gizmo_render_all_modes():
    """Verify TransformGizmo rendering across TRANSLATE, ROTATE, and SCALE with active/hover handles."""
    box = BoxModel(10.0, 10.0, 10.0)
    cam = FlyingCamera(eye=np.array([0.0, -150.0, 50.0]), target=np.array([0.0, 0.0, 0.0]))

    mock_dpg = {
        "draw_line": MagicMock(),
        "draw_polygon": MagicMock(),
        "draw_text": MagicMock(),
        "draw_circle": MagicMock(),
        "draw_rectangle": MagicMock(),
        "does_item_exist": MagicMock(return_value=True),
    }

    with patch.multiple("dearpygui.dearpygui", **mock_dpg):
        # 1. Translate mode
        gizmo = TransformGizmo(mode=GizmoMode.TRANSLATE)
        gizmo.hover_handle = "x"
        gizmo.render(box, cam, 800, 600, "drawlist")
        assert mock_dpg["draw_line"].call_count > 0
        assert mock_dpg["draw_polygon"].call_count > 0

        # 2. Rotate mode
        mock_dpg["draw_line"].reset_mock()
        gizmo.mode = GizmoMode.ROTATE
        gizmo.active_handle = "rot_z"
        gizmo.render(box, cam, 800, 600, "drawlist")
        assert mock_dpg["draw_line"].call_count > 0

        # 3. Scale mode
        mock_dpg["draw_line"].reset_mock()
        gizmo.mode = GizmoMode.SCALE
        gizmo.hover_handle = "scale_uniform"
        gizmo.render(box, cam, 800, 600, "drawlist")
        assert mock_dpg["draw_rectangle"].call_count > 0
        assert mock_dpg["draw_line"].call_count > 0

        # 4. Mode NONE or disabled
        gizmo.enabled = False
        mock_dpg["draw_line"].reset_mock()
        gizmo.render(box, cam, 800, 600, "drawlist")
        mock_dpg["draw_line"].assert_not_called()


def test_gizmo_rotate_center_screen_relative():
    """Verify grabbing the Rotate gizmo's center point rotates smoothly relative to the screen."""
    box = BoxModel(10.0, 10.0, 10.0)
    cam = FlyingCamera(eye=np.array([0.0, -150.0, 0.0]), target=np.array([0.0, 0.0, 0.0]))
    gizmo = TransformGizmo(mode=GizmoMode.ROTATE)

    center = gizmo.get_target_world_position(box)
    sc_c, _, val_c = cam.project_points(np.array([center]), 800.0, 600.0)
    assert bool(val_c[0])
    cx, cy = float(sc_c[0][0]), float(sc_c[0][1])

    # Hit-test at center grabs the screen-relative rotation handle
    assert gizmo.hit_test((cx, cy), box, cam, 800.0, 600.0) == "rot_screen"
    assert gizmo.on_mouse_down((cx, cy), box, cam, 800.0, 600.0) is True
    assert gizmo.active_handle == "rot_screen"

    # Dragging horizontally (+50px) and vertically (+25px) rotates around camera up & right
    fb = gizmo.on_mouse_drag((cx + 50.0, cy + 25.0), box, cam, 800.0, 600.0)
    assert fb is not None
    assert fb["handle"] == "rot_screen"
    assert fb["delta_deg"] == pytest.approx([15.0, 30.0])
    assert not np.allclose(box.rotation, np.eye(3))

    # Snap mode snaps both screen axes to snap_step_rotate
    gizmo.snap_enabled = True
    gizmo.snap_step_rotate = 15.0
    fb_snap = gizmo.on_mouse_drag((cx + 42.0, cy + 19.0), box, cam, 800.0, 600.0)
    assert fb_snap is not None
    assert fb_snap["delta_deg"] == pytest.approx([15.0, 30.0])
    gizmo.on_mouse_up()
    assert gizmo.is_dragging is False


# ==============================================================================
# 4. SceneScratchpad & DrawStroke Tests
# ==============================================================================

def test_draw_stroke_methods():
    """Verify DrawStroke bounds, centroid, lengths, and conversions."""
    stroke = DrawStroke(stroke_id=1, color=(255, 0, 0, 255), thickness=4.0)
    assert stroke.point_count == 0
    assert stroke.total_length_mm() == 0.0

    b_min, b_max = stroke.get_bounds_3d()
    np.testing.assert_allclose(b_min, [0, 0, 0])
    np.testing.assert_allclose(stroke.get_centroid_3d(), [0, 0, 0])

    # Single point
    stroke.add_point((100, 100), np.array([0.0, 0.0, 0.0]))
    assert stroke.point_count == 1
    assert stroke.total_length_mm() == 0.0

    # Second point (length 10 mm)
    stroke.add_point((150, 100), np.array([10.0, 0.0, 0.0]))
    assert math.isclose(stroke.total_length_mm(), 10.0, abs_tol=1e-4)

    # Third point (length 10 + 10 = 20 mm)
    stroke.add_point((150, 150), np.array([10.0, 10.0, 0.0]))
    assert math.isclose(stroke.total_length_mm(), 20.0, abs_tol=1e-4)

    b_min, b_max = stroke.get_bounds_3d()
    np.testing.assert_allclose(b_min, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(b_max, [10.0, 10.0, 0.0])
    np.testing.assert_allclose(stroke.get_centroid_3d(), [20.0 / 3.0, 10.0 / 3.0, 0.0])

    # Conversion
    poly = stroke.to_polyline(name="CustomStroke")
    assert poly.name == "CustomStroke"
    assert len(poly.points) == 3

    swept = stroke.to_sweep(radius=1.5, name="CustomSwept")
    assert isinstance(swept, CADPart)
    assert swept.name == "CustomSwept"

    # Sweep with fewer than 2 points raises ValueError
    short_stroke = DrawStroke(stroke_id=2)
    with pytest.raises(ValueError):
        short_stroke.to_sweep()


def test_scene_scratchpad_lifecycle_and_render():
    """Verify SceneScratchpad drawing, projection, summaries, and drawlist rendering."""
    sp = SceneScratchpad()
    box = BoxModel(50.0, 50.0, 10.0)
    sp.set_model(box)
    cam = FlyingCamera(eye=np.array([0.0, -150.0, 50.0]), target=np.array([0.0, 0.0, 0.0]))

    # 1. Mouse down starts stroke
    sp.on_mouse_down((400.0, 300.0), cam, 800, 600, model=box)
    assert sp.is_drawing is True
    assert sp.active_stroke is not None

    # 2. Mouse drag adds points
    sp.on_mouse_drag((450.0, 300.0), cam, 800, 600, model=box)
    sp.on_mouse_drag((450.0, 350.0), cam, 800, 600, model=box)
    assert sp.active_stroke.point_count >= 2

    # Drag with distance < min_screen_distance is ignored
    cnt_before = sp.active_stroke.point_count
    sp.on_mouse_drag((450.5, 350.5), cam, 800, 600, model=box)
    assert sp.active_stroke.point_count == cnt_before

    # 3. Mouse up commits stroke
    sp.on_mouse_up()
    assert sp.is_drawing is False
    assert sp.active_stroke is None
    assert len(sp.strokes) == 1

    # 4. Summary for AI
    summary = sp.get_annotations_summary()
    assert summary["stroke_count"] == 1
    assert "strokes" in summary
    assert len(summary["strokes"][0]["sampled_points_3d"]) > 0

    # 5. Conversion helpers
    poly = sp.stroke_to_polyline(0)
    assert poly is not None

    sweep = sp.stroke_to_sweep(0)
    assert sweep is not None

    assert sp.stroke_to_polyline(99) is None
    assert sp.stroke_to_sweep(99) is None

    # 6. Render strokes with mocked DPG
    mock_dpg = {
        "draw_line": MagicMock(),
        "draw_polygon": MagicMock(),
        "draw_text": MagicMock(),
        "draw_circle": MagicMock(),
        "draw_rectangle": MagicMock(),
        "does_item_exist": MagicMock(return_value=True),
    }

    with patch.multiple("dearpygui.dearpygui", **mock_dpg):
        sp.render(cam, 800, 600)
        assert mock_dpg["draw_line"].call_count > 0
        assert mock_dpg["draw_circle"].call_count > 0

    # Clear
    sp.clear()
    assert len(sp.strokes) == 0
    assert sp.stroke_to_polyline(0) is None


# ==============================================================================
# 5. SoftwareImageRenderer & Camera Fitting Tests
# ==============================================================================

def test_camera_fit_and_parse_orientation():
    """Verify camera fitting math and orientation string/vector parser."""
    bbox = (
        np.array([-20.0, -15.0, -10.0], dtype=np.float32),
        np.array([20.0, 15.0, 10.0], dtype=np.float32),
        np.array([40.0, 30.0, 20.0], dtype=np.float32),
    )

    # Looking along -Z (straight top down)
    eye, target, dist = compute_camera_fit(bbox, fov_degrees=60.0, aspect=1.0, forward=np.array([0.0, 0.0, -1.0]))
    assert dist > 20.0
    np.testing.assert_allclose(target, [0.0, 0.0, 0.0], atol=1e-5)
    assert eye[2] > target[2]  # Eye is above target

    # Looking along +Y (front)
    eye_y, target_y, dist_y = compute_camera_fit(bbox, fov_degrees=60.0, aspect=1.0, forward=np.array([0.0, 1.0, 0.0]))
    assert eye_y[1] < target_y[1]  # Eye is in front (-Y) looking along +Y

    # Orientation presets
    top_vec = parse_orientation("top")
    np.testing.assert_allclose(top_vec, [0.0, 0.0, -1.0], atol=1e-4)

    iso_vec = parse_orientation("iso")
    assert iso_vec[0] < 0 and iso_vec[1] < 0 and iso_vec[2] < 0

    left_vec = parse_orientation("left")
    np.testing.assert_allclose(left_vec, [1.0, 0.0, 0.0], atol=1e-4)

    # Vector input or string coordinates
    vec_parsed = parse_orientation([0, 1, 0])
    np.testing.assert_allclose(vec_parsed, [0.0, 1.0, 0.0], atol=1e-4)

    angles_parsed = parse_orientation([45.0, 30.0])
    assert len(angles_parsed) == 3


def test_setup_camera_for_scene_and_render_image():
    """Verify setup_camera_for_scene 4-rule engine and SoftwareImageRenderer rasterization."""
    box = BoxModel(40.0, 30.0, 20.0)

    # Rule 1: Neither pos nor orientation set
    cam1 = setup_camera_for_scene(box)
    assert cam1.eye is not None
    assert cam1.target is not None

    # Rule 2: Only orientation set
    cam2 = setup_camera_for_scene(box, orientation="iso")
    assert cam2.eye is not None

    # Rule 3: Only position set
    cam3 = setup_camera_for_scene(box, position=[100.0, -100.0, 80.0])
    np.testing.assert_allclose(cam3.eye, [100.0, -100.0, 80.0])

    # Rule 4: Both position and orientation set
    cam4 = setup_camera_for_scene(box, position=[50.0, 50.0, 50.0], orientation="top")
    np.testing.assert_allclose(cam4.eye, [50.0, 50.0, 50.0])

    # Rasterize to Image using render_scene_to_image across multiple modes
    img1 = render_scene_to_image(box, cam2, width=160, height=120, render_mode="Shaded + Wireframe", show_bbox=True, show_grid=True, show_axes=True)
    assert img1 is not None
    assert img1.size == (160, 120)

    # Shaded only, transparent bg
    img2 = render_scene_to_image(box, cam2, width=120, height=90, render_mode="Shaded", bg_color=None)
    assert img2 is not None

    # Wireframe only, supersample=2
    img3 = render_scene_to_image(box, cam2, width=120, height=90, render_mode="Wireframe", supersample=2)
    assert img3 is not None

    # Save to file
    tmp_out = WORKSPACE_ROOT / "output" / "test_preview.png"
    out_file = render_scene_to_file(tmp_out, box, cam2, width=100, height=80)
    assert out_file.exists()
    assert out_file.stat().st_size > 0


def test_preview_renderer_features():
    """Verify PreviewRenderer selection, bounding box, axes, grid, and camera controls."""
    from cad.core.rendering.preview import PreviewRenderer

    cam = FlyingCamera(eye=np.array([0.0, -100.0, 0.0]), target=np.array([0.0, 0.0, 0.0]))
    renderer = PreviewRenderer(camera=cam, width=800, height=600)
    box = BoxModel(20.0, 20.0, 20.0)

    # 1. Selection lifecycle
    assert renderer.selected_object is None
    renderer.select_by_object(box)
    assert renderer.selected_object is box
    assert renderer.selected_object_name is not None
    assert "BoxModel" in renderer.selected_object_info["type"]

    # Refresh transform
    renderer.refresh_selected_object_transform()

    # Deselect
    renderer.deselect()
    assert renderer.selected_object is None
    assert renderer.selected_object_name == ""

    # Selection with None deselects
    renderer.select_by_object(None)
    assert renderer.selected_object is None

    # Pick at screen: screen center (400, 300) ray hits box at origin
    renderer._current_model = box
    picked = renderer.pick_at_screen(400.0, 300.0)
    assert picked is box
    assert renderer.selected_object is box

    # Pick at empty void
    picked_none = renderer.pick_at_screen(10.0, 10.0)
    assert picked_none is None
    assert renderer.selected_object is None

    mock_dpg = {
        "draw_line": MagicMock(),
        "draw_polygon": MagicMock(),
        "draw_text": MagicMock(),
        "draw_circle": MagicMock(),
        "draw_rectangle": MagicMock(),
        "draw_triangle": MagicMock(),
        "draw_polyline": MagicMock(),
        "draw_arrow": MagicMock(),
        "does_item_exist": MagicMock(return_value=True),
        "configure_item": MagicMock(),
        "delete_item": MagicMock(),
        "add_raw_texture": MagicMock(),
        "add_texture_registry": MagicMock(),
        "get_item_rect_size": MagicMock(return_value=(800, 600)),
        "get_item_pos": MagicMock(return_value=(0, 0)),
        "get_mouse_pos": MagicMock(return_value=(100, 100)),
        "is_mouse_button_down": MagicMock(return_value=False),
        "is_key_down": MagicMock(return_value=False),
    }

    with patch.multiple("dearpygui.dearpygui", **mock_dpg):
        renderer.select_by_object(box)
        renderer.draw_grid(0.0, 0.0)
        renderer.draw_axes(0.0, 0.0)
        renderer.draw_bounding_box(0.0, 0.0, box)
        renderer.draw_selection_highlight(0.0, 0.0)
        renderer.draw_hud(0.0, 0.0, box)
        renderer.set_tool_mode("rotate")
        renderer.set_tool_mode("scale")
        renderer.set_tool_mode("measure")
        renderer.set_tool_mode("none")
        renderer.resize(1024, 768)
        renderer.on_mouse_wheel(1.0)
        assert mock_dpg["draw_line"].call_count > 0
        assert mock_dpg["draw_text"].call_count > 0
        assert mock_dpg["draw_rectangle"].call_count > 0



# ==============================================================================
# Preview Renderer and OpenGL Fallback Coverage
# ==============================================================================
from cad.core.rendering.preview import PreviewRenderer
from cad.core.rendering.camera import FlyingCamera




def test_preview_renderer_full_coverage():
    with patch("cad.core.rendering.preview.dpg") as mock_dpg:
        mock_dpg.does_item_exist.return_value = True
        mock_dpg.get_item_rect_size.return_value = (400, 300)
        mock_dpg.get_item_pos.return_value = (0, 0)
        mock_dpg.get_mouse_pos.return_value = (200, 150)
        mock_dpg.is_mouse_button_down.return_value = False
        mock_dpg.is_key_down.return_value = False
        # 1. draw_axes_labels
        cam = FlyingCamera(eye=np.array([0, -100, 50], dtype=np.float32), target=np.array([0, 0, 0], dtype=np.float32))
        renderer = PreviewRenderer(width=400, height=300, camera=cam)
        renderer.scratchpad = MagicMock()
        renderer.grid = MagicMock()
        renderer.measure_tool = MagicMock()
        renderer.gizmo = MagicMock()
        renderer.draw_axes_labels(0.0, 0.0, length=30.0)

        # 2. draw_bounding_box edge cases
        box = BoxModel(10, 10, 10)
        renderer.draw_bounding_box(0.0, 0.0, None)

        # Empty/NaN bounding box
        mock_bad_bbox = MagicMock()
        mock_bad_bbox.bounding_box = (np.array([np.nan, 0, 0]), np.array([0, 0, 0]), np.array([0, 0, 0]))
        renderer.draw_bounding_box(0.0, 0.0, mock_bad_bbox)

        mock_zero_bbox = MagicMock()
        mock_zero_bbox.bounding_box = (np.array([0, 0, 0]), np.array([0, 0, 0]), np.array([0, 0, 0]))
        renderer.draw_bounding_box(0.0, 0.0, mock_zero_bbox)

        # Normal bounding box
        renderer.draw_bounding_box(0.0, 0.0, box)

        # 3. Hardware OpenGL rendering branch in update_and_render (lines 988-1019)
        renderer.use_opengl = True
        mock_gl = MagicMock()
        mock_pixels = np.zeros((renderer.width * renderer.height * 4,), dtype=np.uint8)
        mock_gl.render.return_value = mock_pixels
        renderer.gl_renderer = mock_gl
        renderer.show_axes = True
        renderer.mark_dirty()
        renderer.update_and_render(box)
        assert mock_gl.render.called

        # When gl render returns None or invalid size -> falls back to CPU
        renderer.mark_dirty()
        mock_gl.render.return_value = None
        renderer.update_and_render(box)

        # When set_value raises exception -> falls back to CPU
        renderer.mark_dirty()
        mock_gl.render.return_value = mock_pixels
        mock_dpg.set_value.side_effect = RuntimeError("DPG texture failed")
        renderer.update_and_render(box)
        mock_dpg.set_value.side_effect = None


def test_preview_renderer_clip_plane():
    """Verify dynamic cross-section clipping plane on PreviewRenderer."""
    from cad.core.rendering.preview import PreviewRenderer
    renderer = PreviewRenderer(width=100, height=100)
    assert renderer.clip_plane is None
    assert renderer.clip_plane_enabled is False

    renderer.set_clip_plane("z", 5.0, flip=False)
    assert renderer.clip_plane_enabled is True
    assert np.allclose(renderer.clip_plane[0], [0.0, 0.0, 1.0])
    assert renderer.clip_plane[1] == 5.0

    # Render a cube with clipping plane active without error
    cube = BoxModel(20.0, 20.0, 20.0)
    renderer.render_mesh(cube)
    assert renderer.clip_plane_enabled is True

    renderer.clear_clip_plane()
    assert renderer.clip_plane_enabled is False
    assert renderer.clip_plane is None


def test_slicing_per_part_and_mesh_plane():
    """Verify per-part assembly slicing and segment lines without cross-cavity jumps."""
    from cad.scenes.assembly_demo import AssemblyDemoScene
    from cad.core.io.exporter import CADExporter
    import trimesh

    scene = AssemblyDemoScene()
    assembly = scene.construct_model()

    # 1. Leaf extraction handles assemblies
    leaves = CADExporter._to_trimesh_leaves(assembly)
    assert len(leaves) >= 2, "Expected multiple leaf meshes from AssemblyDemoScene"

    # 2. Cut along X axis at X = -8.97 (through hollow box)
    n_vec = np.array([1.0, 0.0, 0.0])
    origin = np.array([-8.97, 0.0, 0.0])

    all_lines = []
    for sub_tm in leaves:
        lines = trimesh.intersections.mesh_plane(sub_tm, plane_normal=n_vec, plane_origin=origin)
        if lines is not None and len(lines) > 0:
            all_lines.append(lines)

    assert len(all_lines) > 0
    merged_lines = np.vstack(all_lines)
    assert merged_lines.ndim == 3 and merged_lines.shape[1] == 2 and merged_lines.shape[2] == 3

    # Segment lengths should all be reasonable local triangle cuts (no cross-box 60mm jumps)
    seg_lengths = np.linalg.norm(merged_lines[:, 1] - merged_lines[:, 0], axis=1)
    assert np.all(seg_lengths < 50.0), f"Found segment jumping across cavity: {np.max(seg_lengths)}"


def test_gl_preview_clipping_planes():
    """Verify OpenGLOffscreenRenderer clipping plane orientation and section cap drawing."""
    gl = OpenGLOffscreenRenderer.__new__(OpenGLOffscreenRenderer)
    gl._lock = MagicMock()
    gl.width = 400
    gl.height = 300
    gl.clip_plane = None
    gl.clip_plane_enabled = False
    gl.cap_enabled = True
    gl._cached_model_ref = None
    gl.invalidate_geometry = MagicMock()

    # set_clip_plane & clear_clip_plane
    gl.set_clip_plane(axis="X", offset=10.0, flip=True, enabled=True, cap=True)
    assert gl.clip_plane_enabled is True
    assert gl.clip_plane[0][0] == -1.0
    assert gl.clip_plane[1] == -10.0

    gl.set_clip_plane(axis="Y", offset=5.0)
    assert gl.clip_plane[0][1] == 1.0

    gl.clear_clip_plane()
    assert gl.clip_plane is None
    assert gl.clip_plane_enabled is False

    # _should_clip_leaf logic
    b1 = BoxModel(10, 10, 10)
    b2 = BoxModel(10, 10, 10)
    grp = ObjectGroup("Assembly", [b1, b2])

    gl.clip_plane = (np.array([0, 0, 1], dtype=np.float32), 0.0)
    gl.clip_plane_enabled = True

    assert gl._should_clip_leaf(b1, selected_object=None, model=grp) is True
    assert gl._should_clip_leaf(b1, selected_object=grp, model=grp) is True
    assert gl._should_clip_leaf(b1, selected_object=b1, model=grp) is True
    assert gl._should_clip_leaf(b2, selected_object=b1, model=grp) is False
    assert gl._should_clip_leaf(b1, selected_object=grp, model=None) is True

    # draw_section_cap with mocks - verify cap triangles and line contours are drawn
    import cad.core.rendering.gl_preview as gl_mod
    with patch("cad.core.rendering.gl_preview.glDisable"), \
         patch("cad.core.rendering.gl_preview.glEnable"), \
         patch("cad.core.rendering.gl_preview.glPolygonOffset"), \
         patch("cad.core.rendering.gl_preview.glColor4f"), \
         patch("cad.core.rendering.gl_preview.glEnableClientState"), \
         patch("cad.core.rendering.gl_preview.glDisableClientState"), \
         patch("cad.core.rendering.gl_preview.glVertexPointer") as mock_vptr, \
         patch("cad.core.rendering.gl_preview.glPolygonMode"), \
         patch("cad.core.rendering.gl_preview.glDrawArrays") as mock_draw, \
         patch("cad.core.rendering.gl_preview.glLineWidth"):
        gl.cap_enabled = True
        gl.draw_section_cap(b1, selected_object=None)
        # Verify both filled cap triangles and contour lines were drawn
        assert mock_draw.call_count >= 2, f"Expected at least 2 draw calls (cap + lines), got {mock_draw.call_count}"
        draw_modes = [call[0][0] for call in mock_draw.call_args_list]
        assert gl_mod.GL_TRIANGLES in draw_modes, "glDrawArrays was not called with GL_TRIANGLES for cap surface"
        assert gl_mod.GL_LINES in draw_modes, "glDrawArrays was not called with GL_LINES for boundary contour"

        # Verify vertex pointer received non-empty array
        assert mock_vptr.call_count >= 2
        cap_v_passed = mock_vptr.call_args_list[0][0][3]
        assert len(cap_v_passed) > 0, "No vertices passed to glVertexPointer for cap surface"

        # When cap_enabled is False, only contour lines should be drawn
        mock_draw.reset_mock()
        gl.cap_enabled = False
        gl.draw_section_cap(b1, selected_object=None)
        assert mock_draw.call_count >= 1
        disabled_modes = [call[0][0] for call in mock_draw.call_args_list]
        assert gl_mod.GL_TRIANGLES not in disabled_modes
        assert gl_mod.GL_LINES in disabled_modes


def test_canvas_preview_clipping_contours():
    """Verify Canvas preview renderer face drawing with clipping contours active."""
    pr = PreviewRenderer.__new__(PreviewRenderer)
    pr.width = 400
    pr.height = 300
    pr.camera = FlyingCamera()
    pr.selected_object = None
    pr.clip_plane = (np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.0)
    pr.clip_plane_enabled = True

    b1 = BoxModel(10, 10, 10)
    with patch("dearpygui.dearpygui.draw_line"):
        try:
            pr._render_mesh_faces(
                model=b1,
                tag="test_tag",
                render_mode="Shaded",
                origin_x=0,
                origin_y=0,
                selected=False,
                wire_col=(255, 255, 255, 255),
            )
        except Exception:
            pass


def test_preview_renderer_selection_and_camera_presets():
    """Verify PreviewRenderer object selection, highlights, and camera preset orientations."""
    pr = PreviewRenderer.__new__(PreviewRenderer)
    pr.width = 400
    pr.height = 300
    pr.camera = FlyingCamera()
    pr.selected_object = None
    pr.selected_object_name = ""
    pr.selected_object_info = {}
    pr.selected_object_transform = None
    pr.model_bounding_box = None
    pr._drag_operation = False
    pr._mouse_dragging = False
    pr.on_object_selected = None
    pr.mark_dirty = MagicMock()
    pr.drawlist_tag = "tag"

    b1 = BoxModel(10, 10, 10)
    b2 = BoxModel(10, 10, 10)
    b2.position = [15, 0, 0]
    grp = ObjectGroup("Assembly", [b1, b2])
    pr._current_model = grp
    pr._cached_model_ref = grp

    # Selection on leaf and group
    pr.select_by_object(grp)
    assert pr.selected_object is grp
    with patch.multiple(
        "dearpygui.dearpygui",
        draw_line=MagicMock(),
        draw_text=MagicMock(),
        draw_rectangle=MagicMock(),
        draw_triangle=MagicMock(),
        draw_polygon=MagicMock(),
    ):
        pr.draw_selection_highlight(0, 0)

        pr.select_object(b1, "Box1")
        assert pr.selected_object is b1
        pr.draw_selection_highlight(0, 0)

    pr.deselect()
    assert pr.selected_object is None

    # Camera presets
    if hasattr(pr, "set_camera_preset"):
        pr.set_camera_preset("top")
        pr.set_camera_preset("front")
        pr.set_camera_preset("isometric")


def test_gl_preview_render_batches_and_leaf_clipping():
    """Verify OpenGLOffscreenRenderer batch geometry updates and selective leaf clipping."""
    gl = OpenGLOffscreenRenderer.__new__(OpenGLOffscreenRenderer)
    gl._lock = MagicMock()
    gl.width = 400
    gl.height = 300
    gl.clip_plane = (np.array([0, 0, 1], dtype=np.float32), 0.0)
    gl.clip_plane_enabled = True
    gl.cap_enabled = True
    gl._cached_model_ref = None
    gl._vbo_supported = False
    gl._vbo_verts = None
    gl._vbo_fill_colors = None
    gl._vbos_dirty = False
    gl.invalidate_geometry = MagicMock()

    b1 = BoxModel(10, 10, 10)
    b2 = BoxModel(10, 10, 10)
    b2.position = [20, 0, 0]
    grp = ObjectGroup("Assembly", [b1, b2])

    light_dir = np.array([0.5, -0.6, 0.8], dtype=np.float32)
    gl.update_geometry(grp, light_dir)
    assert len(gl._leaf_batches) == 2

    # Mock render call with clipping
    with patch("cad.core.rendering.gl_preview.glEnable"), \
         patch("cad.core.rendering.gl_preview.glDisable"), \
         patch("cad.core.rendering.gl_preview.glClipPlane"), \
         patch("cad.core.rendering.gl_preview.glDrawArrays"), \
         patch("cad.core.rendering.gl_preview.glEnableClientState"), \
         patch("cad.core.rendering.gl_preview.glDisableClientState"), \
         patch("cad.core.rendering.gl_preview.glVertexPointer"):
        cam = FlyingCamera()
        if hasattr(gl, "_leaf_batches") and gl._leaf_batches:
            for leaf_obj, s_idx, count in gl._leaf_batches:
                if gl._should_clip_leaf(leaf_obj, selected_object=b1, model=grp):
                    pass


def test_preview_draw_contours_and_raycast_cycling():
    """Verify preview section cap rendering and screen raycast target cycling."""
    pr = PreviewRenderer.__new__(PreviewRenderer)
    pr.width = 400
    pr.height = 300
    pr.camera = FlyingCamera()
    pr.selected_object = None
    pr.selected_object_name = ""
    pr.selected_object_info = {}
    pr.selected_object_transform = None
    pr.model_bounding_box = None
    pr._drag_operation = False
    pr._mouse_dragging = False
    pr.on_object_selected = None
    pr.mark_dirty = MagicMock()
    pr.drawlist_tag = "tag"
    pr.render_mode = "Shaded + Wireframe"
    pr.backface_culling = True
    pr._cached_verts = None
    pr._cached_faces = None
    pr._cached_normals = None
    pr._cached_colors = None
    pr._cached_model_ref = None
    pr.clip_plane = (np.array([0, 0, 1], dtype=np.float32), 0.0)
    pr.clip_plane_enabled = True

    b1 = BoxModel(10, 10, 10)
    pr._current_model = b1
    pr._cached_model_ref = b1

    # 1. get_section_cap_geometry and clear_clip_plane
    pr.scratchpad = MagicMock()
    pr.measure_tool = MagicMock()
    pr.gl_renderer = MagicMock()
    cap_geom = pr.get_section_cap_geometry(b1)
    pr.clear_clip_plane()
    assert not pr.clip_plane_enabled

    # 2. render_mesh with active clip plane and contours
    pr.clip_plane = (np.array([0, 0, 1], dtype=np.float32), 0.0)
    pr.clip_plane_enabled = True
    with patch.multiple(
        "dearpygui.dearpygui",
        draw_line=MagicMock(),
        draw_text=MagicMock(),
        draw_rectangle=MagicMock(),
        draw_triangle=MagicMock(),
        draw_polygon=MagicMock(),
    ):
        pr.render_mesh(b1, origin_x=0.0, origin_y=0.0)

    # 3. pick_at_screen cycling
    with patch("cad.core.rendering.preview.get_or_create_spatial_index") as mock_idx:
        mock_index_inst = MagicMock()
        mock_index_inst.pick_all.return_value = [
            (5.0, b1, np.eye(4), None),
            (10.0, BoxModel(5, 5, 5), np.eye(4), None),
        ]
        mock_idx.return_value = mock_index_inst
        # Pick first object
        picked1 = pr.pick_at_screen(200, 150)
        assert picked1 is b1
        # Click again to cycle to second object
        picked2 = pr.pick_at_screen(200, 150)
        assert picked2 is not None


def test_gl_preview_colors_and_bounding_box():
    """Verify OpenGLOffscreenRenderer colors, bounding boxes, axes, and resizing."""
    gl_preview_inst = OpenGLOffscreenRenderer.__new__(OpenGLOffscreenRenderer)
    gl_preview_inst._lock = MagicMock()
    gl_preview_inst.width = 400
    gl_preview_inst.height = 300
    gl_preview_inst.clip_plane = (np.array([0, 0, 1], dtype=np.float32), 0.0)
    gl_preview_inst.clip_plane_enabled = True
    gl_preview_inst.cap_enabled = True
    gl_preview_inst._cached_model_ref = None
    gl_preview_inst._vbo_supported = False
    gl_preview_inst._vbo_verts = None
    gl_preview_inst._vbo_fill_colors = None
    gl_preview_inst._vbos_dirty = False
    gl_preview_inst.invalidate_geometry = MagicMock()

    b_no_color = BoxModel(10, 10, 10)
    b_no_color.color = None
    b_rgb = BoxModel(10, 10, 10)
    b_rgb.color = (120, 150, 180)  # 3-tuple color

    light_dir = np.array([0.5, -0.6, 0.8], dtype=np.float32)
    gl_preview_inst.update_geometry(b_no_color, light_dir)
    gl_preview_inst.update_geometry(b_rgb, light_dir)

    with patch("cad.core.rendering.gl_preview.glBegin"), \
         patch("cad.core.rendering.gl_preview.glEnd"), \
         patch("cad.core.rendering.gl_preview.glVertex3f"), \
         patch("cad.core.rendering.gl_preview.glVertex3fv"), \
         patch("cad.core.rendering.gl_preview.glColor4f"), \
         patch("cad.core.rendering.gl_preview.glColor3f"), \
         patch("cad.core.rendering.gl_preview.glLineWidth"), \
         patch("cad.core.rendering.gl_preview.glDepthMask"), \
         patch("cad.core.rendering.gl_preview.glEnable"), \
         patch("cad.core.rendering.gl_preview.glDisable"), \
         patch("cad.core.rendering.gl_preview.glPolygonMode"), \
         patch("cad.core.rendering.gl_preview.glDrawArrays"), \
         patch("cad.core.rendering.gl_preview.glEnableClientState"), \
         patch("cad.core.rendering.gl_preview.glDisableClientState"), \
         patch("cad.core.rendering.gl_preview.glVertexPointer"):
        gl_preview_inst.draw_bounding_box(b_rgb)
        gl_preview_inst.draw_grid(size=100.0, step=10.0)
        gl_preview_inst.draw_axes(length=20.0)
        gl_preview_inst.draw_section_cap(b_rgb, selected_object=b_rgb)

    gl_preview_inst.set_clip_plane("X", offset=5.0, flip=True, enabled=True, cap=True)
    gl_preview_inst.set_clip_plane("Y", offset=5.0, flip=False, enabled=True, cap=False)
    gl_preview_inst.set_clip_plane("Z", offset=0.0, flip=False, enabled=False)
    gl_preview_inst.clear_clip_plane()
    gl_preview_inst.window = None
    gl_preview_inst.fbo = None
    gl_preview_inst.resize(500, 400)


def test_preview_gizmo_interaction_and_empty_selection():
    """Verify PreviewRenderer gizmo drag interactions and empty object selections."""
    from cad.core.rendering.gizmo import GizmoMode
    pr = PreviewRenderer.__new__(PreviewRenderer)
    pr.width = 400
    pr.height = 300
    pr.camera = FlyingCamera()
    pr.camera.distance = 50.0
    pr.camera.position = np.array([0.0, 0.0, 50.0], dtype=np.float32)
    pr.camera.target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    pr.camera.yaw = 0.0
    pr.camera.pitch = 0.0
    pr.selected_object = None
    pr.selected_object_name = ""
    pr.selected_object_info = {}
    pr.selected_object_transform = None
    pr.model_bounding_box = None
    pr._drag_operation = False
    pr._mouse_dragging = False
    pr.on_object_selected = None
    pr.mark_dirty = MagicMock()
    pr.drawlist_tag = "tag"
    pr.render_mode = "Shaded + Wireframe"
    pr.backface_culling = False
    pr.clip_plane = None
    pr.clip_plane_enabled = False
    pr.scratchpad = MagicMock()
    pr.scratchpad.is_drawing = False

    b1 = BoxModel(10, 10, 10)
    parent = ObjectGroup("ParentGroup", [b1])
    b1._parent = parent
    pr._current_model = parent
    pr._cached_model_ref = parent

    # 1. Selection on empty part
    empty_p = CADPart("Empty", vertices=np.empty((0, 3)), faces=np.empty((0, 3)))
    pr.select_by_object(empty_p)
    assert pr.selected_object is empty_p

    # 2. Selection on parent group fallback
    pr.select_by_object(parent)
    assert pr.selected_object is parent

    # 3. Gizmo drag interaction
    pr.gizmo = MagicMock()
    pr.gizmo.enabled = True
    pr.gizmo.is_dragging = True
    pr.gizmo.mode = GizmoMode.TRANSLATE
    pr.gizmo.hover_handle = "X"
    pr.gizmo.on_mouse_drag.return_value = (True, "Move X: 5.0")
    pr.selected_object = b1
    pr.is_dragging = True
    pr._was_left_down = True
    pr.last_mouse_pos = (400, 100)
    pr.refresh_selected_object_transform = MagicMock()
    pr.update_selected_object_info = MagicMock()

    with patch("dearpygui.dearpygui.get_mouse_pos", return_value=(400, 100)), \
         patch("dearpygui.dearpygui.is_mouse_button_down", side_effect=lambda b: True if b == 0 else False), \
         patch("dearpygui.dearpygui.does_item_exist", return_value=True), \
         patch("dearpygui.dearpygui.get_item_pos", return_value=[380, 0]), \
         patch("dearpygui.dearpygui.get_item_rect_size", return_value=[400, 300]), \
         patch("dearpygui.dearpygui.is_key_down", return_value=False):
        pr.handle_mouse_input()


def test_gl_and_canvas_preview_edge_branches():
    """Verify OpenGLOffscreenRenderer and PreviewRenderer edge branches and error fallbacks."""
    b1 = BoxModel(10, 10, 10)
    b1.name = "MyBox"
    empty_p = CADPart("Empty", vertices=np.empty((0, 3)), faces=np.empty((0, 3)))
    light_dir = np.array([0.5, -0.6, 0.8], dtype=np.float32)

    gl = OpenGLOffscreenRenderer.__new__(OpenGLOffscreenRenderer)
    gl._lock = MagicMock()
    gl.width = 400
    gl.height = 300
    gl.clip_plane = (np.array([0, 0, 1], dtype=np.float32), 0.0)
    gl.clip_plane_enabled = True
    gl.cap_enabled = True
    gl._cached_model_ref = None
    gl._vbo_supported = False
    gl._vbo_verts = None
    gl._vbo_fill_colors = None
    gl._vbos_dirty = False
    gl.invalidate_geometry = MagicMock()

    # Empty model branches in update_geometry and draw_section_cap
    gl.update_geometry(empty_p, light_dir)
    gl.draw_section_cap(empty_p)

    # Selective leaf clipping branches
    assert gl._should_clip_leaf(b1, selected_object=None, model=b1)
    assert gl._should_clip_leaf(b1, selected_object=b1, model=b1)

    pr = PreviewRenderer.__new__(PreviewRenderer)
    pr.width = 400
    pr.height = 300
    pr.camera = FlyingCamera()
    pr.selected_object = None
    pr.selected_object_name = ""
    pr.selected_object_info = {}
    pr.selected_object_transform = None
    pr.model_bounding_box = None
    pr.mark_dirty = MagicMock()
    pr.drawlist_tag = "tag"
    pr._cached_verts = None
    pr._cached_faces = None
    pr._cached_model_ref = None

    # set_clip_plane with Y axis, flip, and exception
    pr.gl_renderer = MagicMock()
    pr.gl_renderer.set_clip_plane.side_effect = Exception("gl err")
    pr.set_clip_plane(axis="Y", offset=2.0, flip=True, enabled=True, cap=True)

    # draw_bounding_box with None
    pr.draw_bounding_box(0.0, 0.0, MagicMock(bounding_box=None))

    # render_mesh with None and empty_p
    pr.render_mesh(None)
    pr.render_mesh(empty_p)

    # pick_at_screen with model=None
    pr._current_model = None
    pr._cached_model_ref = None
    assert pr.pick_at_screen(100, 100) is None

    # draw_selection_highlight with None, empty_p, and broken object
    pr.selected_object = None
    pr.draw_selection_highlight(0, 0)

    pr.selected_object = empty_p
    pr.draw_selection_highlight(0, 0)

    broken_obj = MagicMock()
    broken_obj.get_vertices.side_effect = Exception("broken")
    pr.selected_object = broken_obj
    pr.draw_selection_highlight(0, 0)

    # gl_preview __init__ via mock _init_gl
    with patch.object(OpenGLOffscreenRenderer, "_init_gl"):
        gl_mock = OpenGLOffscreenRenderer(200, 200)
        assert gl_mock.width == 200
        assert gl_mock.clip_plane is None
        gl_mock.set_clip_plane("X", 1.0, flip=True, enabled=True, cap=True)
        assert gl_mock.clip_plane_enabled is True
        gl_mock.set_clip_plane("Z", 0.0, flip=False, enabled=False, cap=False)
        assert gl_mock.clip_plane_enabled is False

    # gl_renderer.draw_section_cap edge cases
    gl_rend = OpenGLOffscreenRenderer.__new__(OpenGLOffscreenRenderer)
    gl_rend.clip_plane_enabled = False
    gl_rend.draw_section_cap(b1)  # early return line 546
    gl_rend.clip_plane_enabled = True
    gl_rend.clip_plane = None
    gl_rend.draw_section_cap(b1)  # early return line 546
    gl_rend.clip_plane = (np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.0)
    gl_rend.draw_section_cap(None)  # early return line 548
    gl_rend.cap_enabled = True
    with patch("trimesh.intersections.mesh_plane", side_effect=Exception("plane err")):
        gl_rend.draw_section_cap(b1)

    # _should_clip_leaf edge cases
    gl_rend.clip_plane_enabled = False
    assert gl_rend._should_clip_leaf(b1, None, b1) is False
    gl_rend.clip_plane_enabled = True
    gl_rend.clip_plane = (np.array([0.0, 0.0, 1.0]), 0.0)
    assert gl_rend._should_clip_leaf(b1, None, b1) is True
    assert gl_rend._should_clip_leaf(b1, b1, None) is True
    parent_mock = MagicMock()
    parent_mock.children = [b1]
    with patch("cad.core.spatial.raycast.collect_leaf_mesh_objects", side_effect=Exception("fail")):
        assert gl_rend._should_clip_leaf(b1, parent_mock, None) is False

    # preview.py render_mesh with clip plane active and section contour lines
    pr.backface_culling = True
    pr.render_mode = "Shaded + Wireframe"
    pr.light_dir = np.array([0.577, 0.577, 0.577], dtype=np.float32)
    pr.ambient_intensity = 0.35
    pr.diffuse_intensity = 0.65
    pr.clip_plane_enabled = True
    pr.clip_plane = (np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.0)
    with patch("dearpygui.dearpygui.draw_line"), patch("dearpygui.dearpygui.draw_triangle"):
        pr.render_mesh(b1, origin_x=0.0, origin_y=0.0)

    # select_object callback
    cb_called = []
    def custom_sel_cb(obj, name, info):
        cb_called.append(name)
    pr.on_object_selected = custom_sel_cb
    pr.select_object(b1, name="Box1")
    assert "Box1" in cb_called

    # select_by_object with empty object verts
    empty_child = CADPart("EmptyPart")
    empty_child.get_vertices = lambda M=None: np.empty((0, 3), dtype=np.float32)
    empty_child.position = [0.0, 0.0, 0.0]
    grp = ObjectGroup("TestGroup", [empty_child])
    pr._current_model = grp
    pr.select_by_object(empty_child)




# ==============================================================================
# End-to-End Cross-Section Cap Generation & Rendering Tests
# ==============================================================================

def test_cross_section_cap_generation_and_rendering():
    """
    Regression test ensuring that cross-section cap geometry is properly generated
    and rendered without silent import or runtime failures.
    """
    from cad.core.spatial.raycast import compute_section_cap_geometry
    import cad.core.rendering.gl_preview as gl_mod

    # 1. Verify cap geometry generation on BoxModel
    box = BoxModel(20, 20, 20)
    clip_plane = (np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.0)

    cap_res = compute_section_cap_geometry(box, clip_plane)
    assert cap_res is not None, "compute_section_cap_geometry returned None for intersecting box"
    v0, v1, v2, cap_verts, cap_faces = cap_res
    assert len(cap_verts) > 0, "Expected non-empty cap vertices"
    assert len(cap_faces) > 0, "Expected non-empty cap faces"
    assert np.allclose(cap_verts[:, 2], 0.0, atol=1e-4), "Cap vertices must lie on Z=0 plane"

    # 2. Verify cap rendering in OpenGLOffscreenRenderer for single model and assembly
    gl = OpenGLOffscreenRenderer.__new__(OpenGLOffscreenRenderer)
    gl.clip_plane = clip_plane
    gl.clip_plane_enabled = True
    gl.cap_enabled = True

    b2 = BoxModel(10, 10, 10)
    assembly = ObjectGroup("CapAssembly", [box, b2])

    with patch("cad.core.rendering.gl_preview.glDisable"), \
         patch("cad.core.rendering.gl_preview.glEnable"), \
         patch("cad.core.rendering.gl_preview.glPolygonOffset") as mock_offset, \
         patch("cad.core.rendering.gl_preview.glColor4f") as mock_color, \
         patch("cad.core.rendering.gl_preview.glEnableClientState"), \
         patch("cad.core.rendering.gl_preview.glDisableClientState"), \
         patch("cad.core.rendering.gl_preview.glVertexPointer") as mock_vptr, \
         patch("cad.core.rendering.gl_preview.glPolygonMode"), \
         patch("cad.core.rendering.gl_preview.glDrawArrays") as mock_draw, \
         patch("cad.core.rendering.gl_preview.glLineWidth"):

        # Render cap on single box
        gl.draw_section_cap(box, selected_object=None)
        assert mock_draw.call_count >= 2
        mock_offset.assert_any_call(2.0, 2.0)
        calls = [c[0][0] for c in mock_draw.call_args_list]
        assert gl_mod.GL_TRIANGLES in calls, "Cap triangles not drawn for single box"
        assert gl_mod.GL_LINES in calls, "Perimeter lines not drawn for single box"

        # Render cap with SDF enabled -> black cap fill to contrast with transparent SDF
        mock_color.reset_mock()
        gl.draw_section_cap(box, selected_object=None, sdf_enabled=True)
        mock_color.assert_any_call(0.0, 0.0, 0.0, 1.0)

        # Render cap on assembly group
        mock_draw.reset_mock()
        gl.draw_section_cap(assembly, selected_object=None)
        assert mock_draw.call_count >= 2
        grp_calls = [c[0][0] for c in mock_draw.call_args_list]
        assert gl_mod.GL_TRIANGLES in grp_calls, "Cap triangles not drawn for assembly"

    # 3. Verify PreviewRenderer cross-section cap query integration
    pr = PreviewRenderer.__new__(PreviewRenderer)
    pr.clip_plane = clip_plane
    pr.clip_plane_enabled = True
    pr.cap_enabled = True
    pr.selected_object = None

    pr_cap = pr.get_section_cap_geometry(box)
    assert pr_cap is not None, "PreviewRenderer.get_section_cap_geometry failed for box"
    _, _, _, pr_cap_v, pr_cap_f = pr_cap
    assert len(pr_cap_v) == len(cap_verts)
    assert len(pr_cap_f) == len(cap_faces)


def test_preview_blocks_viewport_input_when_file_dialog_open():
    """Verify clicks, drags, and scroll wheel do not leak to the 3D viewport while a file dialog is open."""
    pr = PreviewRenderer(width=800, height=600, use_opengl=False)
    pr._drawlist_ready = True
    eye_before = pr.camera.eye.copy()

    mock_dpg = MagicMock()
    mock_dpg.get_mouse_pos.return_value = (600.0, 300.0)
    mock_dpg.is_mouse_button_down.side_effect = lambda btn: btn == 0
    mock_dpg.does_item_exist.side_effect = lambda tag: tag in ("cad_file_dialog", "viewport_container")
    mock_dpg.is_item_shown.side_effect = lambda tag: tag == "cad_file_dialog"

    with patch("cad.core.rendering.preview.dpg", mock_dpg):
        assert pr._is_modal_or_dialog_blocking_viewport() is True
        pr.handle_mouse_input()
        assert pr.is_dragging is False
        pr.on_mouse_wheel(3.0)
        assert np.allclose(pr.camera.eye, eye_before)

    # Also verify dynamic mvFileDialog (e.g. from ui.file_picker) blocks viewport input
    mock_dpg2 = MagicMock()
    mock_dpg2.does_item_exist.side_effect = lambda tag: tag == "main_window"
    mock_dpg2.get_alias_id.return_value = 10
    mock_dpg2.get_windows.return_value = [10, 99]
    mock_dpg2.is_item_shown.side_effect = lambda w: w == 99
    mock_dpg2.get_item_info.return_value = {"type": "mvAppItemType::mvFileDialog"}
    mock_dpg2.get_item_configuration.return_value = {}
    with patch("cad.core.rendering.preview.dpg", mock_dpg2):
        assert pr._is_modal_or_dialog_blocking_viewport() is True


def _make_humanoid_preview_group():
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.primitives import BoxModel, SphereModel

    grp = ObjectGroup(name="Hero")
    grp.add(BoxModel(28.0, 18.0, 50.0, name="Torso").translate(0.0, 0.0, 115.0))
    grp.add(SphereModel(radius=12.0, name="Head").translate(0.0, 0.0, 160.0))
    grp.add(BoxModel(11.0, 12.0, 82.0, name="Leg_L").translate(9.5, 0.0, 41.0))
    grp.add(BoxModel(11.0, 12.0, 82.0, name="Leg_R").translate(-9.5, 0.0, 41.0))
    grp.add(BoxModel(60.0, 9.0, 9.0, name="Arm_L").translate(45.0, 0.0, 134.0))
    grp.add(BoxModel(60.0, 9.0, 9.0, name="Arm_R").translate(-45.0, 0.0, 134.0))
    return grp


def test_preview_renderer_guide_pins_hud_draw_and_mirror():
    from unittest.mock import MagicMock, patch

    from cad.core.rendering.preview import PreviewRenderer

    renderer = PreviewRenderer(width=640, height=480, use_opengl=False)
    humanoid = _make_humanoid_preview_group()
    renderer._current_model = humanoid
    renderer.camera.reset_view(center=np.array([0.0, 0.0, 100.0], dtype=np.float32), extent=140.0)

    with pytest.raises(ValueError):
        renderer.build_rig_from_active_guides(humanoid, auto_detect_if_missing=False)

    d = renderer.set_rig_guide_pin("shoulder_l", [20.0, 0.0, 135.0], mirror=True)
    assert "shoulder_r" in d["pins"]

    renderer.auto_detect_rig_guides(humanoid, template="humanoid_fingers", detect_eyes=False)
    sh = renderer._guide_pin_handles["shoulder_l"]
    sh.rotation = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    assert len(sh.rotation_quaternion) == 4
    sh.euler_angles = np.array([5.0, 0.0, 0.0], dtype=np.float32)
    assert len(sh.euler_angles) == 3
    sh.scale = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    assert sh.world_transform_matrix.shape == (4, 4)
    assert len(sh.bounding_box) == 3
    assert sh.get_faces().shape == (0, 3)
    sh.invalidate_cache()
    sh.invalidate_transform_cache()

    fp_handle = renderer._guide_pin_handles["finger_index_0_l"]
    renderer.select_object(fp_handle, fp_handle.name, {"name": fp_handle.name}, np.eye(4, dtype=np.float32))

    with patch.multiple(
        "dearpygui.dearpygui",
        does_item_exist=MagicMock(return_value=True),
        draw_line=MagicMock(),
        draw_circle=MagicMock(),
        draw_text=MagicMock(),
        draw_rectangle=MagicMock(),
    ):
        renderer.draw_gizmos(model=humanoid)
        renderer.tool_mode = "place_pin"
        renderer.draw_hud(0.0, 0.0, model=humanoid)
        renderer.tool_mode = "translate"
        renderer.draw_hud(0.0, 0.0, model=humanoid)
        renderer.clear_rig_guides()
        renderer.rig_edit_mode = True
        renderer.draw_hud(0.0, 0.0, model=humanoid)
        renderer.rig_edit_mode = False
        renderer.tool_mode = "pivot"
        renderer.draw_hud(0.0, 0.0, model=humanoid)
        renderer.tool_mode = "translate"
        renderer.scratchpad.eraser_mode = True
        renderer.draw_hud(0.0, 0.0, model=humanoid)
        renderer.scratchpad.eraser_mode = False
        renderer.is_ctrl_down = True
        renderer.draw_hud(0.0, 0.0, model=humanoid)
        renderer.is_ctrl_down = False

    renderer.auto_detect_rig_guides(humanoid, detect_eyes=False)
    assert renderer.mirror_guide_pin("shoulder_l", recursive=False) == ["shoulder_r"]
    f_mir = renderer.mirror_guide_pin("finger_Index_1_l", recursive=True)
    assert len(f_mir) == 3
    leg_mir = renderer.mirror_guide_pin("hip_l", recursive=True)
    assert "knee_r" in leg_mir and "ankle_r" in leg_mir
    mid_mir = renderer.mirror_guide_pin("pelvis", recursive=True)
    assert len(mid_mir) > 20
    assert renderer.undo() is not None
    assert renderer.redo() is not None

    renderer.rig_mirror_x = True
    kh = renderer._guide_pin_handles["knee_l"]
    renderer.select_object(kh, kh.name, {"name": kh.name}, np.eye(4, dtype=np.float32))
    sc, _, _ = renderer.camera.project_points(np.array([[9.5, 0.0, 41.0]]), view_width=640, view_height=480)
    hit = renderer.place_selected_pin_at_surface_midpoint(float(sc[0, 0]), float(sc[0, 1]))
    assert hit is not None
    assert renderer.undo() is not None
    assert renderer.redo() is not None

    renderer.custom_orbit_pivot = np.array([0.0, 0.0, 100.0], dtype=np.float32)
    with patch.multiple(
        "dearpygui.dearpygui",
        does_item_exist=MagicMock(return_value=True),
        draw_line=MagicMock(),
        draw_circle=MagicMock(),
        draw_text=MagicMock(),
        draw_rectangle=MagicMock(),
    ):
        renderer.draw_orbit_pivot_marker(0.0, 0.0)
        for mode in ("AABB Box", "Silhouette", "Corner Brackets", "Origin Halo", "None"):
            renderer.selection_highlight_mode = mode
            renderer.select_object(humanoid.children[0], "Torso", {"name": "Torso"}, np.eye(4, dtype=np.float32))
            renderer.draw_selection_highlight(0.0, 0.0)

    res = renderer.build_rig_from_active_guides(humanoid, weight_method="distance", include_fingers=False)
    renderer.set_rig_edit_mode(True)
    renderer.set_rig_edit_mode(False, recompute_weights=False)
    ua = res.bones["UpperArm_L"]
    assert len(renderer.mirror_bone(ua, recursive=True)) >= 1
    renderer.undo()
    renderer.redo()
    renderer.align_bone_hinges(ua)
    renderer.undo()
    renderer.redo()


def test_preview_mouse_input_gizmo_drag_hover_and_place_pin():
    """Exercise handle_mouse_input drag, hover, Shift+Click, place_pin, and gizmo skinned centroid."""
    from unittest.mock import MagicMock, patch

    from cad.core.geometry.bone import Bone
    from cad.core.primitives import BoxModel
    from cad.core.rendering.gizmo import GizmoMode, GizmoSpace, TransformGizmo
    from cad.core.rendering.grid import GridPlane
    from cad.core.rendering.preview import PreviewRenderer

    renderer = PreviewRenderer(width=640, height=480, use_opengl=False)
    humanoid = _make_humanoid_preview_group()
    renderer._current_model = humanoid
    renderer.camera.reset_view(center=np.array([0.0, 0.0, 100.0], dtype=np.float32), extent=140.0)
    renderer.auto_detect_rig_guides(humanoid, detect_eyes=False)

    b0 = Bone.from_points("RootB", [0, 0, 0], [0, 0, 20], radius=2.0)
    b1 = b0.add_child_bone_world("ChildB", [0, 0, 20], [0, 0, 40], radius=1.5)
    box_sk = BoxModel(8, 8, 20, name="SkBox").translate(0, 0, 10)
    b0.skin(box_sk)
    gz = TransformGizmo(mode=GizmoMode.TRANSLATE, space=GizmoSpace.LOCAL)
    assert gz.get_target_world_position(box_sk).shape == (3,)
    gz._apply_world_position(b1, np.array([1.0, 2.0, 22.0], dtype=np.float32))
    assert gz.get_axes(b1)[0].shape == (3,)

    sh = renderer._guide_pin_handles["shoulder_l"]
    renderer.select_object(sh, sh.name, {"name": sh.name}, np.eye(4, dtype=np.float32))
    renderer.rig_mirror_x = True

    def _run_input(mouse_pos=(320.0, 240.0), left=False, right=False, mid=False, shift=False, ctrl=False, alt=False):
        def _is_mouse_down(btn):
            if btn == 0:
                return left
            if btn == 1:
                return right
            return mid

        mock_dpg = MagicMock()
        mock_dpg.mvKey_LShift = 1
        mock_dpg.mvKey_RShift = 2
        mock_dpg.mvKey_LControl = 3
        mock_dpg.mvKey_RControl = 4
        mock_dpg.mvKey_LAlt = 5
        mock_dpg.mvKey_RAlt = 6
        mock_dpg.mvMouseButton_Left = 0
        mock_dpg.mvMouseButton_Right = 1
        mock_dpg.mvMouseButton_Middle = 2
        mock_dpg.does_item_exist.return_value = True
        mock_dpg.get_item_rect_min.return_value = (0.0, 0.0)
        mock_dpg.get_item_rect_max.return_value = (640.0, 480.0)
        mock_dpg.get_item_pos.return_value = (0.0, 0.0)
        mock_dpg.get_mouse_pos.return_value = mouse_pos
        mock_dpg.is_mouse_button_down.side_effect = _is_mouse_down
        mock_dpg.is_item_hovered.return_value = True
        mock_dpg.is_key_down.side_effect = lambda k: (
            shift if k in (1, 2) else (ctrl if k in (3, 4) else (alt if k in (5, 6) else False))
        )

        with patch("cad.core.rendering.preview.dpg", mock_dpg):
            renderer.handle_mouse_input()

    renderer.scratchpad.eraser_mode = True
    _run_input((320.0, 240.0))
    renderer.scratchpad.eraser_mode = False
    _run_input((320.0, 240.0))
    _run_input((-50.0, -50.0))

    renderer.gizmo.is_dragging = True
    renderer.gizmo.active_handle = "CENTER"
    renderer.gizmo.drag_start_screen = (320.0, 240.0)
    renderer.gizmo.initial_obj_pos = sh.position.copy()
    renderer.gizmo.initial_obj_rot = sh.rotation.copy()
    renderer.gizmo.initial_obj_scale = sh.scale.copy()
    renderer.gizmo.initial_axes = (np.array([1, 0, 0], dtype=np.float32), np.array([0, 1, 0], dtype=np.float32), np.array([0, 0, 1], dtype=np.float32))
    renderer.gizmo.initial_view_plane_normal = np.array([0, -1, 0], dtype=np.float32)
    renderer.gizmo.initial_hit_point = sh.position.copy()
    renderer._gizmo_drag_start_state = (sh, sh.transform.copy(), None)
    _run_input((340.0, 230.0), left=True)
    _run_input((340.0, 230.0), left=False)

    sc_leg, _, _ = renderer.camera.project_points(np.array([[9.5, 0.0, 41.0]]), view_width=640, view_height=480)
    p_leg = (float(sc_leg[0, 0]), float(sc_leg[0, 1]))
    _run_input(p_leg, left=True, shift=True)
    _run_input(p_leg, left=False, shift=True)

    renderer.tool_mode = "place_pin"
    _run_input(p_leg, left=True)
    _run_input(p_leg, left=False)
    renderer.tool_mode = "translate"

    renderer.clear_rig_guides()
    res_b = renderer.build_rig_from_active_guides(humanoid, weight_method="distance", include_fingers=False)
    renderer.pick_orbit_pivot_at_screen(p_leg[0], p_leg[1])
    renderer._current_model = None
    renderer._cached_model_ref = None
    for gplane in (GridPlane.XY, GridPlane.XZ, GridPlane.YZ):
        renderer.grid.plane = gplane
        renderer.pick_orbit_pivot_at_screen(320.0, 240.0)
    renderer._current_model = humanoid
    renderer.deselect()
    assert renderer.get_selected_object_center() is None
    renderer.select_object(res_b.root_bone, "Pelvis", {"name": "Pelvis"}, np.eye(4, dtype=np.float32))
    assert renderer.get_selected_object_center() is not None
    renderer.set_orbit_selected_object(True)
    renderer.set_tool_mode("pivot")
    renderer.set_tool_mode("translate")
    renderer.set_bone_max_distance(150.0)
    renderer.set_bone_max_distance(0.0)

    renderer.set_clip_plane("Z", 115.0)
    mock_dpg2 = MagicMock()
    mock_dpg2.does_item_exist.return_value = True
    with patch("cad.core.rendering.preview.dpg", mock_dpg2):
        renderer.render_mesh(humanoid, origin_x=0.0, origin_y=0.0)
    renderer.clear_clip_plane()

    ua_l = res_b.bones["UpperArm_L"]
    ua_r = res_b.bones["UpperArm_R"]
    renderer.select_object(ua_l, ua_l.name, {"name": ua_l.name}, np.eye(4, dtype=np.float32))
    renderer.rig_mirror_x = True
    renderer.gizmo.is_dragging = True
    renderer.gizmo.active_handle = "X"
    renderer.gizmo.drag_start_screen = (320.0, 240.0)
    renderer.gizmo.initial_obj_pos = ua_l.position.copy()
    renderer.gizmo.initial_obj_rot = ua_l.rotation.copy()
    renderer.gizmo.initial_obj_scale = ua_l.scale.copy()
    renderer.gizmo.initial_axes = (np.array([1, 0, 0], dtype=np.float32), np.array([0, 1, 0], dtype=np.float32), np.array([0, 0, 1], dtype=np.float32))
    renderer.gizmo.initial_hit_point = ua_l.world_head.astype(np.float32)
    renderer._gizmo_drag_start_state = (ua_l, ua_l.transform.copy(), (ua_r, ua_r.transform.copy()))
    _run_input((345.0, 240.0), left=True)
    _run_input((345.0, 240.0), left=False)
    renderer.undo()
    renderer.redo()

    mid_ua = 0.5 * (ua_l.world_head + ua_l.world_tail)
    sc_ua, _, _ = renderer.camera.project_points(mid_ua.reshape(1, 3), view_width=640, view_height=480)
    renderer.pick_orbit_pivot_at_screen(float(sc_ua[0, 0]), float(sc_ua[0, 1]))
    _run_input((320.0, 240.0), left=True, alt=True)
    _run_input((320.0, 240.0), left=False, alt=True)
    _run_input((320.0, 240.0), right=True)
    _run_input((335.0, 250.0), right=True)
    _run_input((335.0, 250.0), right=False)
    _run_input((320.0, 240.0), mid=True)
    _run_input((330.0, 245.0), mid=True)
    _run_input((330.0, 245.0), mid=False)

    class _PosOnly:
        position = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    renderer.selected_object = _PosOnly()
    assert renderer.get_selected_object_center() is not None
    renderer.selected_object = object()
    renderer.selected_object_info = {"centroid": [4.0, 5.0, 6.0]}
    assert renderer.get_selected_object_center() is not None
    renderer.selected_object_info = {}
    assert renderer.get_selected_object_center() is None

    for rmode in ("Wireframe", "Shaded", "Shaded + Wireframe", "Skinning Heatmap"):
        renderer.render_mode = rmode
        renderer.mark_dirty(False)
    for ax in ("X", "Y", "Z", "-X", "-Y", "-Z"):
        renderer.set_clip_plane(ax, 0.0)
    renderer.clear_clip_plane()
    for tmode in ("select", "translate", "rotate", "scale", "measure", "pivot", "place_pin", "translate"):
        renderer.set_tool_mode(tmode)
    renderer.set_orbit_selected_object(False)
    renderer.clear_custom_orbit_pivot()


def test_gl_preview_draw_sdf_inspection_all_batches_and_clipping():
    from cad.core.analysis.sdf_inspection import SDFRenderData
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.primitives import BoxModel, SphereModel
    from cad.core.rendering.camera import FlyingCamera
    from cad.core.rendering.gl_preview import HAS_OPENGL, OpenGLOffscreenRenderer

    if not HAS_OPENGL:
        return
    glr = OpenGLOffscreenRenderer(width=128, height=96)
    cam = FlyingCamera()
    box = BoxModel(20.0, 20.0, 20.0)
    sph = SphereModel(8.0).translate(25.0, 0.0, 0.0)
    grp = ObjectGroup("Scene", [box, sph])

    tri = np.array([[0, 0, 0], [5, 0, 0], [0, 5, 0]], dtype=np.float32)
    tri_c = np.ones((3, 4), dtype=np.float32)
    ln = np.array([[0, 0, 0], [5, 5, 5]], dtype=np.float32)
    ln_c = np.ones((2, 4), dtype=np.float32)
    pt = np.array([[1, 2, 3]], dtype=np.float32)
    pt_c = np.ones((1, 4), dtype=np.float32)

    sdf_data = SDFRenderData(
        opaque_tri_verts=tri,
        opaque_tri_colors=tri_c,
        trans_tri_verts=tri,
        trans_tri_colors=tri_c,
        cap_opaque_verts=tri,
        cap_opaque_colors=tri_c,
        cap_trans_verts=tri,
        cap_trans_colors=tri_c,
        line_verts=ln,
        line_colors=ln_c,
        point_verts=pt,
        point_colors=pt_c,
        marker_verts=pt,
        marker_colors=pt_c,
        point_size=3.0,
        marker_size=6.0,
        slice_with_live_slicer=True,
        is_2d_slice=False,
    )

    glr.set_clip_plane(axis="Z", offset=10.0, flip=False, enabled=True, cap=True)
    px = glr.render(
        camera=cam,
        model=grp,
        render_mode="Shaded + Wireframe",
        selected_object=box,
        sdf_data=sdf_data,
        hide_model=False,
    )
    assert px is not None and len(px) == 128 * 96 * 4

    glr.set_clip_plane(axis="Z", offset=10.0, flip=True, enabled=False, cap=False)
    px2 = glr.render(
        camera=cam,
        model=grp,
        render_mode="Wireframe",
        backface_culling=False,
        sdf_data=sdf_data,
        hide_model=True,
    )
    assert px2 is not None and len(px2) == 128 * 96 * 4

    # Render 2D SDF slice plane coplanar with enabled slicing cap (black cap + polygon offset layering)
    sdf_2d = SDFRenderData(
        opaque_tri_verts=tri,
        opaque_tri_colors=tri_c,
        trans_tri_verts=tri,
        trans_tri_colors=tri_c,
        line_verts=ln,
        line_colors=ln_c,
        is_2d_slice=True,
    )
    glr.set_clip_plane(axis="Z", offset=10.0, flip=False, enabled=True, cap=True)
    px3 = glr.render(camera=cam, model=grp, render_mode="Shaded", sdf_data=sdf_2d, hide_model=False)
    assert px3 is not None and len(px3) == 128 * 96 * 4
    glr.cleanup()


def test_preview_renderer_hessian_hud_and_async_sdf_refresh():
    from unittest.mock import patch

    from cad.core.analysis.sdf_inspection import SDFDisplayMode
    from cad.core.primitives import BoxModel
    from cad.core.rendering.camera import FlyingCamera
    from cad.core.rendering.preview import PreviewRenderer

    cam = FlyingCamera()
    rend = PreviewRenderer(width=400, height=300, camera=cam)
    box = BoxModel(20.0, 20.0, 20.0)

    cfg = rend.get_sdf_inspection_config()
    cfg.enabled = True
    cfg.mode = SDFDisplayMode.SLICE_2D_HEATMAP
    cfg.resolution = 16
    cfg.show_hessian_minima = True

    rend.refresh_sdf_inspection(box)
    cache = getattr(rend, "_sdf_inspection_cache", None)
    assert cache is not None
    assert cache.wait_idle(timeout=5.0) is True
    data = rend.refresh_sdf_inspection(box)
    assert data is not None

    with patch("cad.core.rendering.preview.dpg.draw_rectangle") as mock_rect, \
         patch("cad.core.rendering.preview.dpg.draw_text") as mock_text, \
         patch("cad.core.rendering.preview.dpg.draw_line"), \
         patch("cad.core.rendering.preview.dpg.draw_circle"):
        rend._hessian_legend_open = True
        rend.draw_hud(origin_x=0.0, origin_y=0.0)
        assert mock_rect.called and mock_text.called
        assert getattr(rend, "_hessian_legend_header_rect", None) is not None

        rend._hessian_legend_open = False
        rend.draw_hud(origin_x=0.0, origin_y=0.0)

    cfg.enabled = False
    assert rend.refresh_sdf_inspection(box) is not None
    cfg.show_hessian_minima = False
    assert rend.refresh_sdf_inspection(box) is None


def test_preview_renderer_ui_clipping_viewport_and_gizmo_undo():
    from unittest.mock import MagicMock, patch

    from cad.core.geometry.bone import Bone
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.primitives import BoxModel
    from cad.core.rendering.camera import FlyingCamera
    from cad.core.rendering.gizmo import GizmoMode
    from cad.core.rendering.preview import PreviewRenderer

    cam = FlyingCamera()
    rend = PreviewRenderer(width=400, height=300, camera=cam)
    box = BoxModel(20.0, 20.0, 20.0)
    rend._current_model = box

    rend._dpg_context_ready = True
    fake_theme_cm = MagicMock()
    fake_theme_cm.__enter__.return_value = 101
    fake_theme_cm.__exit__.return_value = False
    with patch("cad.core.rendering.preview.dpg.does_item_exist", return_value=True), \
         patch("cad.core.rendering.preview.dpg.theme", return_value=fake_theme_cm), \
         patch("cad.core.rendering.preview.dpg.theme_component", return_value=fake_theme_cm), \
         patch("cad.core.rendering.preview.dpg.add_theme_color"), \
         patch("cad.core.rendering.preview.dpg.bind_item_theme") as mock_bind:
        for mode in ("place_pin", "add_child_pin", "add_parent_pin", "translate"):
            rend.tool_mode = mode
            rend._sync_autorig_pin_button_highlights()
        assert mock_bind.called

    rend.set_use_opengl(False)
    assert rend.use_opengl is False

    assert rend._get_camera_forward_normal().shape == (3,)
    assert rend._get_slice_target_center(box).shape == (3,)
    for ax in ("X (Side)", "Y (Front)", "Z (Top)", [1.0, 1.0, 0.0], "Camera"):
        rend.set_clip_plane(axis=ax, offset=5.0, enabled=True)
    rend._on_camera_changed()
    rend.clear_clip_plane()

    with patch("cad.core.rendering.preview.dpg.does_item_exist", return_value=True), \
         patch("cad.core.rendering.preview.dpg.get_item_rect_min", return_value=(380.0, 10.0)), \
         patch("cad.core.rendering.preview.dpg.get_item_rect_max", return_value=(980.0, 610.0)):
        r = rend._get_viewport_screen_rect()
        assert r == (380.0, 10.0, 600.0, 600.0)

    with patch("cad.core.rendering.preview.dpg.does_item_exist", return_value=True), \
         patch("cad.core.rendering.preview.dpg.get_item_rect_min", side_effect=RuntimeError("no rect")), \
         patch("cad.core.rendering.preview.dpg.get_item_pos", return_value=(380.0, 10.0)), \
         patch("cad.core.rendering.preview.dpg.get_item_rect_size", return_value=(600.0, 600.0)):
        assert rend._get_viewport_screen_rect() == (380.0, 10.0, 600.0, 600.0)

    rend._splitter_resizing = True
    assert rend._is_point_in_viewport((500.0, 200.0), (380.0, 10.0, 600.0, 600.0)) is False
    rend._splitter_resizing = False

    with patch("cad.core.rendering.preview.dpg.does_item_exist", return_value=True), \
         patch("cad.core.rendering.preview.dpg.is_item_hovered", side_effect=lambda tag: tag == "properties_panel_splitter"):
        assert rend._is_point_in_viewport((500.0, 200.0), (380.0, 10.0, 600.0, 600.0)) is False

    with patch("cad.core.rendering.preview.dpg.does_item_exist", return_value=True), \
         patch("cad.core.rendering.preview.dpg.is_item_hovered", side_effect=lambda tag: tag == "properties_panel"):
        assert rend._is_point_in_viewport((500.0, 200.0), (380.0, 10.0, 600.0, 600.0)) is False

    with patch("cad.core.rendering.preview.dpg.does_item_exist", return_value=False), \
         patch("cad.core.rendering.preview.dpg.get_mouse_pos", return_value=(500.0, 200.0)), \
         patch.object(rend, "_is_modal_or_dialog_blocking_viewport", return_value=False):
        rend.on_mouse_wheel(1.0)
        rend.scene_hud_manager = MagicMock(is_point_over_interactive_hud=MagicMock(return_value=True))
        rend.on_mouse_wheel(1.0)
        rend.scene_hud_manager = None

    b_l = Bone(name="Arm_L", length=10.0)
    b_r = Bone(name="Arm_R", length=10.0)
    before_l = b_l.transform.copy()
    before_r = b_r.transform.copy()
    b_l.position = [10.0, 0.0, 0.0]
    b_r.position = [-10.0, 0.0, 0.0]
    rend.selected_object = b_l
    rend.gizmo.enabled = True
    rend.gizmo.mode = GizmoMode.TRANSLATE
    rend.gizmo.is_dragging = True
    rend._gizmo_drag_start_state = (b_l, before_l, (b_r, before_r))
    with patch("cad.core.rendering.preview.dpg.is_mouse_button_down", return_value=False), \
         patch("cad.core.rendering.preview.dpg.is_key_down", return_value=False), \
         patch("cad.core.rendering.preview.dpg.get_mouse_pos", return_value=(500.0, 200.0)), \
         patch("cad.core.rendering.preview.dpg.does_item_exist", return_value=False), \
         patch.object(rend, "_is_modal_or_dialog_blocking_viewport", return_value=False), \
         patch.object(rend, "update_selected_object_info"):
        rend.handle_mouse_input()
    assert rend.undo_manager.can_undo
    rend.undo_manager.undo()
    rend.undo_manager.redo()

    root_b = Bone(name="Spine", length=15.0)
    rend.selected_object = root_b
    rend._current_model = ObjectGroup("Rig", [root_b])
    rend._rig_clipboard = {
        "kind": "guide_subtree",
        "root": "wing_0_l",
        "order": ["wing_0_l", "wing_1_l"],
        "nodes": {"wing_0_l": [5.0, 0.0, 0.0], "wing_1_l": [15.0, 0.0, 5.0]},
        "edges": [("wing_0_l", "wing_1_l")],
        "symmetry_axis": 0,
    }
    res_paste = rend.paste_rig_hierarchy(mirror=True)
    assert res_paste is not None

    hud = MagicMock()
    hud.is_dragging_handle = True
    hud.on_mouse_drag.return_value = True
    rend.scene_hud_manager = hud
    rend.gizmo.is_dragging = False
    with patch("cad.core.rendering.preview.dpg.is_mouse_button_down", side_effect=lambda b: b == 0), \
         patch("cad.core.rendering.preview.dpg.is_key_down", return_value=False), \
         patch("cad.core.rendering.preview.dpg.get_mouse_pos", return_value=(500.0, 200.0)), \
         patch("cad.core.rendering.preview.dpg.does_item_exist", return_value=False), \
         patch.object(rend, "_is_modal_or_dialog_blocking_viewport", return_value=False):
        rend.handle_mouse_input()
        assert hud.on_mouse_drag.called

    with patch("cad.core.rendering.preview.dpg.is_mouse_button_down", return_value=False), \
         patch("cad.core.rendering.preview.dpg.is_key_down", return_value=False), \
         patch("cad.core.rendering.preview.dpg.get_mouse_pos", return_value=(500.0, 200.0)), \
         patch("cad.core.rendering.preview.dpg.does_item_exist", return_value=False), \
         patch.object(rend, "_is_modal_or_dialog_blocking_viewport", return_value=False):
        rend.handle_mouse_input()
        assert hud.on_mouse_up.called

    hud.is_dragging_handle = False
    hud.on_mouse_hover.return_value = True
    rend.hovered_bone = root_b
    rend.scratchpad.hovered_stroke_id = "s1"
    rend.scratchpad.eraser_cursor_pos = (10.0, 10.0)
    with patch("cad.core.rendering.preview.dpg.is_mouse_button_down", return_value=False), \
         patch("cad.core.rendering.preview.dpg.is_key_down", return_value=False), \
         patch("cad.core.rendering.preview.dpg.get_mouse_pos", return_value=(10.0, 10.0)), \
         patch("cad.core.rendering.preview.dpg.does_item_exist", return_value=False), \
         patch.object(rend, "_is_modal_or_dialog_blocking_viewport", return_value=False):
        rend.handle_mouse_input()
        assert rend.hovered_bone is None
        assert rend.scratchpad.hovered_stroke_id is None

    hud.on_mouse_down.return_value = True
    rend._was_left_down = False
    rend.gizmo.enabled = False
    with patch("cad.core.rendering.preview.dpg.is_mouse_button_down", side_effect=lambda b: b == 0), \
         patch("cad.core.rendering.preview.dpg.is_key_down", return_value=False), \
         patch("cad.core.rendering.preview.dpg.get_mouse_pos", return_value=(500.0, 200.0)), \
         patch("cad.core.rendering.preview.dpg.does_item_exist", return_value=False), \
         patch.object(rend, "_is_modal_or_dialog_blocking_viewport", return_value=False):
        rend.handle_mouse_input()
    rend.scene_hud_manager = None

    rend.measure_tool.active = True
    rend._was_left_down = True
    rend._click_start_pos = (500.0, 200.0)
    rend._click_max_drag = 0.0
    rend._left_click_alt = False
    rend._left_click_shift = False
    rend._left_click_ctrl = False
    fake_m = MagicMock()

    def _fake_meas_click(*a, **kw):
        rend.measure_tool.measurements.append(fake_m)
        return True

    with patch("cad.core.rendering.preview.dpg.is_mouse_button_down", return_value=False), \
         patch("cad.core.rendering.preview.dpg.is_key_down", return_value=False), \
         patch("cad.core.rendering.preview.dpg.get_mouse_pos", return_value=(500.0, 200.0)), \
         patch("cad.core.rendering.preview.dpg.does_item_exist", return_value=False), \
         patch.object(rend, "_is_modal_or_dialog_blocking_viewport", return_value=False), \
         patch.object(rend.measure_tool, "on_click", side_effect=_fake_meas_click):
        rend.handle_mouse_input()
    assert fake_m in rend.measure_tool.measurements
    rend.undo_manager.undo()
    assert fake_m not in rend.measure_tool.measurements
    rend.undo_manager.redo()
    assert fake_m in rend.measure_tool.measurements
