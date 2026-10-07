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

from core.primitives import BoxModel
from core.geometry import CADPart, MeshObject, ObjectGroup
from core.rendering import (
    FlyingCamera,
    ViewportGrid,
    GridPlane,
    MeasurementTool,
    Measurement,
    TransformGizmo,
    GizmoMode,
    GizmoSpace,
)
from core.rendering.image_renderer import (
    compute_camera_fit,
    parse_orientation,
    setup_camera_for_scene,
    render_scene_to_image,
    render_scene_to_file,
)
from core.scratchpad.scratchpad import DrawStroke, SceneScratchpad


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
    from core.rendering.preview import PreviewRenderer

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
from core.rendering.preview import PreviewRenderer
from core.rendering.camera import FlyingCamera




def test_preview_renderer_full_coverage():
    with patch("core.rendering.preview.dpg") as mock_dpg:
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
    from core.rendering.preview import PreviewRenderer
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
    from scenes.assembly_demo import AssemblyDemoScene
    from core.io.exporter import CADExporter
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


