"""
Unit Tests for Phase 3: Interactive Viewport CAD Tools.
Covers:
- TransformGizmo (Translate, Rotate, Scale, handle hit testing, ray-axis/plane drag math, snapping)
- ViewportGrid (XY, XZ, YZ planes, elevation, point snapping)
- MeasurementTool (Point-to-point caliper measurement, distance calculation, vertex snapping)
- Scratchpad-to-CAD Solid (Sweep stroke into watertight CADPart, Stroke to PolylineModel)
- CollabBridge integration for CAD tools, object transforms, measurements, and solids
"""

import math
import numpy as np
import pytest
from pathlib import Path
import sys

# Ensure workspace cad root is in path
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from cad.core.primitives import BoxModel
from cad.core.geometry import ObjectGroup, CADPart
from cad.core.rendering import (
    FlyingCamera,
    TransformGizmo,
    GizmoMode,
    GizmoSpace,
    ViewportGrid,
    GridPlane,
    MeasurementTool,
    Measurement,
)
from cad.core.scratchpad.scratchpad import DrawStroke, SceneScratchpad
from cad.core.bridge.bridge import CollabBridge


def test_gizmo_modes_and_axes():
    """Verify gizmo initialization, mode switching, and axes calculation under WORLD vs LOCAL spaces."""
    gizmo = TransformGizmo(mode=GizmoMode.TRANSLATE)
    assert gizmo.mode == GizmoMode.TRANSLATE
    assert gizmo.space == GizmoSpace.WORLD
    assert gizmo.snap_enabled is False

    # Rotated box by 90 degrees around Z axis
    box = BoxModel(10.0, 10.0, 10.0)
    box.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    box.rotation = np.array([0.0, 0.0, 90.0], dtype=np.float32)

    # In WORLD space, axes should remain standard Cartesian basis
    ux_w, uy_w, uz_w = gizmo.get_axes(box)
    np.testing.assert_allclose(ux_w, [1.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(uy_w, [0.0, 1.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(uz_w, [0.0, 0.0, 1.0], atol=1e-5)

    # In LOCAL space, axes should be rotated by +90 deg around Z
    gizmo.space = GizmoSpace.LOCAL
    ux_l, uy_l, uz_l = gizmo.get_axes(box)
    np.testing.assert_allclose(ux_l, [0.0, 1.0, 0.0], atol=1e-4)
    np.testing.assert_allclose(uy_l, [-1.0, 0.0, 0.0], atol=1e-4)
    np.testing.assert_allclose(uz_l, [0.0, 0.0, 1.0], atol=1e-4)


def test_gizmo_world_scaling():
    """Verify gizmo world scale calculation ensures constant 85px on-screen handle sizing."""
    gizmo = TransformGizmo()
    cam = FlyingCamera(
        eye=np.array([0.0, -100.0, 0.0], dtype=np.float32),
        target=np.array([0.0, 0.0, 0.0], dtype=np.float32)
    )

    scale_100 = gizmo.compute_world_scale(np.array([0.0, 0.0, 0.0]), cam, 800, 600)
    assert scale_100 > 0.0

    # Move camera twice as far away
    cam.eye = np.array([0.0, -200.0, 0.0], dtype=np.float32)
    scale_200 = gizmo.compute_world_scale(np.array([0.0, 0.0, 0.0]), cam, 800, 600)

    # World scale should roughly double to preserve constant screen pixel length
    ratio = scale_200 / scale_100
    assert math.isclose(ratio, 2.0, rel_tol=0.1)


def test_gizmo_hit_testing():
    """Verify handle hit testing correctly identifies hovered handles based on 2D cursor proximity."""
    gizmo = TransformGizmo(mode=GizmoMode.TRANSLATE)
    cam = FlyingCamera(
        eye=np.array([0.0, -100.0, 0.0], dtype=np.float32),
        target=np.array([0.0, 0.0, 0.0], dtype=np.float32)
    )
    box = BoxModel(10.0, 10.0, 10.0)
    box.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    # Center of viewport is (400, 300)
    # Camera looks from (0, -100, 0) towards origin:
    # Right vector is +X, Up vector is +Z
    world_scale = gizmo.compute_world_scale(box.position, cam, 800, 600)

    # Test X handle hit: Along +X direction in 3D
    hit_x_pt = np.array([world_scale * 0.5, 0.0, 0.0], dtype=np.float32)
    s_pts, _, _ = cam.project_points(hit_x_pt[np.newaxis, :], 800, 600)
    sx, sy = float(s_pts[0, 0]), float(s_pts[0, 1])

    handle = gizmo.hit_test((sx, sy), box, cam, 800, 600)
    assert handle in ("x", "xy", "xz")

    # Test Z handle hit: Along +Z direction in 3D
    hit_z_pt = np.array([0.0, 0.0, world_scale * 0.5], dtype=np.float32)
    s_pts, _, _ = cam.project_points(hit_z_pt[np.newaxis, :], 800, 600)
    sx_z, sy_z = float(s_pts[0, 0]), float(s_pts[0, 1])

    handle_z = gizmo.hit_test((sx_z, sy_z), box, cam, 800, 600)
    assert handle_z in ("z", "xz", "yz")


def test_gizmo_drag_translation_and_snapping():
    """Verify gizmo mouse drag translates target position with snapping support."""
    gizmo = TransformGizmo(mode=GizmoMode.TRANSLATE)
    cam = FlyingCamera(
        eye=np.array([0.0, -150.0, 0.0], dtype=np.float32),
        target=np.array([0.0, 0.0, 0.0], dtype=np.float32)
    )
    box = BoxModel(10.0, 10.0, 10.0)
    box.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    world_scale = gizmo.compute_world_scale(box.position, cam, 800, 600)
    hit_pt = np.array([world_scale * 0.4, 0.0, 0.0], dtype=np.float32)
    s_pts, _, _ = cam.project_points(hit_pt[np.newaxis, :], 800, 600)
    sx, sy = float(s_pts[0, 0]), float(s_pts[0, 1])

    gizmo.active_handle = "x"
    gizmo.snap_enabled = True
    gizmo.snap_step_translate = 10.0

    # Start drag
    res = gizmo.on_mouse_down((sx, sy), box, cam, 800, 600)
    assert res is True
    assert gizmo.is_dragging is True

    # Drag cursor 50 pixels to the right
    feedback = gizmo.on_mouse_drag((sx + 50.0, sy), box, cam, 800, 600)
    assert feedback is not None
    assert "position" in feedback
    # The X position should be snapped to a multiple of 10.0
    new_x = float(box.position[0])
    assert math.isclose(new_x % 10.0, 0.0, abs_tol=1e-3) or math.isclose(new_x % 10.0, 10.0, abs_tol=1e-3)
    assert new_x > 0.0

    gizmo.on_mouse_up()
    assert gizmo.is_dragging is False
    assert gizmo.active_handle is None


def test_gizmo_origin_handle_moves_parallel_to_camera_plane():
    """Verify dragging the translate gizmo origin ('center') moves the object/bone strictly parallel to camera plane."""
    from cad.core.geometry import Bone

    gizmo = TransformGizmo(mode=GizmoMode.TRANSLATE)
    # Oblique 3D isometric camera so camera plane is NOT aligned with any world XY/XZ/YZ plane!
    cam = FlyingCamera(
        eye=np.array([90.0, -120.0, 80.0], dtype=np.float32),
        target=np.array([0.0, 0.0, 10.0], dtype=np.float32),
    )
    cam_fwd = cam.forward.copy()

    box = BoxModel(10.0, 10.0, 10.0)
    box.position = np.array([5.0, -5.0, 15.0], dtype=np.float32)

    # Project box origin to screen -> hit_test MUST return "center"
    sc_orig, _, val = cam.project_points(box.position.reshape(1, 3), 800, 600)
    assert bool(val[0])
    sx, sy = float(sc_orig[0, 0]), float(sc_orig[0, 1])
    assert gizmo.hit_test((sx, sy), box, cam, 800, 600) == "center"

    # 1. Free drag parallel to camera plane
    gizmo.snap_enabled = False
    assert gizmo.on_mouse_down((sx, sy), box, cam, 800, 600) is True
    assert gizmo.active_handle == "center"

    start_pos = box.position.copy()
    fb = gizmo.on_mouse_drag((sx + 60.0, sy - 40.0), box, cam, 800, 600)
    assert fb is not None and fb["handle"] == "center"
    delta = box.position - start_pos
    assert float(np.linalg.norm(delta)) > 5.0
    # Motion MUST be strictly perpendicular to camera.forward (i.e. parallel to camera view plane!)
    assert abs(float(np.dot(delta, cam_fwd))) < 1e-3
    gizmo.on_mouse_up()

    # 2. Snapped drag on camera plane still stays strictly parallel to camera plane!
    gizmo.snap_enabled = True
    gizmo.snap_step_translate = 5.0
    sc_orig2, _, _ = cam.project_points(box.position.reshape(1, 3), 800, 600)
    sx2, sy2 = float(sc_orig2[0, 0]), float(sc_orig2[0, 1])
    start_pos2 = box.position.copy()
    assert gizmo.on_mouse_down((sx2, sy2), box, cam, 800, 600) is True
    gizmo.on_mouse_drag((sx2 + 45.0, sy2 + 30.0), box, cam, 800, 600)
    delta2 = box.position - start_pos2
    assert abs(float(np.dot(delta2, cam_fwd))) < 1e-3
    gizmo.on_mouse_up()

    # 3. Works identically on a child Bone inside a rotated parent Bone
    parent_bone = Bone.from_points("Parent", [0.0, 0.0, 0.0], [0.0, 0.0, 20.0])
    child_bone = parent_bone.add_child_bone_world("Child", [0.0, 0.0, 20.0], [10.0, 0.0, 35.0])
    gizmo.snap_enabled = False
    b_start = child_bone.world_head.copy()
    sc_b, _, _ = cam.project_points(b_start.reshape(1, 3), 800, 600)
    assert gizmo.on_mouse_down((float(sc_b[0, 0]), float(sc_b[0, 1])), child_bone, cam, 800, 600) is True
    assert gizmo.active_handle == "center"
    gizmo.on_mouse_drag((float(sc_b[0, 0]) - 35.0, float(sc_b[0, 1]) - 25.0), child_bone, cam, 800, 600)
    b_delta = child_bone.world_head - b_start
    assert float(np.linalg.norm(b_delta)) > 3.0
    assert abs(float(np.dot(b_delta, cam_fwd))) < 1e-3
    gizmo.on_mouse_up()


def test_gizmo_drag_rotation_and_snapping():
    """Verify gizmo mouse drag rotates target orientation with 3x3 matrix math and snapping."""
    gizmo = TransformGizmo(mode=GizmoMode.ROTATE)
    cam = FlyingCamera(
        eye=np.array([0.0, -150.0, 50.0], dtype=np.float32),
        target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
    )
    box = BoxModel(10.0, 10.0, 10.0)
    box.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    world_scale = gizmo.compute_world_scale(box.position, cam, 800, 600)
    ring_r = world_scale * 0.85
    # Point on rot_z ring (in XY plane, along +X axis)
    hit_pt = np.array([ring_r, 0.0, 0.0], dtype=np.float32)
    s_pts, _, _ = cam.project_points(hit_pt[np.newaxis, :], 800, 600)
    sx, sy = float(s_pts[0, 0]), float(s_pts[0, 1])

    gizmo.active_handle = "rot_z"
    gizmo.snap_enabled = True
    gizmo.snap_step_rotate = 15.0

    # Start drag at sx, sy
    res = gizmo.on_mouse_down((sx, sy), box, cam, 800, 600)
    assert res is True
    assert gizmo.is_dragging is True

    # Drag cursor to a point corresponding to +Y axis on the rot_z ring
    hit_pt_drag = np.array([0.0, ring_r, 0.0], dtype=np.float32)
    s_pts_drag, _, _ = cam.project_points(hit_pt_drag[np.newaxis, :], 800, 600)
    sx_drag, sy_drag = float(s_pts_drag[0, 0]), float(s_pts_drag[0, 1])

    feedback = gizmo.on_mouse_drag((sx_drag, sy_drag), box, cam, 800, 600)
    assert feedback is not None
    assert "delta_deg" in feedback
    assert "rotation" in feedback
    assert len(feedback["rotation"]) == 3
    # Check that rotation matrix is (3, 3) orthogonal matrix
    assert box.rotation.shape == (3, 3)
    np.testing.assert_allclose(box.rotation @ box.rotation.T, np.eye(3), atol=1e-5)
    # The Z angle should be ~90 degrees snapped to 15 deg multiple
    assert math.isclose(feedback["delta_deg"] % 15.0, 0.0, abs_tol=1e-3)
    assert math.isclose(feedback["delta_deg"], 90.0, abs_tol=1.0)

    gizmo.on_mouse_up()
    assert gizmo.is_dragging is False
    assert gizmo.active_handle is None

    # Test CADPart entity rotation
    part = CADPart(name="TestScrew", base_object=box)
    gizmo.active_handle = "rot_z"
    gizmo.snap_enabled = False
    res2 = gizmo.on_mouse_down((sx, sy), part, cam, 800, 600)
    assert res2 is True
    fb2 = gizmo.on_mouse_drag((sx_drag, sy_drag), part, cam, 800, 600)
    assert fb2 is not None
    assert len(fb2["rotation"]) == 3
    assert part.rotation.shape == (3, 3)
    gizmo.on_mouse_up()


def test_viewport_grid_snapping():
    """Verify multi-plane grid point snapping for XY, XZ, and YZ orientations."""
    # 1. XY Ground Plane at elevation Z = 0 (subdivisions=1)
    grid_xy = ViewportGrid(plane=GridPlane.XY, grid_step=10.0, subdivisions=1, elevation=0.0)
    snapped = grid_xy.snap_point(np.array([12.4, 27.8, 5.0]))
    np.testing.assert_allclose(snapped, [10.0, 30.0, 0.0], atol=1e-5)

    # Subdivisions=4 (sub-grid step 2.5 mm)
    grid_sub = ViewportGrid(plane=GridPlane.XY, grid_step=10.0, subdivisions=4, elevation=0.0)
    snapped_sub = grid_sub.snap_point(np.array([12.4, 27.8, 5.0]))
    np.testing.assert_allclose(snapped_sub, [12.5, 27.5, 0.0], atol=1e-5)

    # With elevation Z = 25.0
    grid_xy.elevation = 25.0
    snapped_elev = grid_xy.snap_point(np.array([14.9, 15.1, 99.0]), step=10.0)
    np.testing.assert_allclose(snapped_elev, [10.0, 20.0, 25.0], atol=1e-5)

    # 2. XZ Front Plane at elevation Y = -15.0
    grid_xz = ViewportGrid(plane=GridPlane.XZ, grid_step=5.0, subdivisions=1, elevation=-15.0)
    snapped_xz = grid_xz.snap_point(np.array([7.2, 100.0, 11.9]))
    np.testing.assert_allclose(snapped_xz, [5.0, -15.0, 10.0], atol=1e-5)

    # 3. YZ Side Plane at elevation X = 50.0
    grid_yz = ViewportGrid(plane=GridPlane.YZ, grid_step=20.0, subdivisions=1, elevation=50.0)
    snapped_yz = grid_yz.snap_point(np.array([-99.0, 29.0, 41.0]))
    np.testing.assert_allclose(snapped_yz, [50.0, 20.0, 40.0], atol=1e-5)


def test_measurement_tool():
    """Verify caliper point-to-point 3D measurement and vertex snapping."""
    measure_tool = MeasurementTool()
    assert measure_tool.active is False
    assert len(measure_tool.measurements) == 0

    # Add measurement manually
    p1 = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    p2 = np.array([30.0, 40.0, 0.0], dtype=np.float32)
    m = measure_tool.add_measurement(p1, p2)
    assert len(measure_tool.measurements) == 1
    assert math.isclose(m.distance_mm, 50.0, rel_tol=1e-4)
    assert math.isclose(m.distance, 50.0, rel_tol=1e-4)

    # Test vertex snapping on a mesh object
    box = BoxModel(20.0, 20.0, 20.0)
    box.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    cam = FlyingCamera(
        eye=np.array([0.0, -100.0, 0.0], dtype=np.float32),
        target=np.array([0.0, 0.0, 0.0], dtype=np.float32)
    )

    # Find corner vertex from box
    verts = box.get_vertices()
    target_v = verts[0]
    s_pts, _, _ = cam.project_points(target_v[np.newaxis, :], 800, 600)
    sx, sy = float(s_pts[0, 0]), float(s_pts[0, 1])

    # Cursor within 5 pixels of the corner
    snapped_pt, is_v = measure_tool.snap_to_vertex(
        (sx + 3.0, sy - 2.0), cam, 800, 600, box, pixel_threshold=15.0
    )
    assert is_v is True
    assert snapped_pt is not None
    np.testing.assert_allclose(snapped_pt, target_v, atol=1e-3)

    # Test clear
    measure_tool.clear()
    assert len(measure_tool.measurements) == 0


def test_draw_stroke_to_sweep_solid():
    """Verify converting a 3D scratchpad polyline stroke into a watertight CADPart solid."""
    pts = [
        [0.0, 0.0, 0.0],
        [20.0, 0.0, 0.0],
        [40.0, 20.0, 0.0],
        [60.0, 20.0, 10.0]
    ]
    stroke = DrawStroke(stroke_id=1)
    for p in pts:
        stroke.add_point((0.0, 0.0), np.array(p, dtype=np.float32))

    # Convert to swept cylindrical solid
    solid = stroke.to_sweep(radius=2.5, segments=16, name="SweptPart")
    assert solid is not None
    assert isinstance(solid, CADPart)
    assert solid.name == "SweptPart"
    assert solid.vertex_count > 0
    assert solid.face_count > 0

    # Watertightness check: solid mesh has enclosed topology with end caps
    assert solid.is_watertight is True

    # Check bounding box
    bmin, bmax, bsize = solid.bounding_box
    assert bmin[0] < 0.0
    assert bmax[0] > 60.0
    assert bsize[0] > 60.0


def test_draw_stroke_to_polyline():
    """Verify converting a scratchpad stroke into a renderable PolylineModel."""
    pts = [
        [0.0, 0.0, 0.0],
        [15.0, 10.0, 0.0],
        [30.0, 10.0, 5.0]
    ]
    stroke = DrawStroke(stroke_id=2)
    for p in pts:
        stroke.add_point((0.0, 0.0), np.array(p, dtype=np.float32))

    poly = stroke.to_polyline(thickness=2.0, name="PolyAnnotation")
    assert poly is not None
    assert poly.vertex_count > 0
    assert poly.face_count > 0


def test_scratchpad_conversion_methods():
    """Verify SceneScratchpad stroke_to_sweep and stroke_to_polyline delegation."""
    scratchpad = SceneScratchpad()
    stroke = DrawStroke(stroke_id=1)
    for p in [[0, 0, 0], [10, 0, 0], [20, 0, 0]]:
        stroke.add_point((0.0, 0.0), np.array(p, dtype=np.float32))
    scratchpad.strokes.append(stroke)

    solid = scratchpad.stroke_to_sweep(0, radius=1.5, segments=12)
    assert solid is not None
    assert solid.is_watertight is True

    poly = scratchpad.stroke_to_polyline(0, thickness=1.0)
    assert poly is not None
    assert poly.face_count > 0


def test_bridge_cad_tools_and_transforms():
    """Verify CollabBridge execution of Phase 3 CAD tool actions and object transforms."""
    # Mock minimal CAD viewer app structure
    class DummyRenderer:
        def __init__(self):
            self.tool_mode = "select"
            b = BoxModel(10.0, 10.0, 10.0)
            b.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            self.selected_object = b
            self.measure_tool = MeasurementTool()
            self.scratchpad = SceneScratchpad()
            self.dirty = False

        def set_tool_mode(self, mode: str):
            self.tool_mode = mode

        def refresh_selected_object_transform(self):
            pass

        def mark_dirty(self, reload_geometry: bool = False):
            self.dirty = True

    class DummyScene:
        def __init__(self, obj):
            self.group = ObjectGroup("Root")
            self.group.add(obj)

        def get_model(self):
            return self.group

    class DummyApp:
        def __init__(self):
            self.renderer = DummyRenderer()
            self.active_scene = DummyScene(self.renderer.selected_object)
            self.status_message = ""

    app = DummyApp()
    bridge = CollabBridge(app)

    # 1. Action: set_tool_mode
    bridge.queue_action({"type": "set_tool_mode", "mode": "translate"})
    bridge.process_pending_actions()
    assert app.renderer.tool_mode == "translate"

    # 2. Action: translate_object
    bridge.queue_action({"type": "translate_object", "delta": [15.0, -10.0, 5.0]})
    bridge.process_pending_actions()
    np.testing.assert_allclose(app.renderer.selected_object.position, [15.0, -10.0, 5.0])

    # 3. Action: rotate_object
    bridge.queue_action({"type": "rotate_object", "delta": [0.0, 0.0, 45.0]})
    bridge.process_pending_actions()
    # Rotation was applied as euler angles to matrix or array
    assert app.renderer.dirty is True

    # 4. Action: scale_object
    bridge.queue_action({"type": "scale_object", "scale": [2.0, 2.0, 2.0]})
    bridge.process_pending_actions()
    np.testing.assert_allclose(app.renderer.selected_object.scale, [2.0, 2.0, 2.0])

    # 5. Action: add_measurement & clear_measurements
    bridge.queue_action({"type": "add_measurement", "point1": [0, 0, 0], "point2": [10, 0, 0]})
    bridge.process_pending_actions()
    assert len(app.renderer.measure_tool.measurements) == 1
    assert math.isclose(app.renderer.measure_tool.measurements[0].distance_mm, 10.0)

    bridge.queue_action({"type": "clear_measurements"})
    bridge.process_pending_actions()
    assert len(app.renderer.measure_tool.measurements) == 0

    # 6. Action: stroke_to_solid
    s = DrawStroke(1)
    for p in [[0, 0, 0], [20, 0, 0], [40, 0, 0]]:
        s.add_point((0.0, 0.0), np.array(p, dtype=np.float32))
    app.renderer.scratchpad.strokes.append(s)

    bridge.queue_action({"type": "stroke_to_solid", "stroke_index": 0, "radius": 2.0, "segments": 12})
    bridge.process_pending_actions()
    # Active model group should have received swept CADPart
    assert len(app.active_scene.group.children) == 2
    swept = app.active_scene.group.children[1]
    assert isinstance(swept, CADPart)
    assert swept.is_watertight is True


def test_pick_at_screen_object_selection():
    """Verify cursor picking and selecting object in assembly does not raise NameError or crash."""
    from cad.scenes.assembly_demo import AssemblyDemoScene
    from cad.core.rendering.preview import PreviewRenderer

    scene = AssemblyDemoScene()
    model = scene.get_model()

    renderer = PreviewRenderer(width=800, height=600)
    renderer._current_model = model
    renderer._cached_model_ref = model
    renderer.camera.reset_view(model.centroid, extent=80.0)

    # Click center of screen
    picked = renderer.pick_at_screen(400.0, 300.0)
    assert picked is not None
    assert renderer.selected_object is not None
    assert renderer.selected_object_name is not None
    assert len(renderer.selected_object_name) > 0


def test_raycast_scene_geometry_with_clipping_and_capping():
    """Verify raycasting ignores culled mesh triangles, hits cap geometry, and penetrates interior when uncapped."""
    from cad.core.spatial.raycast import raycast_scene_geometry, compute_section_cap_geometry

    box = BoxModel(20.0, 20.0, 20.0)
    box.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    group = ObjectGroup("Root")
    group.add(box)

    ray_orig = np.array([10.0, 10.0, 50.0], dtype=np.float32)
    ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float32)

    # 1. Unclipped: ray hits top face at Z = 20.0
    hit = raycast_scene_geometry(ray_orig, ray_dir, group)
    assert hit is not None
    dist, hit_pt, obj = hit
    assert math.isclose(hit_pt[2], 20.0, abs_tol=1e-3)

    # 2. Clipped at Z = 10.0 (normal = (0, 0, 1), d = 10.0). Points with Z > 10.0 are culled.
    clip_plane = (np.array([0.0, 0.0, 1.0], dtype=np.float32), 10.0)

    # Without cap: ray penetrates past culled top face and hits bottom face inside at Z = 0.0
    hit_uncapped = raycast_scene_geometry(ray_orig, ray_dir, group, clip_plane=clip_plane, cap_triangles=None)
    assert hit_uncapped is not None
    dist, hit_pt, obj = hit_uncapped
    assert math.isclose(hit_pt[2], 0.0, abs_tol=1e-3)

    # 3. With cap geometry: ray hits the cut plane capping at Z = 10.0
    cap_res = compute_section_cap_geometry(group, clip_plane=clip_plane)
    assert cap_res is not None
    v0, v1, v2, cap_verts, cap_faces = cap_res
    cap_tris = (v0, v1, v2)
    assert len(v0) > 0
    hit_capped = raycast_scene_geometry(ray_orig, ray_dir, group, clip_plane=clip_plane, cap_triangles=cap_tris)
    assert hit_capped is not None
    dist, hit_pt, obj = hit_capped
    assert math.isclose(hit_pt[2], 10.0, abs_tol=1e-3)


def test_measurement_tool_live_slicing():
    """Verify MeasurementTool vertex snapping respects clip plane and snaps to cap geometry."""
    box = BoxModel(20.0, 20.0, 20.0)
    box.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    cam = FlyingCamera(
        eye=np.array([10.0, -100.0, 10.0], dtype=np.float32),
        target=np.array([10.0, 10.0, 10.0], dtype=np.float32),
    )

    tool = MeasurementTool()
    clip_plane = (np.array([0.0, 0.0, 1.0], dtype=np.float32), 10.0)
    cap_triangles = np.array([
        [[0.0, 0.0, 10.0], [20.0, 0.0, 10.0], [10.0, 20.0, 10.0]]
    ], dtype=np.float32)
    cap_vertices = np.array([[10.0, 10.0, 10.0]], dtype=np.float32)

    tool.set_clip_plane(
        clip_plane=clip_plane,
        enabled=True,
        cap=True,
        cap_triangles=cap_triangles,
        cap_vertices=cap_vertices,
    )

    # Vertices with Z > 10.0 are clipped and must not be snapped
    verts = box.get_vertices()
    top_verts = [v for v in verts if v[2] > 10.0]
    for tv in top_verts:
        s_pts, _, _ = cam.project_points(tv[np.newaxis, :], 800, 600)
        sx, sy = float(s_pts[0, 0]), float(s_pts[0, 1])
        snapped, is_v = tool.snap_to_vertex((sx, sy), cam, 800, 600, box, pixel_threshold=5.0)
        if snapped is not None:
            assert snapped[2] <= 10.0 + 1e-4

    # Cap perimeter vertex (10, 10, 10) should snap successfully
    s_cap, _, _ = cam.project_points(cap_vertices, 800, 600)
    sx_c, sy_c = float(s_cap[0, 0]), float(s_cap[0, 1])
    snapped_cap, is_cap_v = tool.snap_to_vertex((sx_c, sy_c), cam, 800, 600, box, pixel_threshold=15.0)
    assert is_cap_v is True
    assert snapped_cap is not None
    np.testing.assert_allclose(snapped_cap, [10.0, 10.0, 10.0], atol=1e-3)


def test_scratchpad_live_slicing():
    """Verify SceneScratchpad drawing raycasts to cap geometry or penetrates interior cavity when uncapped."""
    from cad.core.spatial.raycast import compute_section_cap_geometry

    scratchpad = SceneScratchpad()
    box = BoxModel(20.0, 20.0, 20.0)
    box.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    group = ObjectGroup("Root")
    group.add(box)

    cam = FlyingCamera(
        eye=np.array([0.0, -10.0, 40.0], dtype=np.float32),
        target=np.array([0.0, 0.0, 10.0], dtype=np.float32),
    )

    clip_plane = (np.array([0.0, 0.0, 1.0], dtype=np.float32), 10.0)
    cap_res = compute_section_cap_geometry(group, clip_plane=clip_plane)
    assert cap_res is not None
    v0, v1, v2, cap_verts, cap_faces = cap_res
    cap_tris = (v0, v1, v2)

    # 1. With capping: drawing hits the cap surface at Z = 10.0 (with slight anti-z-fighting offset towards camera)
    scratchpad.set_clip_plane(clip_plane, enabled=True, cap=True, cap_triangles=cap_tris)
    hit_pt = scratchpad.raycast_screen_to_scene(
        camera=cam,
        screen_x=400.0,
        screen_y=300.0,
        view_width=800.0,
        view_height=600.0,
        model=group,
    )
    assert hit_pt is not None
    assert math.isclose(hit_pt[2], 10.0, abs_tol=0.1)

    # 2. Without capping: drawing penetrates inside the sliced volume and hits bottom face at Z = 0.0
    scratchpad.set_clip_plane(clip_plane, enabled=True, cap=False, cap_triangles=None)
    hit_pt_inside = scratchpad.raycast_screen_to_scene(
        camera=cam,
        screen_x=400.0,
        screen_y=300.0,
        view_width=800.0,
        view_height=600.0,
        model=group,
    )
    assert hit_pt_inside is not None
    assert math.isclose(hit_pt_inside[2], 0.0, abs_tol=0.1)


def test_selection_highlight_modes_and_badge_toggle():
    """Verify AABB Box, Silhouette contour, Corner Brackets, Origin Halo, None, and Name Tag toggle."""
    from unittest.mock import MagicMock, patch
    from cad.core.geometry.bone import Bone
    from cad.core.rendering.preview import PreviewRenderer

    box = BoxModel(20.0, 20.0, 20.0, name="Cube")
    bone = Bone.from_points("Hand_L", [0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
    cam = FlyingCamera(eye=[50.0, -50.0, 40.0], target=[0.0, 0.0, 0.0])

    renderer = PreviewRenderer(camera=cam, width=800, height=600, use_opengl=False)
    renderer.select_by_object(box)

    mock_dpg = MagicMock()
    mock_dpg.does_item_exist.return_value = True

    with patch("cad.core.rendering.preview.dpg", mock_dpg):
        # 1. Default AABB Box: 12 cube edges + 1 badge stem = 13 draw_line calls
        assert renderer.show_selection_aabb is True
        renderer.draw_selection_highlight(0.0, 0.0)
        assert mock_dpg.draw_line.call_count == 13
        assert mock_dpg.draw_rectangle.call_count == 1

        # 2. Switching show_selection_aabb = False switches to Silhouette (6 outer contour edges x 2 glow+rim + 1 stem = 13)
        mock_dpg.reset_mock()
        renderer.show_selection_aabb = False
        assert renderer.selection_highlight_mode == "Silhouette"
        renderer.draw_selection_highlight(0.0, 0.0)
        # Welded cube viewed from corner has 6 silhouette edges (x2 lines = 12) + 1 badge stem = 13 (zero internal diagonals!)
        assert mock_dpg.draw_line.call_count == 13
        assert mock_dpg.draw_circle.call_count == 0

        # 3. Corner Brackets: 8 corners x 3 ticks = 24 + 1 stem = 25 lines
        mock_dpg.reset_mock()
        renderer.selection_highlight_mode = "Corner Brackets"
        renderer.draw_selection_highlight(0.0, 0.0)
        assert mock_dpg.draw_line.call_count == 25

        # 4. Origin Halo + hidden Name Tag: 3 circles, 0 lines, 0 badge rectangles
        mock_dpg.reset_mock()
        renderer.selection_highlight_mode = "Origin Halo"
        renderer.show_selection_badge = False
        renderer.draw_selection_highlight(0.0, 0.0)
        assert mock_dpg.draw_line.call_count == 0
        assert mock_dpg.draw_rectangle.call_count == 0
        assert mock_dpg.draw_circle.call_count == 3

        # 5. None mode + hidden Name Tag draws nothing
        mock_dpg.reset_mock()
        renderer.selection_highlight_mode = "None"
        renderer.draw_selection_highlight(0.0, 0.0)
        assert mock_dpg.draw_line.call_count == 0
        assert mock_dpg.draw_circle.call_count == 0
        assert mock_dpg.draw_rectangle.call_count == 0

        # 6. Silhouette on a Bone draws a clean joint halo ring (no AABB box!)
        mock_dpg.reset_mock()
        renderer.select_by_object(bone)
        renderer.selection_highlight_mode = "Silhouette"
        renderer.draw_selection_highlight(0.0, 0.0)
        assert mock_dpg.draw_line.call_count == 0
        assert mock_dpg.draw_circle.call_count == 3




def test_gizmo_rotate_scale_and_snap():
    from cad.core.primitives import BoxModel
    from cad.core.rendering.camera import FlyingCamera
    from cad.core.rendering.gizmo import GizmoMode, GizmoSpace, TransformGizmo

    cam = FlyingCamera()
    cam.reset_view(center=np.array([0.0, 0.0, 0.0], dtype=np.float32), extent=50.0)
    box = BoxModel(10.0, 10.0, 10.0, name="GizmoBox")

    gizmo = TransformGizmo(mode=GizmoMode.ROTATE, space=GizmoSpace.LOCAL)
    gizmo.snap_enabled = True
    gizmo.snap_step_rotate_deg = 15.0
    gizmo.snap_step_scale = 0.25
    assert gizmo.snap_step_rotate_deg == 15.0
    assert gizmo.get_target_world_position(None).shape == (3,)

    gizmo.active_handle = "X"
    gizmo.is_dragging = True
    gizmo.drag_start_screen = (320.0, 240.0)
    gizmo.initial_obj_pos = box.position.copy()
    gizmo.initial_obj_rot = box.rotation.copy()
    gizmo.initial_obj_scale = box.scale.copy()
    gizmo.initial_axes = (np.array([1, 0, 0], dtype=np.float32), np.array([0, 1, 0], dtype=np.float32), np.array([0, 0, 1], dtype=np.float32))
    gizmo.initial_angle = 0.0
    fb = gizmo.on_mouse_drag((360.0, 200.0), box, cam, 640, 480)
    assert isinstance(fb, dict)
    gizmo.on_mouse_up()

    gizmo.mode = GizmoMode.SCALE
    for handle in ("CENTER", "X"):
        gizmo.active_handle = handle
        gizmo.is_dragging = True
        gizmo.drag_start_screen = (320.0, 240.0)
        gizmo.initial_obj_pos = box.position.copy()
        gizmo.initial_obj_rot = box.rotation.copy()
        gizmo.initial_obj_scale = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        gizmo.initial_axes = (np.array([1, 0, 0], dtype=np.float32), np.array([0, 1, 0], dtype=np.float32), np.array([0, 0, 1], dtype=np.float32))
        gizmo.initial_hit_point = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        fb_s = gizmo.on_mouse_drag((380.0, 240.0), box, cam, 640, 480)
        assert isinstance(fb_s, dict)
        gizmo.on_mouse_up()
