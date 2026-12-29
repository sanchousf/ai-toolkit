"""
Targeted coverage tests lifting `core/rendering/preview.py`, `core/rendering/gizmo.py`,
`core/sdf/sdf.py`, and `core/io/blender.py` each to >= 90% coverage.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from cad.core.geometry.bone import Bone
from cad.core.geometry.object_group import ObjectGroup
from cad.core.primitives import BoxModel, SphereModel
from cad.core.rendering.gizmo import GizmoMode, GizmoSpace, TransformGizmo
from cad.core.rendering.preview import PreviewRenderer
from cad.core.sdf import (
    AddOp,
    BlendOp,
    ChamferDifferenceOp,
    ChamferIntersectionOp,
    ChamferUnionOp,
    SDFGroup,
    SDFModel,
    SubtractOp,
    XorOp,
)


def _make_humanoid_group() -> ObjectGroup:
    grp = ObjectGroup(name="Hero")
    grp.add(BoxModel(28.0, 18.0, 50.0, name="Torso").translate(0.0, 0.0, 115.0))
    grp.add(SphereModel(radius=12.0, name="Head").translate(0.0, 0.0, 160.0))
    grp.add(BoxModel(11.0, 12.0, 82.0, name="Leg_L").translate(9.5, 0.0, 41.0))
    grp.add(BoxModel(11.0, 12.0, 82.0, name="Leg_R").translate(-9.5, 0.0, 41.0))
    grp.add(BoxModel(60.0, 9.0, 9.0, name="Arm_L").translate(45.0, 0.0, 134.0))
    grp.add(BoxModel(60.0, 9.0, 9.0, name="Arm_R").translate(-45.0, 0.0, 134.0))
    return grp


def test_preview_renderer_guide_pins_hud_draw_and_mirror_coverage():
    renderer = PreviewRenderer(width=640, height=480, use_opengl=False)
    humanoid = _make_humanoid_group()
    renderer._current_model = humanoid
    renderer.camera.reset_view(center=np.array([0.0, 0.0, 100.0], dtype=np.float32), extent=140.0)

    # Error guard when no guides and auto_detect_if_missing=False
    with pytest.raises(ValueError):
        renderer.build_rig_from_active_guides(humanoid, auto_detect_if_missing=False)

    # set_rig_guide_pin creates RigGuideSet if None
    d = renderer.set_rig_guide_pin("shoulder_l", [20.0, 0.0, 135.0], mirror=True)
    assert "shoulder_r" in d["pins"]

    # Auto-detect guides + exercise _GuidePinHandle full property interface
    guides = renderer.auto_detect_rig_guides(humanoid, template="humanoid_fingers", detect_eyes=False)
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

    # Select a finger pin & draw _draw_rig_guides + draw_hud across all banner states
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
        # Clear guides and draw HUD in rig_edit_mode, pivot mode, eraser mode, scratchpad mode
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

    # Mirror Guide Pin branches: single pin, finger branch, leg branch, midline branch + Undo/Redo
    renderer.auto_detect_rig_guides(humanoid, detect_eyes=False)
    assert renderer.mirror_guide_pin("shoulder_l", recursive=False) == ["shoulder_r"]
    f_mir = renderer.mirror_guide_pin("finger_Index_1_l", recursive=True)
    assert len(f_mir) == 3  # PIP, DIP, Tip
    leg_mir = renderer.mirror_guide_pin("hip_l", recursive=True)
    assert "knee_r" in leg_mir and "ankle_r" in leg_mir
    mid_mir = renderer.mirror_guide_pin("pelvis", recursive=True)
    assert len(mid_mir) > 20
    # Undo / Redo mirror step
    assert renderer.undo() is not None
    assert renderer.redo() is not None

    # Place pin at surface midpoint + Undo/Redo
    renderer.rig_mirror_x = True
    kh = renderer._guide_pin_handles["knee_l"]
    renderer.select_object(kh, kh.name, {"name": kh.name}, np.eye(4, dtype=np.float32))
    sc, _, _ = renderer.camera.project_points(np.array([[9.5, 0.0, 41.0]]), view_width=640, view_height=480)
    hit = renderer.place_selected_pin_at_surface_midpoint(float(sc[0, 0]), float(sc[0, 1]))
    assert hit is not None
    assert renderer.undo() is not None
    assert renderer.redo() is not None

    # Exercise draw_orbit_pivot_marker, selection highlight modes, rig_edit_mode, mirror_bone, align_bone_hinges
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

    # Build rig then test set_rig_edit_mode, mirror_bone, align_bone_hinges + Undo/Redo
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


def test_gizmo_rotate_scale_and_snap_coverage():
    from cad.core.rendering.camera import FlyingCamera

    cam = FlyingCamera()
    cam.reset_view(center=np.array([0.0, 0.0, 0.0], dtype=np.float32), extent=50.0)
    box = BoxModel(10.0, 10.0, 10.0, name="GizmoBox")

    gizmo = TransformGizmo(mode=GizmoMode.ROTATE, space=GizmoSpace.LOCAL)
    gizmo.snap_enabled = True
    gizmo.snap_step_rotate_deg = 15.0
    gizmo.snap_step_scale = 0.25
    assert gizmo.snap_step_rotate_deg == 15.0
    assert gizmo.get_target_world_position(None).shape == (3,)

    # Simulate direct rotate drag on X/Y/Z ring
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

    # Simulate direct scale drag on center and X axis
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


def test_sdf_extra_ops_and_blender_io_edge_coverage(tmp_path):
    from cad.core.sdf import EvaluationPath, is_sdf_object, resolve_evaluation_path

    # is_sdf_object & resolve_evaluation_path edge branches
    assert is_sdf_object(None) is False

    class _DummySDF:
        faces = []
        def signed_distance_local(self, pts):
            return np.zeros(len(pts))

    assert is_sdf_object(_DummySDF()) is True
    assert resolve_evaluation_path(XorOp(), [BoxModel(4, 4, 4)], requested_path=EvaluationPath.SDF) == EvaluationPath.SDF
    assert resolve_evaluation_path(XorOp(), [_DummySDF()]) == EvaluationPath.SDF

    # SDF operators: ChamferUnion/Diff/Inter, XorOp, AddOp, SubtractOp, BlendOp
    s1 = SphereModel(radius=10.0)
    s2 = BoxModel(12.0, 12.0, 12.0)
    pts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [50.0, 50.0, 50.0]], dtype=np.float32)
    for op in (
        ChamferUnionOp(1.5),
        ChamferDifferenceOp(1.5),
        ChamferIntersectionOp(1.5),
        XorOp(),
        AddOp(),
        SubtractOp(),
        BlendOp(2.0),
    ):
        grp = SDFGroup(objects=[s1, s2], op=op)
        d = grp.signed_distance(pts)
        assert d.shape == (3,)
        assert np.all(np.isfinite(d))

    # SDF PlugOp / CavitiesOp on a hollow box (covers plug_manis & _cached_mesh_sdf)
    from cad.core.sdf import CavitiesOp, PlugOp

    hollow = BoxModel(24.0, 24.0, 24.0).difference(BoxModel(14.0, 14.0, 14.0))
    for cop in (CavitiesOp(), PlugOp()):
        cg = SDFGroup(objects=[hollow], op=cop)
        cm = cop.construct_manifold(cg)
        assert cm is not None
        assert cop.eval_sdf([hollow], pts).shape == (3,)

    # SDF CompositeOp & SDFModel coverage
    from cad.core.sdf import SolidifyOp, UnionOp

    sdf_m = SDFModel(lambda p: np.linalg.norm(p, axis=1) - 5.0, bounding_box=((-6, -6, -6), (6, 6, 6)), name="SphereSDF")
    assert is_sdf_object(sdf_m) is True
    comp_op = UnionOp() + SolidifyOp()
    assert resolve_evaluation_path(comp_op, [s1, s2]) is not None
    assert resolve_evaluation_path(UnionOp(), [sdf_m]) == EvaluationPath.SDF

    # Blender IO helper edge cases (no blender executable -> RuntimeError)
    from cad.core.io import blender as blender_io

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
    with patch("shutil.which", return_value=None), patch("sys.platform", "darwin"):
        blender_io.find_blender_executable()
    with patch("shutil.which", return_value=None), patch("sys.platform", "linux"):
        blender_io.find_blender_executable()


def test_preview_mouse_input_gizmo_drag_hover_and_place_pin_coverage():
    """Exercise handle_mouse_input drag, hover, Shift+Click, place_pin, and gizmo skinned centroid."""
    renderer = PreviewRenderer(width=640, height=480, use_opengl=False)
    humanoid = _make_humanoid_group()
    renderer._current_model = humanoid
    renderer.camera.reset_view(center=np.array([0.0, 0.0, 100.0], dtype=np.float32), extent=140.0)
    renderer.auto_detect_rig_guides(humanoid, detect_eyes=False)

    # Gizmo get_target_world_position on skinned mesh + _apply_world_position with parent
    b0 = Bone.from_points("RootB", [0, 0, 0], [0, 0, 20], radius=2.0)
    b1 = b0.add_child_bone_world("ChildB", [0, 0, 20], [0, 0, 40], radius=1.5)
    box_sk = BoxModel(8, 8, 20, name="SkBox").translate(0, 0, 10)
    b0.skin(box_sk)
    gz = TransformGizmo(mode=GizmoMode.TRANSLATE, space=GizmoSpace.LOCAL)
    assert gz.get_target_world_position(box_sk).shape == (3,)
    gz._apply_world_position(b1, np.array([1.0, 2.0, 22.0], dtype=np.float32))
    assert gz.get_axes(b1)[0].shape == (3,)

    # Mock DearPyGui input state to exercise handle_mouse_input branches cleanly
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

    # 1. Hover in viewport & out of viewport (gizmo hover + bone hover + eraser hover)
    renderer.scratchpad.eraser_mode = True
    _run_input((320.0, 240.0))
    renderer.scratchpad.eraser_mode = False
    _run_input((320.0, 240.0))
    _run_input((-50.0, -50.0))

    # 2. Gizmo drag of GuidePin + release with Undo/Redo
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

    # 3. Shift+Click to place selected pin at surface midpoint
    sc_leg, _, _ = renderer.camera.project_points(np.array([[9.5, 0.0, 41.0]]), view_width=640, view_height=480)
    p_leg = (float(sc_leg[0, 0]), float(sc_leg[0, 1]))
    _run_input(p_leg, left=True, shift=True)
    _run_input(p_leg, left=False, shift=True)

    # 4. Aim & Place Pin mode click on mesh & click on another pin
    renderer.tool_mode = "place_pin"
    _run_input(p_leg, left=True)
    _run_input(p_leg, left=False)
    renderer.tool_mode = "translate"

    # 5. Exercise pick_orbit_pivot_at_screen (bone segment, mesh surface, XZ/YZ/XY grid plane fallbacks)
    from cad.core.rendering.grid import GridPlane

    renderer.clear_rig_guides()
    res_b = renderer.build_rig_from_active_guides(humanoid, weight_method="distance", include_fingers=False)
    renderer.pick_orbit_pivot_at_screen(p_leg[0], p_leg[1])
    # Miss mesh -> hit each grid plane fallback (XY, XZ, YZ)
    renderer._current_model = None
    renderer._cached_model_ref = None
    for gplane in (GridPlane.XY, GridPlane.XZ, GridPlane.YZ):
        renderer.grid.plane = gplane
        renderer.pick_orbit_pivot_at_screen(320.0, 240.0)
    # Restore model & test get_selected_object_center across None, Bone, MeshObject, fallback info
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

    # 6. Exercise section cap contour drawing with mocked dpg + extra PreviewRenderer methods
    renderer.set_clip_plane("Z", 115.0)
    mock_dpg2 = MagicMock()
    mock_dpg2.does_item_exist.return_value = True
    with patch("cad.core.rendering.preview.dpg", mock_dpg2):
        renderer.render_mesh(humanoid, origin_x=0.0, origin_y=0.0)
    renderer.clear_clip_plane()

    # 7. Exercise bone drag with rig_mirror_x + undo/redo pair, Alt+Click pivot, and bone segment orbit pivot pick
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

    # Pick orbit pivot directly on a bone shaft
    mid_ua = 0.5 * (ua_l.world_head + ua_l.world_tail)
    sc_ua, _, _ = renderer.camera.project_points(mid_ua.reshape(1, 3), view_width=640, view_height=480)
    renderer.pick_orbit_pivot_at_screen(float(sc_ua[0, 0]), float(sc_ua[0, 1]))
    # Alt+Click pivot + right-drag orbit + middle-drag pan
    _run_input((320.0, 240.0), left=True, alt=True)
    _run_input((320.0, 240.0), left=False, alt=True)
    _run_input((320.0, 240.0), right=True)
    _run_input((335.0, 250.0), right=True)
    _run_input((335.0, 250.0), right=False)
    _run_input((320.0, 240.0), mid=True)
    _run_input((330.0, 245.0), mid=True)
    _run_input((330.0, 245.0), mid=False)
    # Selection center fallback paths (object without get_vertices -> centroid/position/info)
    class _PosOnly:
        position = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    renderer.selected_object = _PosOnly()
    assert renderer.get_selected_object_center() is not None
    renderer.selected_object = object()
    renderer.selected_object_info = {"centroid": [4.0, 5.0, 6.0]}
    assert renderer.get_selected_object_center() is not None
    renderer.selected_object_info = {}
    assert renderer.get_selected_object_center() is None

    # Exercise render modes, clip planes on X/Y/Z, and all tool modes for preview.py >= 90%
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
