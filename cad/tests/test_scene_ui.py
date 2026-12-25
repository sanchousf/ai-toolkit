"""Unit tests for the declarative, sandbox-safe SceneUI wrapper and host renderer."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch
import pytest

from cad.scene import BaseScene, BoxModel, EmptyScene, ErrorScene, SceneUI
from cad.viewer.scene.ui_renderer import render_scene_ui


class DemoDeclarativeScene(BaseScene):
    name = "Demo Declarative"

    def __init__(self) -> None:
        super().__init__()
        self.width = 40.0
        self.segments = 16
        self.hollow = False
        self.style = "Round"
        self.label_text = "Part"
        self.tint = (100, 150, 200, 255)
        self.action_log: list[str] = []
        self.model = self.construct_model()

    def construct_model(self):
        return BoxModel(length=self.width, width=20.0, height=10.0)

    def setup_ui(self, ui: SceneUI) -> None:
        with ui.section("Dimensions", default_open=True):
            ui.slider_float("width", label="Width (mm)", min=10.0, max=200.0, tooltip="Main width")
            ui.slider_int("segments", label="Segments", min=4, max=64)
            ui.drag_float("offset", label="Offset", default=1.5, min=-10.0, max=10.0)
            ui.drag_int("count", label="Count", default=2, min=1, max=10)
            with ui.group(horizontal=True):
                ui.checkbox("hollow", label="Hollow")
                ui.combo("style", items=["Round", "Hex", "Square"], label="Style")
            ui.input_text("label_text", label="Label")
            ui.color_edit("tint", label="Tint")
        ui.separator()
        ui.spacer(height=6)
        ui.text("Actions:", color=(200, 220, 255, 255))
        ui.button("reset", label="Reset", action=lambda: self.action_log.append("reset"))
        ui.async_button("rebuild", label="Rebuild", busy_label="Building {percent}%")

    def on_action(self, action_key: str):
        self.action_log.append(action_key)
        return self.construct_model()


def test_scene_ui_json_serialization_and_validation():
    scene = DemoDeclarativeScene()
    spec = scene.build_ui_spec()

    # Must be 100% JSON serializable (no callables, no DPG objects)
    raw = json.dumps(spec)
    parsed = json.loads(raw)

    validated = SceneUI.validate_spec(parsed)
    assert validated["version"] == 1
    assert "width" in validated["params"]
    assert validated["params"]["width"]["default"] == 40.0
    assert validated["params"]["hollow"]["default"] is False
    assert validated["params"]["style"]["default"] == "Round"
    assert "reset" in validated["actions"]
    assert "rebuild" in validated["actions"]


def test_scene_ui_validation_rejects_invalid_specs():
    with pytest.raises(ValueError):
        SceneUI.validate_spec("not a dict")
    with pytest.raises(ValueError):
        SceneUI.validate_spec({"version": 999, "controls": []})
    with pytest.raises(ValueError):
        SceneUI.validate_spec({"version": 1, "controls": [{"type": "exec_shell", "key": "x"}]})
    with pytest.raises(ValueError):
        SceneUI.validate_spec({"version": 1, "controls": [{"type": "slider_float", "key": ""}]})


def test_scene_ui_param_coercion_and_apply_params():
    scene = DemoDeclarativeScene()
    scene.build_ui_spec()

    # Clamping float beyond max
    scene.apply_params({"width": 999.0, "segments": 2, "hollow": "true", "style": "Hex"}, rebuild=True)
    assert scene.width == 200.0
    assert scene.segments == 4
    assert scene.hollow is True
    assert scene.style == "Hex"

    # Invalid combo option raises
    with pytest.raises(ValueError):
        scene.apply_params({"style": "Triangle"})

    # Actions
    scene.invoke_action("reset")
    assert "reset" in scene.action_log


def test_button_without_callback_is_noop():
    class NoOpButtonScene(BaseScene):
        def __init__(self):
            super().__init__()
            self.builds = 0
            self.model = self.construct_model()

        def construct_model(self):
            self.builds += 1
            return BoxModel(10.0, 10.0, 10.0)

        def setup_ui(self, ui: SceneUI) -> None:
            ui.button("idle_btn", label="Idle")
            ui.async_button("idle_async", label="Idle Async")
            ui.async_button("explicit_rebuild", label="Rebuild", action=self.construct_model)

    scene = NoOpButtonScene()
    scene.build_ui_spec()
    assert scene.builds == 1

    assert scene.invoke_action("idle_btn") is None
    assert scene.invoke_action("idle_async") is None
    assert scene.builds == 1

    rebuilt = scene.invoke_action("explicit_rebuild")
    assert rebuilt is not None
    assert scene.builds == 2


def test_empty_and_error_scene_use_declarative_ui():
    empty = EmptyScene()
    assert empty._uses_declarative_ui() is True
    spec_e = empty.build_ui_spec()
    assert len(spec_e["controls"]) >= 1

    err = ErrorScene(scene_name="Broken", error=RuntimeError("Boom"), traceback_str="Traceback...")
    assert err._uses_declarative_ui() is True
    spec_err = err.build_ui_spec()
    assert any(c.get("type") == "section" for c in spec_err["controls"])


def test_render_scene_ui_host_widgets_and_callbacks():
    scene = DemoDeclarativeScene()
    spec = scene.build_ui_spec()

    param_events = []
    action_events = []

    mock_dpg = MagicMock()
    mock_dpg.does_item_exist.return_value = True
    mock_dpg.add_slider_float.return_value = 101
    mock_dpg.add_button.return_value = 202

    with patch("cad.viewer.scene.ui_renderer.dpg", mock_dpg):
        items = render_scene_ui(
            spec,
            "group_scene_controls",
            on_param_change=lambda k, v, r: param_events.append((k, v, r)),
            on_action=lambda k: action_events.append(k),
        )

    assert "width" in items
    assert "reset" in items
    assert "rebuild" in items
    mock_dpg.add_collapsing_header.assert_called()
    mock_dpg.add_slider_float.assert_called()
    mock_dpg.add_checkbox.assert_called()
    mock_dpg.add_combo.assert_called()

    # Trigger slider callback and verify coercion + forwarding
    slider_cb = mock_dpg.add_slider_float.call_args.kwargs["callback"]
    slider_cb(101, 500.0, "width")
    assert param_events[-1] == ("width", 200.0, True)

    # Trigger button callback
    btn_cb = mock_dpg.add_button.call_args_list[0].kwargs["callback"]
    btn_cb(202, None, "reset")
    assert action_events == ["reset"]


def test_interactive_slider_modifications():
    """Test SceneUI slider/param modifications, transforms, and scene switching headlessly."""
    import dearpygui.dearpygui as dpg
    import numpy as np
    from cad.scenes.test import TestScene
    from cad.view import SceneViewerApp

    with patch("dearpygui.dearpygui.create_viewport"), \
         patch("dearpygui.dearpygui.setup_dearpygui"), \
         patch("dearpygui.dearpygui.show_viewport"), \
         patch("dearpygui.dearpygui.render_dearpygui_frame"):

        app = SceneViewerApp(window_width=1000, window_height=700)
        try:
            app.setup_ui()

            test_scene_key = next(
                (k for k in app.scene_names if "test" in k.lower() or "primitives" in k.lower()),
                app.scene_names[0],
            )
            app.on_scene_changed("combo_scene_select", test_scene_key, None)

            scene = app.active_scene
            assert scene is not None

            # Switch to sphere via declarative SceneUI params
            scene.apply_params({"current_type": "Sphere"}, rebuild=True)
            assert scene.get_params()["current_type"] == "Sphere"

            # Simulate slider drag events via apply_params
            scene.apply_params({"sphere_rad": 30.0}, rebuild=True)
            assert abs(scene.get_model().bounding_box[2][0] - 60.0) < 1e-2

            scene.apply_params({"sphere_rings": 24, "sphere_sectors": 32}, rebuild=True)

            # Test Transform Sliders (Position, Rotation, Scale)
            scene.apply_params({"trans_pos_x": 15.0}, rebuild=True)
            assert np.allclose(scene.get_model().position, [15.0, 0.0, 0.0])

            scene.apply_params({"trans_rot_z": 45.0}, rebuild=True)
            assert np.allclose(scene.get_model().euler_angles[2], 45.0, atol=1e-2)

            scene.apply_params({"trans_scale_x": 2.0}, rebuild=True)
            assert np.allclose(scene.get_model().scale, [2.0, 2.0, 2.0])

            scene.invoke_action("reset_transform")
            assert np.allclose(scene.get_model().position, [0.0, 0.0, 0.0])
            assert np.allclose(scene.get_model().scale, [1.0, 1.0, 1.0])

            # Render a few frames
            for _ in range(5):
                app.renderer.update_and_render(scene.get_model())
                dpg.render_dearpygui_frame()

            # Switch through all other primitives and modify their parameters
            for ptype in TestScene.PRIMITIVE_TYPES:
                scene.apply_params({"current_type": ptype}, rebuild=True)
                app.renderer.update_and_render(scene.get_model())
                dpg.render_dearpygui_frame()

            # Switch scenes in viewer
            for scene_name in app.scene_names:
                app.on_scene_changed("combo_scene_select", scene_name, None)
                app.renderer.update_and_render(app.active_scene.get_model())
                dpg.render_dearpygui_frame()
        finally:
            if hasattr(app, "bridge"):
                app.bridge.stop()
            dpg.destroy_context()


def test_scene_ui_validation_and_coercion_edge_cases():
    from cad.scene.ui import MAX_NESTING_DEPTH, MAX_UI_CONTROLS, _sanitize_color

    # Color sanitization: None, RGB -> RGBA, 0..1 floats, invalid length
    assert _sanitize_color(None) is None
    assert _sanitize_color((10, 20, 30)) == [10, 20, 30, 255]
    assert _sanitize_color((0.5, 1.0, 0.0, 1.0)) == [128, 255, 0, 255]
    with pytest.raises(ValueError):
        _sanitize_color((1, 2))

    # Empty keys rejected on all value/action widgets
    ui = SceneUI()
    with pytest.raises(ValueError):
        ui.slider_float("", min=0.0, max=1.0)
    with pytest.raises(ValueError):
        ui.button("   ")
    with pytest.raises(ValueError):
        ui.async_button("")

    # Tooltips & on_change callbacks across widgets
    changes = []
    ui2 = SceneUI()
    with ui2.section("Sec", default_open=True):
        with ui2.group(horizontal=False):
            pass  # empty group for ui_renderer spacer branch
        ui2.slider_float("f", min=0.0, max=10.0, tooltip="f tip", on_change=lambda v: changes.append(v))
        ui2.slider_int("i", min=0, max=10, tooltip="i tip")
        ui2.drag_float("df", min=0.0, max=10.0, tooltip="df tip")
        ui2.drag_int("di", min=0, max=10, tooltip="di tip")
        ui2.checkbox("b", tooltip="b tip")
        ui2.combo("c", items=["A", "B"], tooltip="c tip")
        ui2.input_text("t", tooltip="t tip")
        ui2.color_edit("col", tooltip="col tip")
        ui2.button("btn", tooltip="btn tip")
        ui2.async_button("abtn", tooltip="abtn tip")
    assert "f" in ui2.param_callbacks

    # Nesting depth limit
    ui_deep = SceneUI()
    stack = []
    try:
        for idx in range(MAX_NESTING_DEPTH - 1):
            cm = ui_deep.section(f"S{idx}")
            cm.__enter__()
            stack.append(cm)
        with pytest.raises(ValueError, match="nesting depth"):
            with ui_deep.section("TooDeep"):
                pass
        with pytest.raises(ValueError, match="nesting depth"):
            with ui_deep.group():
                pass
    finally:
        for cm in reversed(stack):
            cm.__exit__(None, None, None)

    # Max controls limit
    ui_many = SceneUI()
    for _ in range(MAX_UI_CONTROLS):
        ui_many.separator()
    with pytest.raises(ValueError, match="maximum"):
        ui_many.separator()

    # validate_spec error branches
    with pytest.raises(ValueError):
        SceneUI.validate_spec({"version": 1, "controls": "bad"})
    with pytest.raises(ValueError):
        SceneUI.validate_spec({"version": 1, "controls": ["not_a_dict"]})
    with pytest.raises(ValueError):
        SceneUI.validate_spec({"version": 1, "controls": [{"type": "section", "children": "bad"}]})
    nested: dict = {"type": "section", "children": []}
    cur = nested
    for _ in range(MAX_NESTING_DEPTH + 1):
        child: dict = {"type": "section", "children": []}
        cur["children"] = [child]
        cur = child
    with pytest.raises(ValueError, match="nesting depth"):
        SceneUI.validate_spec({"version": 1, "controls": [nested]})
    with pytest.raises(ValueError, match="control count"):
        SceneUI.validate_spec({"version": 1, "controls": [{"type": "separator"}] * (MAX_UI_CONTROLS + 1)})

    # coerce_param_value across all types
    assert SceneUI.coerce_param_value({"type": "drag_float", "min": 1.0, "max": 5.0}, 0.0) == 1.0
    assert SceneUI.coerce_param_value({"type": "drag_int", "min": 1, "max": 5}, 9.9) == 5
    assert SceneUI.coerce_param_value({"type": "checkbox"}, "false") is False
    assert SceneUI.coerce_param_value({"type": "checkbox"}, True) is True
    assert SceneUI.coerce_param_value({"type": "input_text"}, 123) == "123"
    assert SceneUI.coerce_param_value({"type": "color_edit"}, (10, 20, 30)) == (10, 20, 30, 255)
    with pytest.raises(ValueError):
        SceneUI.coerce_param_value({"type": "color_edit"}, None)
    assert SceneUI.coerce_param_value({"type": "unknown"}, "raw") == "raw"


def test_ui_renderer_async_button_tooltips_and_empty_group():
    import threading
    from cad.viewer.scene.ui_renderer import _attach_tooltip, _format_busy_label

    assert _format_busy_label("{stage} {percent}% ({elapsed:.1f}s)", 0.5, 1.25, "Meshing") == "Meshing 50% (1.2s)"
    assert _format_busy_label("{bad_key}", 0.4, 0.5, "") == "Applying... 40%"

    ui = SceneUI()
    with ui.group(horizontal=False):
        pass  # triggers empty-group spacer branch
    ui.slider_float("x", min=0.0, max=10.0, tooltip="Slider help")
    ui.async_button("rebuild", label="Rebuild", busy_label="Work {percent}% {stage}", tooltip="Async help")
    spec = ui.to_dict()

    done_event = threading.Event()
    completed = []
    progress_seen = []

    def _on_async_action(key, progress_cb):
        progress_cb(0.5, "Halfway")
        progress_seen.append(key)

    def _on_async_complete():
        completed.append(True)
        done_event.set()

    mock_dpg = MagicMock()
    mock_dpg.does_item_exist.return_value = True
    mock_dpg.add_button.return_value = 303
    mock_dpg.get_frame_count.return_value = 10
    mock_dpg.set_frame_callback.side_effect = lambda _frame, fn: fn()

    with patch("cad.viewer.scene.ui_renderer.dpg", mock_dpg):
        _attach_tooltip(1, None)
        _attach_tooltip(1, "Hello")
        items = render_scene_ui(
            spec,
            "root",
            on_async_action=_on_async_action,
            on_async_complete=_on_async_complete,
        )
        assert "rebuild" in items
        mock_dpg.add_spacer.assert_called()

        # Fire async button callback (attached via set_item_callback)
        async_cb = mock_dpg.set_item_callback.call_args.args[1]
        async_cb(303, None, "rebuild")
        assert done_event.wait(timeout=3.0)
        assert progress_seen == ["rebuild"]
        assert completed == [True]

    # Also test fallback to on_action when on_async_action is None and no set_frame_callback
    done2 = threading.Event()
    actions2 = []
    mock_dpg2 = MagicMock()
    mock_dpg2.does_item_exist.return_value = True
    mock_dpg2.add_button.return_value = 404
    del mock_dpg2.set_frame_callback
    with patch("cad.viewer.scene.ui_renderer.dpg", mock_dpg2):
        render_scene_ui(
            spec,
            "root",
            on_action=lambda k: actions2.append(k),
            on_async_complete=lambda: done2.set(),
        )
        async_cb2 = mock_dpg2.set_item_callback.call_args.args[1]
        async_cb2(404, None, "rebuild")
        assert done2.wait(timeout=3.0)
        assert actions2 == ["rebuild"]


def test_scene_ui_reactive_visibility_enabling_and_live_updates():
    """Verify visible_when, enabled_when, disabled, keyed text, progress_bar, and SceneUIHandle.sync()."""
    class ReactiveScene(BaseScene):
        def __init__(self) -> None:
            super().__init__()
            self.shape = "Box"
            self.use_bevel = False
            self.radius = 12.0
            self.bevel_mm = 1.5
            self.model = self.construct_model()

        def construct_model(self):
            return BoxModel(10.0, 10.0, 10.0)

        def setup_ui(self, ui: SceneUI) -> None:
            ui.combo("shape", items=["Box", "Sphere", "Cone"], label="Shape")
            ui.slider_float("radius", label="Radius", min=1.0, max=50.0, visible_when={"shape": ["Sphere", "Cone"]})
            ui.checkbox("use_bevel", label="Use Bevel")
            ui.slider_float("bevel_mm", label="Bevel", min=0.1, max=5.0, enabled_when={"use_bevel": True})
            ui.text("Ready", key="status_readout", color=(180, 220, 255, 255))
            ui.progress_bar("fill_meter", default=0.25, overlay="25%")
            ui.button("locked_btn", label="Locked", disabled=True)
            with ui.section("Advanced", visible_when={"shape": {"$ne": "Box"}, "radius": {"$gte": 10.0}}):
                ui.text("Advanced options")

    scene = ReactiveScene()
    spec = scene.build_ui_spec()
    SceneUI.validate_spec(spec)

    # Condition evaluator checks
    assert SceneUI.evaluate_condition({"shape": "Box"}, {"shape": "Box"}) is True
    assert SceneUI.evaluate_condition({"shape": ["Sphere", "Cone"]}, {"shape": "Box"}) is False
    assert SceneUI.evaluate_condition({"shape": ["Sphere", "Cone"]}, {"shape": "Sphere"}) is True
    assert SceneUI.evaluate_condition({"shape": {"$ne": "Box"}, "radius": {"$gte": 10.0}}, {"shape": "Sphere", "radius": 12.0}) is True
    assert SceneUI.evaluate_condition({"radius": {"$lt": 5.0}}, {"radius": 12.0}) is False
    assert SceneUI.evaluate_condition({"shape": {"$in": ["Box"], "$not_in": ["Cone"]}}, {"shape": "Box"}) is True

    with pytest.raises(ValueError, match="Unsupported condition operator"):
        SceneUI.validate_spec({"version": 1, "controls": [{"type": "text", "content": "x", "visible_when": {"a": {"$bogus": 1}}}]})

    # Render with mock DPG and verify initial & live .sync() updates
    next_id = iter(range(100, 200))
    mock_dpg = MagicMock()
    mock_dpg.does_item_exist.return_value = True
    for method in (
        "add_combo", "add_slider_float", "add_checkbox", "add_text",
        "add_progress_bar", "add_button", "add_collapsing_header",
    ):
        getattr(mock_dpg, method).side_effect = lambda *_a, **_kw: next(next_id)

    with patch("cad.viewer.scene.ui_renderer.dpg", mock_dpg):
        handle = render_scene_ui(spec, "root", initial_params={"shape": "Box", "use_bevel": False, "radius": 12.0})
        assert "radius" in handle and "status_readout" in handle and "fill_meter" in handle
        # Initial state: radius hidden (shape=Box), bevel_mm disabled (use_bevel=False), locked_btn disabled
        mock_dpg.configure_item.assert_any_call(handle["radius"], show=False)
        mock_dpg.configure_item.assert_any_call(handle["bevel_mm"], enabled=False)
        mock_dpg.configure_item.assert_any_call(handle["locked_btn"], enabled=False)

        # Live scene updates
        scene.set_ui_text("status_readout", "Volume: 1234 mm3", color=(100, 255, 140, 255))
        scene.set_ui_progress("fill_meter", 0.75, overlay="75%")
        scene.set_ui_combo_items("shape", ["Box", "Sphere", "Cone", "Torus"], value="Sphere")

        mock_dpg.configure_item.reset_mock()
        mock_dpg.set_value.reset_mock()
        handle.sync(
            {"shape": "Sphere", "use_bevel": True, "radius": 15.0},
            scene.get_ui_updates(),
        )
        mock_dpg.configure_item.assert_any_call(handle["radius"], show=True)
        mock_dpg.configure_item.assert_any_call(handle["bevel_mm"], enabled=True)
        mock_dpg.set_value.assert_any_call(handle["status_readout"], "Volume: 1234 mm3")
        mock_dpg.configure_item.assert_any_call(handle["status_readout"], color=(100, 255, 140, 255))
        mock_dpg.set_value.assert_any_call(handle["fill_meter"], 0.75)
        mock_dpg.configure_item.assert_any_call(handle["fill_meter"], overlay="75%")
        mock_dpg.configure_item.assert_any_call(handle["shape"], items=["Box", "Sphere", "Cone", "Torus"])


def test_sandboxed_scene_live_ui_updates_and_rebuild_over_ipc():
    """Verify live set_ui_text, set_ui_progress, and request_ui_rebuild cross the sandbox worker IPC cleanly."""
    from cad.scene.sandbox.entry import load_sandboxed_scene_from_code

    code = """
from cad.scene import BaseScene, BoxModel, SceneUI

class LiveSandboxUI(BaseScene):
    name = "LiveSandboxUI"
    def __init__(self):
        super().__init__()
        self.size = 10.0
        self.extra_control = False
        self.model = self.construct_model()

    def construct_model(self):
        self.set_ui_text("vol_txt", f"Size: {self.size:.1f} mm")
        self.set_ui_progress("vol_bar", min(1.0, self.size / 100.0), overlay=f"{int(self.size)}%")
        return BoxModel(self.size, self.size, self.size)

    def _toggle_extra(self):
        self.extra_control = True
        self.request_ui_rebuild()
        return self.construct_model()

    def setup_ui(self, ui: SceneUI) -> None:
        ui.slider_float("size", label="Size", min=5.0, max=100.0)
        ui.text("Size: 10.0 mm", key="vol_txt")
        ui.progress_bar("vol_bar", default=0.1, overlay="10%")
        ui.button("add_ctrl", label="Add Extra", action=self._toggle_extra)
        if self.extra_control:
            ui.text("Extra control appeared!", key="extra_txt")
"""
    proxy = load_sandboxed_scene_from_code(code, name="LiveSandboxUI", timeout_s=30.0)
    try:
        # 1. Initial live updates arrived from __init__ -> construct_model()
        init_upds = proxy.get_ui_updates()
        assert init_upds["vol_txt"]["content"] == "Size: 10.0 mm"
        assert abs(init_upds["vol_bar"]["value"] - 0.1) < 1e-6

        # 2. Applying param updates live text + progress_bar across IPC
        proxy.apply_params({"size": 45.0}, rebuild=True)
        upds = proxy.get_ui_updates()
        assert upds["vol_txt"]["content"] == "Size: 45.0 mm"
        assert upds["vol_bar"]["overlay"] == "45%"
        assert proxy.consume_ui_dirty() is False

        # 3. Invoking action with request_ui_rebuild() sends fresh ui_spec across IPC
        proxy.invoke_action("add_ctrl")
        assert proxy.consume_ui_dirty() is True
        new_spec = proxy.get_ui_spec()
        assert any(c.get("key") == "extra_txt" for c in new_spec["controls"])
    finally:
        proxy.close()


def test_scene_ui_v2_widgets_vectors_lists_hierarchy_and_callout():
    """Verify vec2/vec3/drag_floatx/drag_intx, input_float/int, tree_node, tabs, radio_buttons, listbox, selectable, callout, width, indent."""
    class RichPanelScene(BaseScene):
        def __init__(self) -> None:
            super().__init__()
            self.offset_2d = (1.0, 2.0)
            self.position = (0.0, 5.0, 10.0)
            self.grid_res = (16, 16, 8)
            self.tolerance = 0.05
            self.copies = 3
            self.axis = "Z"
            self.preset = "PLA"
            self.part_selected = False
            self.model = self.construct_model()

        def construct_model(self):
            return BoxModel(10.0, 10.0, 10.0)

        def setup_ui(self, ui: SceneUI) -> None:
            ui.callout("All checks nominal.", level="info", title="Status", key="notice_box", width=320)
            with ui.tabs():
                with ui.tab("Transform"):
                    ui.vec2("offset_2d", label="XY Offset", min=-50.0, max=50.0, width=180)
                    ui.vec3("position", label="Position (mm)", min=-100.0, max=100.0, indent=8)
                    ui.drag_intx("grid_res", label="Grid Res", size=3, min=4, max=64)
                    ui.input_float("tolerance", label="Tolerance", min=0.001, max=2.0, step=0.01)
                    ui.input_int("copies", label="Copies", min=1, max=20, step=1)
                with ui.tab("Selection"):
                    ui.radio_buttons("axis", items=["X", "Y", "Z"], label="Axis", horizontal=True)
                    ui.listbox("preset", items=["PLA", "PETG", "ABS"], label="Material", num_items=3, width=200)
                    with ui.tree_node("Parts", default_open=True, indent=4):
                        ui.selectable("part_selected", label="Main Housing")

    scene = RichPanelScene()
    spec = scene.build_ui_spec()
    validated = SceneUI.validate_spec(json.loads(json.dumps(spec)))
    assert validated["version"] == 1

    # Coercion & clamping checks
    scene.apply_params({
        "offset_2d": [99.0, -99.0],
        "position": [10.0, 20.0, 30.0],
        "grid_res": [2, 100, 12],
        "tolerance": 5.0,
        "copies": 0,
        "axis": "X",
        "preset": "PETG",
        "part_selected": "true",
    })
    assert scene.offset_2d == (50.0, -50.0)
    assert scene.position == (10.0, 20.0, 30.0)
    assert scene.grid_res == (4, 64, 12)
    assert scene.tolerance == 2.0
    assert scene.copies == 1
    assert scene.axis == "X"
    assert scene.preset == "PETG"
    assert scene.part_selected is True

    with pytest.raises(ValueError, match="radio_buttons"):
        scene.apply_params({"axis": "W"})
    with pytest.raises(ValueError, match="listbox"):
        scene.apply_params({"preset": "Nylon"})
    with pytest.raises(ValueError, match="Unsupported callout level"):
        SceneUI().callout("hi", level="critical")

    # Render all new widgets via mock DPG and verify live set_ui_callout()
    next_id = iter(range(500, 700))
    mock_dpg = MagicMock()
    mock_dpg.does_item_exist.return_value = True
    for method in (
        "add_child_window", "add_text", "add_tab_bar", "add_tab", "add_drag_floatx",
        "add_drag_intx", "add_input_float", "add_input_int", "add_radio_button",
        "add_listbox", "add_tree_node", "add_selectable", "theme",
    ):
        getattr(mock_dpg, method).side_effect = lambda *_a, **_kw: next(next_id)

    with patch("cad.viewer.scene.ui_renderer.dpg", mock_dpg):
        handle = render_scene_ui(spec, "root")
        for expected_key in (
            "notice_box", "offset_2d", "position", "grid_res",
            "tolerance", "copies", "axis", "preset", "part_selected",
        ):
            assert expected_key in handle
        mock_dpg.add_tab_bar.assert_called_once()
        assert mock_dpg.add_tab.call_count == 2
        mock_dpg.add_tree_node.assert_called_once()
        mock_dpg.add_radio_button.assert_called_once()
        mock_dpg.add_listbox.assert_called_once()
        mock_dpg.add_selectable.assert_called_once()
        mock_dpg.add_input_float.assert_called_once()
        mock_dpg.add_input_int.assert_called_once()
        assert mock_dpg.add_drag_floatx.call_count == 2
        mock_dpg.add_drag_intx.assert_called_once()

        # Live callout update
        scene.set_ui_callout("notice_box", "Overhang detected!", level="warning", title="Warning")
        mock_dpg.set_value.reset_mock()
        handle.sync({}, scene.get_ui_updates())
        mock_dpg.set_value.assert_any_call(handle._callout_items["notice_box"]["text_id"], "Overhang detected!")
        mock_dpg.set_value.assert_any_call(handle._callout_items["notice_box"]["title_id"], "Warning")


def test_scene_ui_safe_file_picker_staging_and_security_guards(tmp_path):
    """Verify ui.file_picker allowlist, executable magic-byte blocking, size cap, and sandboxed staging."""
    from cad.scene.ui import stage_file_for_scene

    # 1. Disallowed / sensitive extensions rejected at UI declaration & validation time
    ui = SceneUI()
    ui.file_picker("logo", label="Logo", extensions=[".svg", ".stl"])
    spec = ui.to_dict()
    SceneUI.validate_spec(spec)

    for bad_ext in (".exe", ".dll", ".py", ".env", ".pem", ".key", ".ps1"):
        with pytest.raises(ValueError, match="not allowed"):
            SceneUI().file_picker("bad", extensions=[bad_ext])

    # 2. Disguised executables (Windows PE 'MZ', Linux ELF, shebang) renamed to .stl are rejected!
    staging = tmp_path / "staged"
    for name, magic in [
        ("fake_pe.stl", b"MZ\x90\x00\x03\x00\x00\x00"),
        ("fake_elf.stl", b"\x7fELF\x02\x01\x01\x00"),
        ("fake_macho.stl", b"\xcf\xfa\xed\xfe\x07\x00\x00\x01"),
        ("fake_sh.txt", b"#!/bin/sh\nrm -rf /\n"),
    ]:
        bad_f = tmp_path / name
        bad_f.write_bytes(magic)
        with pytest.raises(ValueError, match="executable/binary"):
            stage_file_for_scene(bad_f, "logo", dest_dir=staging, allowed_extensions=[".stl", ".txt"])

    # 3. Oversized file is rejected
    big_f = tmp_path / "big.stl"
    big_f.write_bytes(b"solid big\n" + b" " * 1024 + b"endsolid big\n")
    with pytest.raises(ValueError, match="exceeds"):
        stage_file_for_scene(big_f, "logo", dest_dir=staging, allowed_extensions=[".stl"], max_bytes=128)

    # 4. Valid STL stages cleanly without exposing original filename/directory
    good_f = tmp_path / "my_secret_dir_part.stl"
    good_f.write_bytes(b"solid box\nendsolid box\n")
    staged = stage_file_for_scene(good_f, "logo", dest_dir=staging, allowed_extensions=[".stl", ".svg"])
    assert staged.is_file()
    assert staged.parent == staging.resolve()
    assert staged.name == "logo.stl"
    assert staged.read_bytes() == b"solid box\nendsolid box\n"


def test_scene_ui_code_and_callback_driven_flexibility():
    """Verify imperative set_ui_* mutations, keyed containers, on_param_change, and UI-only buttons."""
    from unittest.mock import MagicMock, patch
    from cad.scene.sandbox import load_sandboxed_scene_from_code
    from cad.viewer.scene.ui_renderer import render_scene_ui

    class FlexibleScene(BaseScene):
        name = "Flexible"

        def __init__(self):
            super().__init__()
            self.width = 40.0
            self.bevel = 4.0
            self.material = "PLA"
            self.layers = ["Base"]
            self.rebuilds = 0
            self.model = self.construct_model()

        def construct_model(self):
            self.rebuilds += 1
            return BoxModel(self.width, 20.0, 10.0)

        def setup_ui(self, ui: SceneUI) -> None:
            with ui.section("Dimensions", key="dim_sec", default_open=True):
                ui.slider_float("width", label="Width", min=10.0, max=100.0)
                ui.slider_float("bevel", label="Bevel", min=0.0, max=10.0)
            with ui.group(key="mat_grp"):
                ui.combo("material", items=["PLA", "PETG"], label="Material")
            ui.button("add_layer", label="Add Layer", rebuild=False, action=self._add_layer)
            for idx, layer_name in enumerate(self.layers):
                ui.text(f"Layer {idx + 1}: {layer_name}", key=f"layer_{idx}")

        def on_param_change(self, key: str, value) -> None:
            if key == "width":
                max_bevel = round(float(value) * 0.25, 2)
                self.set_ui_range("bevel", min=0.0, max=max_bevel)
                self.set_ui_label("bevel", f"Bevel (max {max_bevel} mm)")
                self.set_ui_visible("mat_grp", float(value) >= 30.0)
                self.set_ui_enabled("bevel", float(value) >= 20.0)
                self.set_ui_open("dim_sec", True)
                if float(value) >= 80.0:
                    self.set_ui_options("material", ["ABS", "ASA", "PC"], value="ABS")
                    self.set_ui_value("bevel", min(self.bevel, max_bevel))

        def _add_layer(self) -> None:
            self.layers.append(f"Layer_{len(self.layers) + 1}")
            self.request_ui_rebuild()

    scene = FlexibleScene()
    spec = scene.build_ui_spec()
    SceneUI.validate_spec(json.loads(json.dumps(spec)))

    next_id = iter(range(800, 1000))
    mock_dpg = MagicMock()
    mock_dpg.does_item_exist.return_value = True
    for method in (
        "add_collapsing_header", "add_group", "add_slider_float",
        "add_combo", "add_button", "add_text",
    ):
        getattr(mock_dpg, method).side_effect = lambda *_a, **_kw: next(next_id)

    with patch("cad.viewer.scene.ui_renderer.dpg", mock_dpg):
        handle = render_scene_ui(spec, "root")
        assert "dim_sec" in handle
        assert "mat_grp" in handle
        assert handle.action_rebuilds("add_layer") is False

        # Trigger centralized on_param_change hook
        scene.apply_params({"width": 80.0}, rebuild=False)
        assert scene.material == "ABS"
        updates = scene.get_ui_updates()
        assert updates["bevel"]["max"] == 20.0
        assert updates["bevel"]["label"] == "Bevel (max 20.0 mm)"
        assert updates["bevel"]["enabled"] is True
        assert updates["mat_grp"]["visible"] is True
        assert updates["dim_sec"]["open"] is True
        assert updates["material"]["items"] == ["ABS", "ASA", "PC"]

        mock_dpg.configure_item.reset_mock()
        mock_dpg.set_value.reset_mock()
        handle.sync(scene.get_params(), updates)
        mock_dpg.configure_item.assert_any_call(handle["bevel"], min_value=0.0, max_value=20.0)
        mock_dpg.configure_item.assert_any_call(handle["bevel"], label="Bevel (max 20.0 mm)")
        mock_dpg.configure_item.assert_any_call(handle["bevel"], enabled=True)
        mock_dpg.configure_item.assert_any_call(handle["mat_grp"], show=True)
        mock_dpg.configure_item.assert_any_call(handle["material"], items=["ABS", "ASA", "PC"])
        mock_dpg.set_value.assert_any_call(handle["dim_sec"], True)

        # UI-only button triggers structural rebuild without rebuilding 3D model
        prev_rebuilds = scene.rebuilds
        res = scene.invoke_action("add_layer")
        assert res is None
        assert scene.rebuilds == prev_rebuilds
        assert scene.consume_ui_dirty() is True
        new_spec = scene.build_ui_spec()
        assert any(c.get("key") == "layer_1" for c in new_spec["controls"])

    # Also verify UI-only button + imperative set_ui_* across the sandbox IPC boundary!
    code = """
from cad.scene import BaseScene, SceneUI, BoxModel

class DynSandboxScene(BaseScene):
    name = "DynSandbox"
    def __init__(self):
        super().__init__()
        self.count = 1
        self.width = 30.0
        self.model = self.construct_model()
    def construct_model(self):
        return BoxModel(self.width, 10.0, 10.0)
    def setup_ui(self, ui: SceneUI) -> None:
        ui.slider_float("width", label="Width", min=10.0, max=100.0)
        ui.button("bump", label="Bump", rebuild=False, action=self._bump)
        for i in range(self.count):
            ui.text(f"Item {i}", key=f"item_{i}")
    def on_param_change(self, key: str, value) -> None:
        if key == "width":
            self.set_ui_label("bump", f"Bump (w={value:.0f})")
    def _bump(self):
        self.count += 1
        self.request_ui_rebuild()
"""
    proxy = load_sandboxed_scene_from_code(code, name="DynSandbox")
    try:
        proxy.apply_params({"width": 55.0}, rebuild=False)
        assert proxy.get_ui_updates()["bump"]["label"] == "Bump (w=55)"
        res_model = proxy.invoke_action("bump", rebuild=False)
        assert res_model is None
        assert proxy.consume_ui_dirty() is True
        assert any(c.get("key") == "item_1" for c in proxy.get_ui_spec()["controls"])
    finally:
        proxy.close()


def test_scene_ui_custom_hud_screen_world_and_interactive():
    """Verify screen-space hud_panel, 3D world_hud, hud_badge/line/marker, live updates, and hit-testing."""
    from unittest.mock import MagicMock, patch
    import numpy as np
    from cad.scene.sandbox import load_sandboxed_scene_from_code
    from cad.viewer.scene.hud_renderer import SceneHUDManager

    class HUDScene(BaseScene):
        name = "HUD Demo"

        def __init__(self):
            super().__init__()
            self.hole_dia = 8.0
            self.show_dims = True
            self.model = self.construct_model()

        def construct_model(self):
            return BoxModel(40.0, 20.0, 10.0)

        def setup_ui(self, ui: SceneUI) -> None:
            # Sidebar and HUD panels share parameter keys for automatic two-way sync
            ui.input_float("hole_dia", label="Hole Dia (mm)", min=2.0, max=16.0)
            ui.checkbox("show_dims", label="Show Dimensions", rebuild=False)
            ui.button("reset_hole", label="Reset Hole", rebuild=False, action=self._reset_hole)

            # 1. Interactive foldable screen-space HUD panel (anchored top-right)
            with ui.hud_panel("Quick Tweaks", key="quick_hud", anchor="top-right", width=220, collapsible=True):
                ui.checkbox("show_dims", label="Dims", rebuild=False)
                ui.button("reset_hole", label="Reset", rebuild=False, action=self._reset_hole)

            # 2. Interactive foldable 3D world-space HUD pinned to a 3D point on the model
            with ui.world_hud(position=(20.0, 0.0, 10.0), title="Mounting Hole", key="hole_hud", width=200, collapsible=True):
                ui.slider_float("hole_dia", label="Dia", min=2.0, max=16.0)

            # 3. Lightweight screen-space & 3D drawlist annotations
            ui.hud_badge("PLA • 0.2 mm", key="mat_badge", anchor="bottom-left")
            ui.hud_badge("Top Face", key="top_badge", position=(0.0, 0.0, 10.0))
            ui.hud_line(
                (-20.0, -12.0, 0.0),
                (20.0, -12.0, 0.0),
                key="len_dim",
                label="40.0 mm",
                arrow_start=True,
                arrow_end=True,
                visible_when={"show_dims": True},
            )
            ui.hud_marker((0.0, 0.0, 0.0), key="origin_mk", label="Origin")

        def on_param_change(self, key: str, value) -> None:
            if key == "hole_dia":
                self.set_hud_position("hole_hud", (float(value), 0.0, 10.0))
                self.set_ui("len_dim", label=f"Hole {float(value):.1f} mm")

        def _reset_hole(self) -> None:
            self.set_ui_value("hole_dia", 8.0)

    scene = HUDScene()
    spec = scene.build_ui_spec()
    validated = SceneUI.validate_spec(json.loads(json.dumps(spec)))
    assert len(validated["hud"]) == 6
    assert "hole_dia" in validated["params"]
    assert "reset_hole" in validated["actions"]

    # Invalid anchor / vec3 validation
    with pytest.raises(ValueError, match="Unsupported HUD anchor"):
        with SceneUI().hud_panel("Bad", anchor="middle-nowhere"):
            pass
    with pytest.raises(ValueError, match="3 coordinates"):
        SceneUI().hud_marker((1.0, 2.0))

    # Render with mock DPG and verify projection, leader lines, hit-testing, and live position update
    next_id = iter(range(1000, 1200))
    mock_dpg = MagicMock()
    mock_dpg.does_item_exist.return_value = True
    mock_dpg.get_value.return_value = True
    mock_dpg.get_item_rect_size.return_value = [220, 90]
    for method in (
        "add_child_window", "add_collapsing_header", "add_text", "add_separator",
        "add_checkbox", "add_button", "add_slider_float", "theme",
    ):
        getattr(mock_dpg, method).side_effect = lambda *_a, **_kw: next(next_id)

    mock_cam = MagicMock()
    mock_cam.project_points.side_effect = lambda pts, w, h, ox, oy: (
        np.array([[ox + 300.0 + float(p[0]), oy + 200.0 - float(p[2])] for p in pts], dtype=np.float64),
        np.ones(len(pts), dtype=np.float64),
        np.ones(len(pts), dtype=bool),
    )

    mgr = SceneHUDManager()
    with patch("cad.viewer.scene.hud_renderer.dpg", mock_dpg), patch("cad.viewer.scene.ui_renderer.dpg", mock_dpg):
        mgr.build(validated["hud"], viewport_tag="viewport_container", initial_params=scene.get_params())
        assert mgr.has_elements is True
        assert mgr.action_rebuilds("reset_hole") is False

        mgr.update_and_draw(mock_cam, 800.0, 600.0, "vp_draw", 400.0, 0.0)
        # Screen panel at top-right: x = 800 - 220 - 14 = 566, y = 14
        assert mgr.is_point_over_interactive_hud(400.0 + 600.0, 40.0, 400.0, 0.0) is True
        assert mgr.is_point_over_interactive_hud(400.0 + 50.0, 50.0, 400.0, 0.0) is False
        # World HUD leader line, badges, dimension line, arrowheads, and marker drew on drawlist
        assert mock_dpg.draw_line.call_count >= 4
        assert mock_dpg.draw_circle.call_count >= 3
        assert mock_dpg.draw_triangle.call_count == 2
        assert mock_dpg.draw_rectangle.call_count >= 3

        # Live update moves world HUD and updates dimension label
        scene.apply_params({"hole_dia": 12.0}, rebuild=False)
        mgr.sync(scene.get_params(), scene.get_ui_updates())
        world_entry = [p for p in mgr._panels if p["key"] == "hole_hud"][0]
        assert world_entry["position"] == [12.0, 0.0, 10.0]
        dim_entry = [d for d in mgr._draw_items if d["key"] == "len_dim"][0]
        assert dim_entry["label"] == "Hole 12.0 mm"

        # Folding a collapsible HUD header shrinks the panel container itself to 36px
        mock_dpg.get_value.return_value = False
        assert mgr.poll_collapsible_states() is True
        assert all(p["height"] == 36 for p in mgr._panels if p.get("collapsible"))
        mock_dpg.get_value.return_value = True
        assert mgr.poll_collapsible_states() is True
        assert all(p["height"] == p["expanded_height"] for p in mgr._panels if p.get("collapsible"))

        # Verify clear() cleans up floating windows
        mgr.clear()
        assert mgr.has_elements is False

    # Verify HUD spec + set_hud_position traverse the sandbox IPC boundary cleanly
    code = """
from cad.scene import BaseScene, SceneUI, BoxModel

class SandboxedHUDScene(BaseScene):
    name = "SandboxedHUD"
    def __init__(self):
        super().__init__()
        self.height = 10.0
        self.model = self.construct_model()
    def construct_model(self):
        return BoxModel(20.0, 20.0, self.height)
    def setup_ui(self, ui: SceneUI) -> None:
        with ui.world_hud(position=(0.0, 0.0, self.height), title="Top", key="top_hud"):
            ui.slider_float("height", label="H", min=5.0, max=50.0)
    def on_param_change(self, key: str, value) -> None:
        if key == "height":
            self.set_hud_position("top_hud", (0.0, 0.0, float(value)))
"""
    proxy = load_sandboxed_scene_from_code(code, name="SandboxedHUD")
    try:
        assert len(proxy.get_ui_spec().get("hud", [])) == 1
        proxy.apply_params({"height": 25.0}, rebuild=False)
        assert proxy.get_ui_updates()["top_hud"]["position"] == [0.0, 0.0, 25.0]
    finally:
        proxy.close()


def test_scene_ui_same_key_auto_sync_and_type_guard():
    """Verify sharing a parameter key auto-syncs multiple widgets (even different kinds) and rejects incompatible types."""
    from unittest.mock import MagicMock, patch
    from cad.viewer.scene.ui_renderer import render_scene_ui

    ui = SceneUI()
    ui.input_float("length", label="Length (mm)", default=50.0, min=10.0, max=200.0)
    ui.slider_float("length", label="L", default=50.0, min=10.0, max=200.0)
    spec = ui.to_dict()

    # Incompatible value type sharing the same key raises ValueError
    with pytest.raises(ValueError, match="incompatible value types"):
        bad_ui = SceneUI()
        bad_ui.slider_float("flag", default=1.0)
        bad_ui.checkbox("flag", default=True)

    next_id = iter(range(1400, 1500))
    mock_dpg = MagicMock()
    mock_dpg.does_item_exist.return_value = True
    mock_dpg.get_value.return_value = 50.0
    for method in ("add_input_float", "add_slider_float"):
        getattr(mock_dpg, method).side_effect = lambda *_a, **_kw: next(next_id)

    with patch("cad.viewer.scene.ui_renderer.dpg", mock_dpg):
        handle = render_scene_ui(spec, "root")
        assert len(handle._key_items["length"]) == 2
        mock_dpg.set_value.reset_mock()
        handle.sync_param_values({"length": 125.0})
        # Both widget instances (input_float AND slider_float) received set_value(125.0)
        assert mock_dpg.set_value.call_count == 2
        synced_ids = {call.args[0] for call in mock_dpg.set_value.call_args_list}
        assert synced_ids == {entry[1] for entry in handle._key_items["length"]}


def test_scene_ui_draggable_3d_hud_handles_plane_and_rotate():
    """Verify ui.hud_handle 2D multi-param plane drag and 3D rotation drag."""
    from unittest.mock import MagicMock, patch
    import numpy as np
    from cad.viewer.scene.hud_renderer import SceneHUDManager

    ui = SceneUI()
    ui.hud_handle(
        "corner",
        position=(30.0, 20.0, 0.0),
        mode="plane",
        axis=(0.0, 0.0, 1.0),
        u_axis=(1.0, 0.0, 0.0),
        v_axis=(0.0, 1.0, 0.0),
        params={
            "length": {"axis": "u", "scale": 2.0, "min": 20.0, "max": 200.0},
            "width": {"axis": "v", "scale": 2.0, "min": 20.0, "max": 200.0},
        },
        label="Resize",
        shape="diamond",
    )
    ui.hud_handle(
        "rot",
        position=(10.0, 0.0, 0.0),
        mode="rotate",
        axis=(0.0, 0.0, 1.0),
        center=(0.0, 0.0, 0.0),
        params={"angle": {"axis": "angle", "scale": 1.0, "min": -90.0, "max": 90.0}},
        label="Rotate",
        shape="ring",
    )
    spec = SceneUI.validate_spec(json.loads(json.dumps(ui.to_dict())))
    assert len(spec["hud"]) == 2

    # Top-down orthographic-like mock camera: screen (x, y) maps directly to world (x - 400, y - 300, 0)
    mock_cam = MagicMock()
    mock_cam.project_points.side_effect = lambda pts, w, h, ox, oy: (
        np.array([[ox + 400.0 + float(p[0]), oy + 300.0 + float(p[1])] for p in pts], dtype=np.float64),
        np.ones(len(pts), dtype=np.float64),
        np.ones(len(pts), dtype=bool),
    )
    mock_cam.screen_point_to_ray.side_effect = lambda sx, sy, w, h, ox=0.0, oy=0.0: (
        np.array([sx - 400.0, sy - 300.0, 100.0], dtype=np.float64),
        np.array([0.0, 0.0, -1.0], dtype=np.float64),
    )

    received = []
    mock_dpg = MagicMock()
    mock_dpg.does_item_exist.return_value = True

    mgr = SceneHUDManager()
    with patch("cad.viewer.scene.hud_renderer.dpg", mock_dpg):
        mgr.build(
            spec["hud"],
            viewport_tag="viewport_container",
            on_params_change=lambda upd, reb: received.append(dict(upd)),
            initial_params={"length": 60.0, "width": 40.0, "angle": 0.0},
        )
        mgr.update_and_draw(mock_cam, 800.0, 600.0, "vp_draw", 0.0, 0.0)

        # 1. Drag corner handle by (+10, +5) in XY -> length += 20, width += 10 simultaneously!
        assert mgr.on_mouse_hover((430.0, 320.0)) is True
        assert mgr.on_mouse_down((430.0, 320.0), mock_cam, 800.0, 600.0) is True
        assert mgr.is_dragging_handle is True
        assert mgr.on_mouse_drag((440.0, 325.0), mock_cam, 800.0, 600.0) is True
        assert received[-1] == {"length": 80.0, "width": 50.0}
        mgr.on_mouse_up()
        assert mgr.is_dragging_handle is False

        # 2. Drag rotate handle from (10, 0) to (0, 10) around Z -> +90 degrees!
        assert mgr.on_mouse_down((410.0, 300.0), mock_cam, 800.0, 600.0) is True
        assert mgr.on_mouse_drag((400.0, 310.0), mock_cam, 800.0, 600.0) is True
        assert received[-1] == {"angle": 90.0}
        mgr.on_mouse_up()








