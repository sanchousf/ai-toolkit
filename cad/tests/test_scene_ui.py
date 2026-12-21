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
