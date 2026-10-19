"""
Unit Tests for Headless CAD Validator, Structured JSON Output, Workspace Config & UI Mocking.
"""

import sys
import json
import tempfile
from pathlib import Path
import pytest

try:
    from cad.scene import (
        BaseScene,
        BoxModel,
        headless_ui,
        MockDearPyGui,
        discover_scenes,
    )
    from cad.check import (
        validate_scene,
        validate_all_scenes,
        SceneValidationResult,
        main as check_main,
    )
    from cad.core.config import (
        load_workspace_config,
        resolve_scenes_dir,
        get_default_scene,
        get_printer_bed,
        resolve_scene_and_dir,
        get_bridge_port,
    )
    from cad.core.bridge import CollabBridge
    from cad.view import SceneViewerApp
except (ImportError, ModuleNotFoundError):
    from cad.scene import (
        BaseScene,
        BoxModel,
        headless_ui,
        MockDearPyGui,
        discover_scenes,
    )
    from cad.check import (
        validate_scene,
        validate_all_scenes,
        SceneValidationResult,
        main as check_main,
    )
    from cad.core.config import (
        load_workspace_config,
        resolve_scenes_dir,
        get_default_scene,
        get_printer_bed,
        resolve_scene_and_dir,
        get_bridge_port,
    )
    from cad.core.bridge import CollabBridge
    from cad.view import SceneViewerApp


def test_validate_parametric_scene():
    """Verify cad check runs cleanly on parametric_demo.py."""
    cad_root = Path(__file__).resolve().parent.parent
    scene_file = cad_root / "scenes" / "parametric_demo.py"
    assert scene_file.exists()

    res = validate_scene(scene_file)
    assert res.success is True
    assert res.import_ok is True
    assert res.instantiation_ok is True
    assert res.model_eval_ok is True
    assert res.ui_eval_ok is True
    assert len(res.errors) == 0
    assert res.geometry is not None
    assert res.geometry.triangles > 0
    assert res.geometry.vertices > 0
    assert res.geometry.is_watertight is True
    assert res.geometry.is_manifold is True
    assert len(res.ui_controls) >= 8


def test_validate_scene_json_serialization():
    """Verify validation result converts to pure, valid JSON."""
    cad_root = Path(__file__).resolve().parent.parent
    scene_file = cad_root / "scenes" / "parametric_demo.py"
    res = validate_scene(scene_file)

    json_str = json.dumps(res.to_dict(), indent=2)
    parsed = json.loads(json_str)
    assert parsed["success"] is True
    assert parsed["geometry"]["is_watertight"] is True
    assert parsed["duration_ms"] >= 0.0


def test_validate_scene_param_override():
    """Verify headless parameter override updates dimensions and geometry."""
    cad_root = Path(__file__).resolve().parent.parent
    scene_file = cad_root / "scenes" / "parametric_demo.py"

    res_default = validate_scene(scene_file)
    res_modified = validate_scene(scene_file, params_override={"plate_length": 140.0})

    assert res_modified.success is True
    assert res_modified.geometry.dimensions_mm[0] == 140.0
    assert res_modified.geometry.volume_mm3 > res_default.geometry.volume_mm3


def test_validate_broken_scene():
    """Verify validator gracefully catches syntax/instantiation errors."""
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write("def invalid_syntax(\n")
        f_path = Path(f.name)

    try:
        res = validate_scene(f_path)
        assert res.success is False
        assert res.import_ok is False
        assert len(res.errors) > 0
    finally:
        f_path.unlink(missing_ok=True)


def test_mock_ui_context_and_base_scene():
    """Verify MockDearPyGui registers controls and BaseScene.set_param() triggers callbacks."""
    class MockCustomScene(BaseScene):
        name = "Custom Parametric Scene"

        def __init__(self):
            super().__init__()
            self.box_size = 20.0
            self.callback_fired = False

        def setup_ui(self, parent_tag: str, on_change_callback):
            import dearpygui.dearpygui as dpg
            with dpg.group(parent=parent_tag):
                dpg.add_slider_float(
                    label="Box Size",
                    default_value=self.box_size,
                    min_value=5.0,
                    max_value=100.0,
                    callback=self._on_slider_changed,
                    tag="slider_box_size",
                )

        def _on_slider_changed(self, sender, app_data):
            self.box_size = float(app_data)
            self.callback_fired = True

        def get_model(self):
            return BoxModel(length=self.box_size, width=self.box_size, height=self.box_size)

    scene = MockCustomScene()

    # 1. Test setup_ui within headless_ui
    with headless_ui(scene=scene) as mock_dpg:
        scene.setup_ui("root", lambda: None)
        scene._ui_controls = dict(mock_dpg.controls)
        assert len(mock_dpg.controls) == 1
        assert "slider_box_size" in mock_dpg.controls

    # 2. Test get_params()
    params = scene.get_params()
    assert "Box Size" in params
    assert params["Box Size"] == 20.0

    # 3. Test set_param() and callback invocation
    new_model = scene.set_param("Box Size", 50.0)
    assert scene.callback_fired is True
    assert scene.box_size == 50.0
    _, _, size = new_model.bounding_box
    assert pytest.approx(size[0], 0.1) == 50.0


def test_mock_ui_3arg_callback_and_user_data_matching():
    """Verify standard 3-arg DPG callbacks (sender, app_data, user_data) and user_data matching in set_param."""
    class MultiArgScene(BaseScene):
        name = "Multi Arg Scene"

        def __init__(self):
            super().__init__()
            self.param_val = 10.0
            self.received_sender = None
            self.received_app_data = None
            self.received_user_data = None

        def setup_ui(self, parent_tag: str, on_change_callback):
            import dearpygui.dearpygui as dpg
            dpg.add_slider_float(
                label="Custom Parameter (mm)",
                default_value=self.param_val,
                min_value=1.0,
                max_value=100.0,
                callback=self._on_change,
                user_data="param_val",
            )

        def _on_change(self, sender, app_data, user_data):
            self.received_sender = sender
            self.received_app_data = app_data
            self.received_user_data = user_data
            setattr(self, user_data, float(app_data))

        def construct_model(self):
            return BoxModel(length=self.param_val, width=self.param_val, height=self.param_val)

        def get_model(self):
            return self.construct_model()

    scene = MultiArgScene()
    with headless_ui(scene=scene) as mock_dpg:
        scene.setup_ui("headless_root", lambda: None)
        scene._ui_controls = dict(mock_dpg.controls)

    # Verify control captured user_data
    ctrl = list(scene._ui_controls.values())[0]
    assert ctrl.user_data == "param_val"

    # Call set_param using user_data as the key
    scene.set_param("param_val", 42.0)
    assert scene.param_val == 42.0
    assert scene.received_app_data == 42.0
    assert scene.received_user_data == "param_val"
    assert scene.received_sender is not None


def test_mock_ui_extended_widgets_and_item_helpers():
    """Verify drag_float, drag_int, radio_button, color_edit and item metadata helpers."""
    mock_dpg = MockDearPyGui()

    tag_f = mock_dpg.add_drag_float(label="Float Prop", default_value=1.5, min_value=0.0, max_value=10.0, user_data="f_prop")
    tag_i = mock_dpg.add_drag_int(label="Int Prop", default_value=3, min_value=1, max_value=5, user_data="i_prop")
    tag_r = mock_dpg.add_radio_button(items=["A", "B", "C"], default_value="B", label="Radio", user_data="r_prop")
    tag_c = mock_dpg.add_color_edit(label="Color", default_value=[1.0, 0.0, 0.0, 1.0], user_data="c_prop")

    assert mock_dpg.get_value(tag_f) == 1.5
    assert mock_dpg.get_value(tag_i) == 3
    assert mock_dpg.get_value(tag_r) == "B"
    assert mock_dpg.get_value(tag_c) == [1.0, 0.0, 0.0, 1.0]

    # Test item helpers
    assert mock_dpg.get_item_user_data(tag_f) == "f_prop"
    assert mock_dpg.get_item_label(tag_f) == "Float Prop"

    mock_dpg.set_item_user_data(tag_f, "new_ud")
    assert mock_dpg.get_item_user_data(tag_f) == "new_ud"

    mock_dpg.set_item_label(tag_f, "New Label")
    assert mock_dpg.get_item_label(tag_f) == "New Label"


def test_workspace_config_discovery():
    """Verify .cadrc workspace configuration file loading and normalization."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        cadrc_file = tmp_path / ".cadrc"
        cadrc_file.write_text(json.dumps({
            "scenes_dir": "custom_scenes",
            "default_scene": "my_part",
            "printer_bed": "prusa",
            "units": "mm"
        }), encoding="utf-8")

        # Subdirectory to simulate running from anywhere inside project
        subdir = tmp_path / "sub" / "folder"
        subdir.mkdir(parents=True)

        cfg = load_workspace_config(start_path=subdir)
        assert cfg.get("default_scene") == "my_part"
        assert cfg.get("printer_bed") == "prusa"
        assert cfg.get("units") == "mm"
        # Relative scenes_dir is resolved relative to the config file
        assert Path(cfg["scenes_dir"]).resolve() == (tmp_path / "custom_scenes").resolve()


def test_collab_bridge_daemon_thread_and_alias():
    """Verify CollabBridge starts as a daemon thread and exposes self.thread alias."""
    bridge = CollabBridge(port=9876)
    started = bridge.start()
    if started:
        try:
            assert bridge._server_thread is not None
            assert bridge._server_thread.daemon is True
            assert bridge.thread is bridge._server_thread
        finally:
            bridge.stop()


def test_scene_viewer_app_start_bridge_flag():
    """Verify SceneViewerApp accepts start_bridge=False and skips bridge binding."""
    app = SceneViewerApp(start_bridge=False)
    assert getattr(app, "bridge", None) is None


def test_cad_check_cli_entrypoint_all():
    """Verify cad check CLI entrypoint returns 0 on existing test scenes."""
    ret = check_main(["--all", "--json"])
    assert ret == 0


def test_workspace_config_specified_dir_and_file():
    """Verify specifying config folder or explicit config file resolves local dirs relative to config file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        cfg_folder = tmp_path / "custom_config_dir"
        cfg_folder.mkdir()

        # 1. Config inside specified directory with relative path
        cadrc_file = cfg_folder / ".cadrc"
        cadrc_file.write_text(json.dumps({
            "scenes_dir": "./local_scenes",
            "bridge_port": 9123,
            "default_scene": "dir_scene",
        }), encoding="utf-8")

        cfg = load_workspace_config(config_dir=cfg_folder)
        assert cfg.get("default_scene") == "dir_scene"
        assert cfg.get("bridge_port") == 9123
        assert Path(cfg["scenes_dir"]).resolve() == (cfg_folder / "local_scenes").resolve()

        # 2. Explicit config file located elsewhere with relative path
        sub_folder = tmp_path / "sub_folder"
        sub_folder.mkdir()
        explicit_file = sub_folder / "standalone_config.json"
        explicit_file.write_text(json.dumps({
            "scenes_dir": "../shared_scenes",
            "port": 9456,
            "default_scene": "explicit_scene",
        }), encoding="utf-8")

        cfg_from_file = load_workspace_config(config_file=explicit_file)
        assert cfg_from_file.get("default_scene") == "explicit_scene"
        assert cfg_from_file.get("port") == 9456
        assert Path(cfg_from_file["scenes_dir"]).resolve() == (tmp_path / "shared_scenes").resolve()


def test_resolve_scene_and_dir():
    """Verify resolve_scene_and_dir resolves CLI args, config, and fallback defaults."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        cfg_file = tmp_path / "cad.config.json"
        cfg_file.write_text(json.dumps({
            "scenes_dir": "cfg_scenes",
            "default_scene": "cfg_scene_name",
        }), encoding="utf-8")

        # Fallback to default_dir when no config provided
        empty_dir = tmp_path / "empty_dir"
        empty_dir.mkdir()
        resolved_dir, resolved_scene = resolve_scene_and_dir(
            config_dir=empty_dir,
            default_dir=tmp_path / "fallback_scenes",
        )
        assert resolved_dir == (tmp_path / "fallback_scenes").resolve()
        assert resolved_scene is None

        # Resolve from config file
        resolved_dir, resolved_scene = resolve_scene_and_dir(
            config_file=cfg_file,
            default_dir=tmp_path / "fallback_scenes",
        )
        assert resolved_dir == (tmp_path / "cfg_scenes").resolve()
        assert resolved_scene == "cfg_scene_name"

        # Explicit CLI overrides config
        resolved_dir, resolved_scene = resolve_scene_and_dir(
            scenes_dir=tmp_path / "cli_override_scenes",
            scene="cli_override_scene",
            config_file=cfg_file,
        )
        assert resolved_dir == (tmp_path / "cli_override_scenes").resolve()
        assert resolved_scene == "cli_override_scene"


def test_collab_bridge_port_configuration_and_override():
    """Verify get_bridge_port resolves CLI override, config values, and defaults."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        # 1. Default fallback
        assert get_bridge_port(None, config_dir=tmp_path) == 8765

        # 2. CLI port argument takes highest precedence
        assert get_bridge_port(9999, config_dir=tmp_path) == 9999

        # 3. Config with bridge_port
        cfg1 = tmp_path / ".cadrc"
        cfg1.write_text(json.dumps({"bridge_port": 9111}), encoding="utf-8")
        assert get_bridge_port(None, config_file=cfg1) == 9111

        # 4. Config with port
        cfg2 = tmp_path / "cad.config.json"
        cfg2.write_text(json.dumps({"port": 9222}), encoding="utf-8")
        assert get_bridge_port(None, config_file=cfg2) == 9222

        # 5. Config with nested bridge.port
        cfg3 = tmp_path / "nested.json"
        cfg3.write_text(json.dumps({"bridge": {"port": 9333}}), encoding="utf-8")
        assert get_bridge_port(None, config_file=cfg3) == 9333

        # 6. SceneViewerApp accepts bridge_port argument
        app = SceneViewerApp(start_bridge=False, bridge_port=9555)
        assert app._bridge_port == 9555

