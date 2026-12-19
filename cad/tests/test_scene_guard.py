"""
Unit Tests for CAD Scene Script Crash Guards & Resiliency.
Verifies that scenes with syntax errors, initialization crashes, setup_ui failures,
or get_model runtime exceptions do not crash the CAD application.
"""

import sys
from pathlib import Path
from unittest.mock import patch
import pytest

CAD_DIR = Path(__file__).resolve().parent.parent
if str(CAD_DIR) not in sys.path:
    sys.path.insert(0, str(CAD_DIR))

from cad.scene import (
    BaseScene,
    EmptyScene,
    ErrorScene,
    SceneEntry,
    discover_scenes,
    resolve_scene,
)
from cad.core.geometry import MeshObject
from cad.view import SceneViewerApp


class CrashingInitScene(BaseScene):
    name = "Crashing Init Scene"

    def __init__(self):
        super().__init__()
        raise RuntimeError("Forced crash inside __init__()")

    def get_model(self):
        return MeshObject("Test")


class CrashingUIScene(BaseScene):
    name = "Crashing UI Scene"

    def __init__(self):
        super().__init__()
        self.model = MeshObject("UI_Mesh")

    def setup_ui(self, parent_tag, on_change_callback):
        raise TypeError("Forced crash inside setup_ui()")

    def get_model(self):
        return self.model


class CrashingModelScene(BaseScene):
    name = "Crashing Model Scene"

    def __init__(self):
        super().__init__()

    def get_model(self):
        raise ZeroDivisionError("Forced math explosion inside get_model()")


def test_syntax_error_file_does_not_crash_viewer(tmp_path):
    """Verify that launching a scene file with syntax errors displays ErrorScene without crashing."""
    broken_file = tmp_path / "broken_syntax_scene.py"
    broken_file.write_text("def broken_syntax(:\n    invalid python code here !!!")

    app = SceneViewerApp(scene_file=str(broken_file))
    try:
        assert isinstance(app.active_scene, ErrorScene)
        assert "broken_syntax_scene" in app.active_scene.target_scene_name
        assert "SyntaxError" in app.active_scene.error_message or "syntax" in app.active_scene.error_message.lower()
        assert "Script Error" in app.status_message
        assert app.get_model_safe() is not None
    finally:
        if hasattr(app, "bridge"):
            app.bridge.stop()


def test_crashing_init_scene_does_not_crash_viewer():
    """Verify that a scene raising an exception during __init__() falls back to ErrorScene."""
    entry = SceneEntry(
        key="Crashing Init",
        display_name="Crashing Init",
        stem="crash_init",
        module_name="crash_init",
        file_path=None,
        factory=lambda: CrashingInitScene(),
        scene_cls=CrashingInitScene,
    )

    app = SceneViewerApp()
    try:
        app.scene_entries["Crashing Init"] = entry
        app.scene_names.append("Crashing Init")

        # Switch to the crashing scene
        app.on_scene_changed("combo", "Crashing Init", None)
        assert isinstance(app.active_scene, ErrorScene)
        assert "Forced crash inside __init__()" in app.active_scene.error_message
    finally:
        if hasattr(app, "bridge"):
            app.bridge.stop()


def test_crashing_setup_ui_does_not_crash_viewer():
    """Verify that a scene raising an exception inside setup_ui() is caught cleanly."""
    with patch("dearpygui.dearpygui.does_item_exist", return_value=True), \
         patch("dearpygui.dearpygui.add_text") as mock_add_text, \
         patch("dearpygui.dearpygui.collapsing_header"):

        app = SceneViewerApp()
        try:
            crashing_ui_scene = CrashingUIScene()
            app.active_scene = crashing_ui_scene

            # Call safe setup_ui
            app._safe_setup_ui(crashing_ui_scene, "group_scene_controls")

            # Verify error text widget was added to inform user
            assert mock_add_text.called
            call_args = [str(call) for call in mock_add_text.call_args_list]
            assert any("Scene UI Setup Failed" in arg for arg in call_args)
        finally:
            if hasattr(app, "bridge"):
                app.bridge.stop()


def test_crashing_get_model_does_not_crash_viewer():
    """Verify that get_model() exceptions are caught, return a fallback model, and do not crash render loop."""
    app = SceneViewerApp()
    try:
        crashing_model_scene = CrashingModelScene()
        app.active_scene = crashing_model_scene

        # Safe get_model should catch ZeroDivisionError and return fallback mesh
        model = app.get_model_safe()
        assert model is not None
        assert "Model Error" in app.status_message
        assert "ZeroDivisionError" in app.status_message or "division by zero" in app.status_message
    finally:
        if hasattr(app, "bridge"):
            app.bridge.stop()


def test_broken_scene_hot_reload_recovery(tmp_path):
    """Verify that a broken scene file seamlessly recovers once the user fixes the code on disk."""
    scene_file = tmp_path / "live_edit_scene.py"
    # Initially broken
    scene_file.write_text("raise ValueError('Syntax/Runtime bug on line 1')")

    app = SceneViewerApp(scene_file=str(scene_file))
    try:
        assert isinstance(app.active_scene, ErrorScene)

        # Now fix the file
        working_code = """
from cad.scene import BaseScene
from cad.core.geometry import MeshObject

class LiveWorkingScene(BaseScene):
    name = "Live Working Scene"
    def get_model(self):
        return MeshObject("RecoveredMesh")
"""
        scene_file.write_text(working_code)

        # Trigger reload
        success = app.reload_active_scene(force_file_reload=True)
        assert success is True
        assert not isinstance(app.active_scene, ErrorScene)
        assert app.active_scene.name == "Live Working Scene"
        assert app.get_model_safe().name == "RecoveredMesh"
    finally:
        if hasattr(app, "bridge"):
            app.bridge.stop()


def test_cad_skills_installer(tmp_path):
    """Test cad.skills discovery and installer functionality."""
    try:
        from cad.skills import install_skill, get_skill_dir
        from cad.skills.install import find_workspace_root
    except (ImportError, ModuleNotFoundError):
        from cad.skills import install_skill, get_skill_dir
        from cad.skills.install import find_workspace_root

    skill_dir = get_skill_dir()
    assert skill_dir.exists()
    assert (skill_dir / "SKILL.md").exists()
    assert (skill_dir / "references" / "api_reference.md").exists()
    assert (skill_dir / "examples" / "basic_parametric_bracket.py").exists()

    # Test 'print' mode
    printed_path = install_skill(destination="print")
    assert printed_path == skill_dir

    # Test install to custom directory
    target = tmp_path / "custom_agent_skills"
    installed = install_skill(destination=str(target))
    assert installed.exists()
    assert (installed / "SKILL.md").exists()
    assert (installed / "references" / "cli_reference.md").exists()

    # Test workspace root discovery
    ws = find_workspace_root(start_dir=tmp_path)
    assert ws.exists()

    # Test view.py main with --install-skill print
    from cad.view import main as view_main
    with patch("sys.argv", ["view.py", "--install-skill", "print"]):
        view_main()


def test_custom_scene_ui_records_tweaks():
    """Verify _safe_setup_ui and on_model_modified automatically record custom scene UI tweaks."""
    class CustomParamScene(BaseScene):
        name = "custom_param_scene"

        def __init__(self):
            super().__init__()
            self.ridge_freq = 0.042
            self.ridge_amp = 0.55

        def setup_ui(self, parent_tag, on_change_callback):
            pass

        def get_model(self):
            from cad.core.primitives import BoxModel
            return BoxModel(10.0, 10.0, 10.0)

    captured_callbacks = {}

    def fake_set_item_callback(item, cb):
        captured_callbacks[item] = cb

    def fake_get_children(node, slot=1):
        return ["slider_freq"] if node == "group_scene_controls" else []

    def fake_get_cfg(item):
        return {
            "label": "Ridge Frequency",
            "user_data": "ridge_freq",
            "callback": lambda s, v, u: setattr(scene, u, float(v)),
        }

    with patch("dearpygui.dearpygui.does_item_exist", return_value=True), \
         patch("dearpygui.dearpygui.get_item_children", side_effect=fake_get_children), \
         patch("dearpygui.dearpygui.get_item_info", return_value={"type": "mvAppItemType::mvSliderFloat"}), \
         patch("dearpygui.dearpygui.get_value", return_value=0.042), \
         patch("dearpygui.dearpygui.get_item_configuration", side_effect=fake_get_cfg), \
         patch("dearpygui.dearpygui.set_item_callback", side_effect=fake_set_item_callback):

        app = SceneViewerApp()
        try:
            scene = CustomParamScene()
            app.active_scene = scene
            app.active_scene_name = scene.name
            app._safe_setup_ui(scene, "group_scene_controls")

            assert "slider_freq" in captured_callbacks
            captured_callbacks["slider_freq"]("slider_freq", 0.07, "ridge_freq")
            assert scene.ridge_freq == 0.07
            tweaks = app.bridge.get_snapshot()["ui_tweaks"]
            assert tweaks["custom_param_scene"]["ridge_freq"] == 0.07

            # Also verify on_model_modified catches direct scene parameter updates
            scene.ridge_amp = 0.35
            app._record_modified_scene_params()
            tweaks = app.bridge.get_snapshot()["ui_tweaks"]
            assert tweaks["custom_param_scene"]["ridge_amp"] == 0.35
        finally:
            if hasattr(app, "bridge"):
                app.bridge.stop()


def test_push_code_and_new_file_preserve_active_scene(tmp_path):
    """Verify push-code on an on-disk scene and adding a new file do not switch away to assembly_demo."""
    import time
    from cad.scene.loader import discover_scenes, load_scene_from_code

    scenes_dir = tmp_path / "scenes"
    scenes_dir.mkdir()
    stand_file = scenes_dir / "my_stand.py"
    stand_file.write_text(
        "from cad.scene import CadScene, BoxModel\n"
        "class MyStand(CadScene):\n"
        "    name = 'my_stand'\n"
        "    def construct_model(self): return BoxModel(10, 10, 10)\n",
        encoding="utf-8",
    )

    with patch("dearpygui.dearpygui.does_item_exist", return_value=False):
        app = SceneViewerApp()
        try:
            app.scenes_dir = scenes_dir
            app._config_dir = None
            discovered = discover_scenes(directories=[scenes_dir])
            app.scene_entries.update(discovered)
            for k, e in discovered.items():
                if k not in app.scene_names:
                    app.scene_names.append(k)
                app.scene_factories[k] = e.factory
            target_key = next(iter(discovered.keys()))
            app.active_scene_name = target_key

            # 1. Overwrite on-disk scene with in-memory push-code (file_path=None)
            in_mem = load_scene_from_code(
                "from cad.scene import CadScene, BoxModel\n"
                "class MyStand(CadScene):\n"
                "    name = 'my_stand'\n"
                "    def construct_model(self): return BoxModel(12, 12, 12)\n",
                name="my_stand",
            )
            with patch.object(app, "load_project", wraps=app.load_project) as spy_load:
                app.register_in_memory_scene(in_mem)
                app._check_project_folder_changes(time.perf_counter() + 5.0)
                assert not spy_load.called
                assert app.active_scene_name == target_key

            # 2. Add a brand new .py file in scenes_dir: should discover it without switching active_scene_name
            (scenes_dir / "extra_part.py").write_text(
                "from cad.scene import CadScene, BoxModel\n"
                "class ExtraPart(CadScene):\n"
                "    name = 'extra_part'\n"
                "    def construct_model(self): return BoxModel(5, 5, 5)\n",
                encoding="utf-8",
            )
            app._check_project_folder_changes(time.perf_counter() + 10.0)
            assert any("extra_part" in k for k in app.scene_entries)
            assert app.active_scene_name == target_key
            assert app.scene_entries[target_key].file_path is None
        finally:
            if hasattr(app, "bridge"):
                app.bridge.stop()
