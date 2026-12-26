"""
Unit and integration tests for CAD project scaffolding (cad init),
workspace configuration introspection (cad schema config), and configuration utilities (cad config).
"""

from __future__ import annotations
import json
import tempfile
import io
import sys
from pathlib import Path
import pytest

from cad.core.init import (
    init_project,
    generate_launcher_scripts,
    run_init_cli,
    run_config_cli,
    ProjectInitResult,
)
from cad.core.config import (
    load_workspace_config,
    find_workspace_config_file,
    get_default_scene,
    get_printer_bed,
    WORKSPACE_CONFIG_SCHEMA,
)
from cad.core.analysis import PrinterBedSpec, analyze_printability
from cad.core.introspection import get_schema_for_type, run_introspection_cli
from cad.check import validate_all_scenes
from cad.scene import BoxModel, OriginMode


class TestProjectScaffolding:
    """Tests for init_project and generate_launcher_scripts."""

    def test_init_project_default_scaffolding(self, tmp_path):
        target = tmp_path / "MyProject"
        res = init_project(target_dir=target, name="MyProject")

        assert res.project_name == "MyProject"
        assert Path(res.project_dir) == target
        assert (target / "cad.config.json").is_file()
        assert (target / ".cadrc").is_file()
        assert (target / "README.md").is_file()
        assert (target / "scenes").is_dir()
        assert (target / "output").is_dir()

        # Starter scene was generated
        assert (target / "scenes" / "example_part.py").is_file()
        assert res.default_scene == "example_part"
        assert "example_part" in res.scenes_discovered

        # Launcher scripts were generated
        expected_scripts = [
            "view.bat", "run.bat", "check.bat", "export.bat", "new_scene.bat", "bridge.bat",
            "view.sh", "check.sh", "export.sh", "bridge.sh",
        ]
        for script_name in expected_scripts:
            assert (target / script_name).is_file(), f"Missing launcher script: {script_name}"

        # Validate that the generated starter scene passes headless validation
        val_results = validate_all_scenes(config_dir=target)
        assert len(val_results) == 1
        assert val_results[0].success is True
        assert val_results[0].model_eval_ok is True
        assert val_results[0].instantiation_ok is True

    def test_init_project_preserves_existing_scenes(self, tmp_path):
        target = tmp_path / "ExistingScenesProject"
        scenes_dir = target / "scenes"
        scenes_dir.mkdir(parents=True)

        custom_scene = scenes_dir / "custom_part.py"
        custom_scene.write_text(
            "from cad.scene import BaseScene, BoxModel, OriginMode\n\n"
            "class CustomScene(BaseScene):\n"
            "    name = 'Custom Part'\n"
            "    def construct_model(self):\n"
            "        return BoxModel(10, 10, 10, origin_mode=OriginMode.CENTER)\n",
            encoding="utf-8"
        )

        res = init_project(target_dir=target)

        assert res.default_scene == "custom_part"
        assert "custom_part" in res.scenes_discovered
        # Example part was NOT created because scene already existed
        assert not (scenes_dir / "example_part.py").exists()

    def test_init_project_custom_bed_and_dirs(self, tmp_path):
        target = tmp_path / "CustomBedProject"
        res = init_project(
            target_dir=target,
            scenes_dir="cad_models",
            export_dir="dist_stl",
            printer_bed="300x300x400",
            units="mm",
            default_scene="my_desk",
        )

        assert res.scenes_dir == "cad_models"
        assert res.export_dir == "dist_stl"
        assert res.printer_bed == "300x300x400"
        assert res.default_scene == "my_desk"

        config_data = json.loads((target / "cad.config.json").read_text(encoding="utf-8"))
        assert config_data["scenes_dir"] == "cad_models"
        assert config_data["export_dir"] == "dist_stl"
        assert config_data["printer_bed"] == "300x300x400"

    def test_init_project_force_overwrite(self, tmp_path):
        target = tmp_path / "OverwriteProject"
        target.mkdir()
        (target / "cad.config.json").write_text('{"old": "data"}', encoding="utf-8")

        # Without force: skipped
        res1 = init_project(target_dir=target, force=False)
        assert str(target / "cad.config.json") in res1.skipped_files

        # With force: overwritten
        res2 = init_project(target_dir=target, force=True)
        assert str(target / "cad.config.json") in res2.created_files
        new_data = json.loads((target / "cad.config.json").read_text(encoding="utf-8"))
        assert "scenes_dir" in new_data


class TestInitCLI:
    """Tests for run_init_cli."""

    def test_run_init_cli_json(self, tmp_path, capsys):
        target = tmp_path / "CliJsonProj"
        code = run_init_cli([str(target), "--name", "CliJsonProj", "--bed", "350x350x350", "--json"])
        assert code == 0

        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["project_name"] == "CliJsonProj"
        assert data["printer_bed"] == "350x350x350"
        assert (target / "cad.config.json").is_file()

    def test_run_init_cli_human_output(self, tmp_path, capsys):
        target = tmp_path / "CliHumanProj"
        code = run_init_cli([str(target), "--name", "CliHumanProj"])
        assert code == 0

        captured = capsys.readouterr()
        assert "[SUCCESS] Initialized CAD Project" in captured.out
        assert "CliHumanProj" in captured.out
        assert "view.bat" in captured.out


class TestConfigCLI:
    """Tests for run_config_cli and workspace config inspection."""

    def test_config_cli_schema(self, capsys):
        code = run_config_cli(["schema"])
        assert code == 0
        captured = capsys.readouterr()
        schema = json.loads(captured.out)
        assert schema["title"] == "CADWorkspaceConfig"
        assert "printer_bed" in schema["properties"]
        assert "scenes_dir" in schema["properties"]

    def test_config_cli_show_and_validate(self, tmp_path, capsys):
        proj = tmp_path / "ConfigTestProj"
        init_project(target_dir=proj, name="ConfigTestProj", printer_bed="300x300x300")

        # Config path
        orig_cwd = Path.cwd()
        try:
            import os
            os.chdir(proj)
            code_show = run_config_cli(["show", "--json"])
            assert code_show == 0
            captured = capsys.readouterr()
            data = json.loads(captured.out)
            assert data["config_file"] is not None
            assert data["values"]["default_scene"] == "example_part"

            code_val = run_config_cli(["validate"])
            assert code_val == 0
            captured_val = capsys.readouterr()
            assert "[OK] Configuration is valid!" in captured_val.out
        finally:
            os.chdir(orig_cwd)


class TestIntrospectionSchema:
    """Tests for cad schema config in introspection."""

    def test_get_schema_for_type_config(self):
        spec1 = get_schema_for_type("config")
        assert spec1 is not None
        assert spec1.get("name") == "CADWorkspaceConfig"
        assert "scenes_dir" in spec1.get("properties", {})

        spec2 = get_schema_for_type("workspace")
        assert spec2 is not None
        assert "printer_bed" in spec2.get("properties", {})

    def test_run_introspection_cli_schema_config_json(self, capsys):
        code = run_introspection_cli(["schema", "config", "--json"])
        assert code == 0
        captured = capsys.readouterr()
        spec = json.loads(captured.out)
        assert "properties" in spec
        assert spec["title"] == "CADWorkspaceConfig"


class TestPrinterBedEnhancements:
    """Tests for flexible dictionary input and actionable hint messages."""

    def test_printer_bed_from_dict(self):
        bed_dict = {"width": 300.0, "depth": 300.0, "height": 400.0, "name": "Large CoreXY"}
        spec = PrinterBedSpec.from_name_or_dimensions(bed_dict)

        assert spec.name == "Large CoreXY"
        assert spec.size_x == 300.0
        assert spec.size_y == 300.0
        assert spec.size_z == 400.0
        assert spec.fits((250, 250, 350)) is True
        assert spec.fits((310, 250, 100)) is False

    def test_printer_bed_from_dict_xyz_keys(self):
        bed_dict = {"x": 220.0, "y": 220.0, "z": 250.0}
        spec = PrinterBedSpec.from_name_or_dimensions(bed_dict)
        assert spec.size_x == 220.0
        assert spec.size_y == 220.0
        assert spec.size_z == 250.0

    def test_actionable_bed_hint_in_analysis(self):
        # Create a model that exceeds Bambu bed (256mm)
        big_box = BoxModel(length=300.0, width=100.0, height=50.0, origin_mode=OriginMode.GROUND)
        rep = analyze_printability(big_box, bed_spec="bambu")

        assert rep.fits_bed is False
        assert any("Hint: Pass --bed" in w or "cad.config.json" in w for w in rep.warnings)


class TestZeroConfigDiscovery:
    """Tests for zero-config default scene heuristic."""

    def test_zero_config_picks_scene_without_config_file(self, tmp_path):
        scenes_dir = tmp_path / "scenes"
        scenes_dir.mkdir(parents=True)
        (scenes_dir / "backup_part.py").write_text("# backup", encoding="utf-8")
        (scenes_dir / "my_desk.py").write_text("# my desk", encoding="utf-8")

        detected = get_default_scene(config_dir=tmp_path)
        # Should pick my_desk, ignoring backup
        assert detected == "my_desk"


# ==============================================================================
# Workspace Config and Project Scaffolding CLI Coverage
# ==============================================================================
from unittest.mock import patch
from cad.core.config import _parse_file, get_bridge_port, resolve_scenes_dir



def test_config_full_coverage(tmp_path):
    # 1. _parse_file with empty file
    empty_f = tmp_path / "empty.json"
    empty_f.write_text("")
    assert _parse_file(empty_f) == {}

    # 2. _parse_file with invalid json and toml
    bad_f = tmp_path / "bad.json"
    bad_f.write_text("{invalid json")
    assert _parse_file(bad_f) == {}

    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text("invalid = = toml")
    assert _parse_file(bad_toml) == {}

    # 3. pyproject.toml with tool.cad
    pyproj = tmp_path / "pyproject.toml"
    pyproj.write_text('[tool.cad]\ndefault_scene = "my_pyproj_scene"\nbridge_port = 8899\n')
    parsed_pyproj = _parse_file(pyproj)
    assert parsed_pyproj.get("default_scene") == "my_pyproj_scene"

    # 4. load_workspace_config with explicit config_dir pointing to file
    cfg_file = tmp_path / "cad.config.json"
    cfg_file.write_text('{"default_scene": "dir_scene"}')
    cfg = load_workspace_config(config_dir=str(cfg_file))
    assert cfg.get("default_scene") == "dir_scene"

    # 5. find_workspace_config_file with explicit file
    assert find_workspace_config_file(config_file=str(cfg_file)) == cfg_file.resolve()
    assert find_workspace_config_file(config_file=str(tmp_path / "nonexistent.json")) is None

    # 6. find_workspace_config_file with config_dir
    assert find_workspace_config_file(config_dir=str(tmp_path)) == cfg_file.resolve()
    assert find_workspace_config_file(config_dir=str(cfg_file)) == cfg_file.resolve()
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    assert find_workspace_config_file(config_dir=str(empty_dir)) is None

    # 7. get_bridge_port branches
    assert get_bridge_port("9999") == 9999
    assert get_bridge_port("invalid_port", default=8765) == 8765
    cfg_port_file = tmp_path / ".cadrc"
    cfg_port_file.write_text('{"bridge": {"port": 7788}}')
    assert get_bridge_port(None, config_file=str(cfg_port_file)) == 7788
    cfg_bad_port = tmp_path / "bad_port.json"
    cfg_bad_port.write_text('{"port": "not_an_int"}')
    assert get_bridge_port(None, config_file=str(cfg_bad_port), default=8765) == 8765

    # 8. resolve_scenes_dir branches
    assert resolve_scenes_dir(cli_scenes_dir=str(tmp_path)) == tmp_path.resolve()
    scenes_folder = tmp_path / "scenes"
    scenes_folder.mkdir()
    assert resolve_scenes_dir(config_file=str(cfg_file)) == scenes_folder.resolve()
    assert resolve_scenes_dir(config_dir=str(tmp_path)) == scenes_folder.resolve()

    # 9. get_default_scene branches
    assert get_default_scene(cli_scene="cli_override") == "cli_override"
    assert get_default_scene(config_file=str(cfg_file)) == "dir_scene"

    # zero-config scenes directory with non-dunder files
    s_test = tmp_path / "scenes" / "test_model.py"
    s_test.write_text("model = 1")
    s_foo = tmp_path / "scenes" / "backup_foo.py"
    s_foo.write_text("model = 2")
    cfg_empty = tmp_path / "empty_cfg.json"
    cfg_empty.write_text("{}")
    res_sc = get_default_scene(config_file=str(cfg_empty))
    assert res_sc in ("test_model", "backup_foo")

    # 10. get_printer_bed branches
    assert get_printer_bed(cli_bed="ender3") == "ender3"
    cfg_bed = tmp_path / "bed.json"
    cfg_bed.write_text('{"print_bed": "prusa"}')
    assert get_printer_bed(config_file=str(cfg_bed)) == "prusa"

    # 11. Additional config branches (TOML non-pyproject, file start_path, .git break, empty scenes)
    cad_toml = tmp_path / "cad.toml"
    cad_toml.write_text('default_scene = "toml_scene"\n')
    assert _parse_file(cad_toml).get("default_scene") == "toml_scene"

    file_for_start = tmp_path / "some_code.py"
    file_for_start.write_text("print(1)")
    cfg_start = load_workspace_config(start_path=str(file_for_start))
    assert isinstance(cfg_start, dict)

    iso_root = tmp_path / "iso_repo"
    iso_sub = iso_root / "sub1" / "sub2"
    iso_sub.mkdir(parents=True)
    (iso_root / ".git").mkdir()
    assert find_workspace_config_file(start_path=str(iso_sub)) is None

    no_scenes_cfg = iso_root / "sub1" / "cfg.json"
    no_scenes_cfg.write_text("{}")
    assert resolve_scenes_dir(config_file=str(no_scenes_cfg)) is None
    assert resolve_scenes_dir(config_dir=str(iso_sub)) is None

    empty_scenes_proj = tmp_path / "empty_scenes_proj"
    (empty_scenes_proj / "scenes").mkdir(parents=True)
    assert get_default_scene(config_dir=str(empty_scenes_proj)) is None

    with patch("pathlib.Path.is_dir", return_value=False):
        assert resolve_scenes_dir() is None


# ==============================================================================
# 6. core.init
# ==============================================================================



def test_init_full_coverage(tmp_path, capsys):
    # 1. run_init_cli with force and skipped files
    proj_dir = tmp_path / "init_test"
    assert run_init_cli([str(proj_dir), "--bed", "300x300x300", "--json"]) == 0
    captured = capsys.readouterr().out
    data = json.loads(captured)
    assert "project_name" in data

    # Re-run without force (has skipped files)
    assert run_init_cli([str(proj_dir)]) == 0
    captured = capsys.readouterr().out
    assert "Kept existing" in captured

    # Re-run with force
    assert run_init_cli([str(proj_dir), "--force"]) == 0

    # Error handling in run_init_cli
    with patch("cad.core.init.init_project", side_effect=RuntimeError("Init boom")):
        assert run_init_cli([str(proj_dir), "--json"]) == 1
        assert run_init_cli([str(proj_dir)]) == 1

    # 2. run_config_cli subcommands
    # schema
    assert run_config_cli(["schema"]) == 0
    # path
    with patch("cad.core.init.find_workspace_config_file", return_value=proj_dir / "cad.config.json"):
        assert run_config_cli(["path"]) == 0
    with patch("cad.core.init.find_workspace_config_file", return_value=None):
        assert run_config_cli(["path"]) == 1
        assert run_config_cli(["validate"]) == 1

    # validate with valid config
    valid_cfg_file = proj_dir / "cad.config.json"
    with patch("cad.core.init.find_workspace_config_file", return_value=valid_cfg_file):
        assert run_config_cli(["validate"]) == 0

    # validate with invalid config (missing scenes_dir, bad scenes_dir)
    bad_cfg_file = tmp_path / "bad_cfg.json"
    bad_cfg_file.write_text('{"printer_bed": "bambu", "scenes_dir": "non_existent_dir_12345"}')
    with patch("cad.core.init.find_workspace_config_file", return_value=bad_cfg_file):
        assert run_config_cli(["validate"]) == 1

    # show subcommand
    with patch("cad.core.init.find_workspace_config_file", return_value=valid_cfg_file):
        assert run_config_cli(["show", "--json"]) == 0
        assert run_config_cli(["show"]) == 0
    with patch("cad.core.init.find_workspace_config_file", return_value=None):
        with patch("cad.core.init.load_workspace_config", return_value={}):
            assert run_config_cli(["show"]) == 0

    # install_skill branch in init_project
    init_res = init_project(target_dir=tmp_path / "skill_init", install_skill="workspace")
    assert init_res is not None


def test_layered_editor_settings_workspace_and_global_persistence(tmp_path, monkeypatch, capsys):
    """Verify Built-in -> Global -> Workspace editor settings layering, viewer auto-save/load, and CLI set/get/reset."""
    from cad.core.config import (
        DEFAULT_EDITOR_SETTINGS,
        get_global_settings_path,
        get_workspace_settings_path,
        load_editor_settings,
        load_global_editor_settings,
        load_workspace_editor_settings,
        reset_editor_settings,
        save_editor_settings,
    )
    from cad.view import SceneViewerApp

    global_dir = tmp_path / "global_cfg"
    ws_a = tmp_path / "workspace_a"
    ws_b = tmp_path / "workspace_b"
    ws_c = tmp_path / "workspace_c"
    for d in (ws_a, ws_b, ws_c):
        (d / "scenes").mkdir(parents=True)

    monkeypatch.delenv("CAD_DISABLE_SETTINGS_SAVE", raising=False)
    monkeypatch.setenv("CAD_GLOBAL_CONFIG_DIR", str(global_dir))
    assert get_global_settings_path() == (global_dir / "settings.json").resolve()
    assert get_workspace_settings_path(config_dir=ws_a) == (ws_a / ".cad" / "settings.json").resolve()

    # 1. Initially loads built-in defaults
    eff0 = load_editor_settings(config_dir=ws_a)
    assert eff0["selection_highlight_mode"] == DEFAULT_EDITOR_SETTINGS["selection_highlight_mode"]
    assert eff0["show_selection_badge"] is True

    # 2. Save workspace-only setting in ws_a -> ONLY ws_a gets it, ws_b still has built-in default
    save_editor_settings({"bone_max_distance": 120.0}, scope="workspace", config_dir=ws_a)
    assert load_workspace_editor_settings(config_dir=ws_a) == {"bone_max_distance": 120.0}
    assert load_editor_settings(config_dir=ws_a)["bone_max_distance"] == 120.0
    assert load_editor_settings(config_dir=ws_b)["bone_max_distance"] == 0.0

    # 3. Change a Global default -> applies to ALL workspaces (including ws_a which only overrode bone_max_distance!)
    save_editor_settings({"selection_highlight_mode": "Silhouette", "show_selection_badge": False}, scope="global")
    assert load_global_editor_settings()["selection_highlight_mode"] == "Silhouette"
    assert load_editor_settings(config_dir=ws_a)["selection_highlight_mode"] == "Silhouette"
    assert load_editor_settings(config_dir=ws_a)["bone_max_distance"] == 120.0
    assert load_editor_settings(config_dir=ws_b)["selection_highlight_mode"] == "Silhouette"
    assert load_editor_settings(config_dir=ws_c)["show_selection_badge"] is False

    # 4. Workspace override beats Global default, and global save with prune clears conflicting workspace override
    save_editor_settings({"selection_highlight_mode": "AABB Box"}, scope="workspace", config_dir=ws_a)
    assert load_editor_settings(config_dir=ws_a)["selection_highlight_mode"] == "AABB Box"
    save_editor_settings(
        {"selection_highlight_mode": "Corner Brackets"},
        scope="global",
        config_dir=ws_a,
        prune_workspace_overrides=True,
    )
    assert load_editor_settings(config_dir=ws_a)["selection_highlight_mode"] == "Corner Brackets"
    assert "selection_highlight_mode" not in load_workspace_editor_settings(config_dir=ws_a)

    # 5. Viewer Session 1 in ws_a modifies settings -> persisted in ws_a/.cad/settings.json and restored in Session 2!
    app1 = SceneViewerApp(config_dir=str(ws_a), start_bridge=False, use_opengl=False)
    assert app1.renderer.selection_highlight_mode == "Corner Brackets"
    assert app1.renderer.bone_max_distance == 120.0

    app1._save_editor_setting("selection_highlight_mode", "Silhouette")
    app1._save_editor_setting("show_bone_axes", True)
    app1._save_editor_setting("invert_x", False)

    app2 = SceneViewerApp(config_dir=str(ws_a), start_bridge=False, use_opengl=False)
    assert app2.renderer.selection_highlight_mode == "Silhouette"
    assert app2.renderer.show_bone_axes is True
    assert app2.renderer.invert_x is False

    # 6. Viewer switches scope to Global and updates a setting -> brand new ws_c inherits it automatically!
    app2._on_settings_scope_changed(None, "Global (All Workspaces)")
    assert app2._settings_scope == "global"
    app2._save_editor_setting("selection_highlight_mode", "Origin Halo")
    app3 = SceneViewerApp(config_dir=str(ws_c), start_bridge=False, use_opengl=False)
    assert app3.renderer.selection_highlight_mode == "Origin Halo"

    # 7. CLI 'cad config set / get / reset' works for both workspace and --global
    assert run_config_cli(["set", "selection_highlight_mode", "Silhouette", "--global", "--json"]) == 0
    capsys.readouterr()
    assert run_config_cli(["get", "selection_highlight_mode", "--config-dir", str(ws_c), "--json"]) == 0
    out_get = json.loads(capsys.readouterr().out)
    assert out_get["value"] == "Silhouette"
    assert load_editor_settings(config_dir=ws_c)["selection_highlight_mode"] == "Silhouette"
    assert run_config_cli(["reset", "--global", "--json"]) == 0
    assert load_global_editor_settings() == {}
    reset_editor_settings(scope="workspace", config_dir=ws_a)
    assert load_workspace_editor_settings(config_dir=ws_a) == {}
    assert load_editor_settings(config_dir=ws_a)["selection_highlight_mode"] == DEFAULT_EDITOR_SETTINGS["selection_highlight_mode"]


def test_multiple_scenes_dirs_in_project_config(tmp_path):
    """Verify multiple scene folders via scenes_dir (list) and scenes_dirs across config, check, viewer, and CLI validate."""
    from unittest.mock import patch
    from cad.core.config import (
        load_workspace_config,
        resolve_scenes_dirs,
        resolve_scenes_dir,
        resolve_scene_and_dirs,
        resolve_scene_and_dir,
        get_default_scene,
        WORKSPACE_CONFIG_SCHEMA,
    )
    from cad.core.init import run_config_cli
    from cad.check import validate_all_scenes
    from cad.view import SceneViewerApp

    proj = tmp_path / "multi_proj"
    dir_a = proj / "scenes_a"
    dir_b = proj / "scenes_b"
    dir_c = tmp_path / "shared_scenes"
    for d in (dir_a, dir_b, dir_c):
        d.mkdir(parents=True)

    (dir_a / "box_a.py").write_text(
        "from cad.scene import CadScene, BoxModel\n"
        "class BoxAScene(CadScene):\n"
        "    name = 'Box A'\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.model = self.construct_model()\n"
        "    def construct_model(self):\n"
        "        return BoxModel(10, 10, 10)\n",
        encoding="utf-8",
    )
    (dir_b / "cyl_b.py").write_text(
        "from cad.scene import CadScene, CylinderModel\n"
        "class CylBScene(CadScene):\n"
        "    name = 'Cyl B'\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.model = self.construct_model()\n"
        "    def construct_model(self):\n"
        "        return CylinderModel(5, 12)\n",
        encoding="utf-8",
    )
    (dir_c / "sphere_c.py").write_text(
        "from cad.scene import CadScene, SphereModel\n"
        "class SphereCScene(CadScene):\n"
        "    name = 'Sphere C'\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.model = self.construct_model()\n"
        "    def construct_model(self):\n"
        "        return SphereModel(6)\n",
        encoding="utf-8",
    )

    # 1. Schema advertises list support on scenes_dir and plural scenes_dirs
    assert "oneOf" in WORKSPACE_CONFIG_SCHEMA["properties"]["scenes_dir"]
    assert "scenes_dirs" in WORKSPACE_CONFIG_SCHEMA["properties"]

    # 2. scenes_dir as a list of relative paths + deduplication
    cfg_file = proj / "cad.config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "scenes_dir": ["scenes_a", "scenes_b", "scenes_a"],
                "scenes_dirs": ["../shared_scenes"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    cfg = load_workspace_config(config_file=cfg_file)
    assert cfg["scenes_dir"] == [str(dir_a.resolve()), str(dir_b.resolve())]
    assert cfg["scenes_dirs"] == [str(dir_c.resolve())]

    resolved = resolve_scenes_dirs(config_file=cfg_file)
    assert resolved == [dir_a.resolve(), dir_b.resolve(), dir_c.resolve()]
    # Backwards-compatible single-dir wrapper returns primary (first) dir
    assert resolve_scenes_dir(config_file=cfg_file) == dir_a.resolve()

    dirs, def_sc = resolve_scene_and_dirs(config_file=cfg_file)
    assert dirs == [dir_a.resolve(), dir_b.resolve(), dir_c.resolve()]
    assert def_sc is None
    first_dir, _ = resolve_scene_and_dir(config_file=cfg_file)
    assert first_dir == dir_a.resolve()

    # 3. get_default_scene scans across folders when first folder is empty
    empty_dir = proj / "empty_scenes"
    empty_dir.mkdir()
    cfg_empty_first = proj / "empty_first.json"
    cfg_empty_first.write_text(
        json.dumps({"scenes_dirs": ["empty_scenes", "scenes_b"]}),
        encoding="utf-8",
    )
    assert get_default_scene(config_file=cfg_empty_first) == "cyl_b"

    # 4. cad config validate succeeds when all dirs exist and fails if one is missing
    with patch("cad.core.init.find_workspace_config_file", return_value=cfg_file):
        assert run_config_cli(["validate"]) == 0

    bad_multi_cfg = proj / "bad_multi.json"
    bad_multi_cfg.write_text(
        json.dumps({"scenes_dir": ["scenes_a", "missing_folder_xyz"]}),
        encoding="utf-8",
    )
    with patch("cad.core.init.find_workspace_config_file", return_value=bad_multi_cfg):
        assert run_config_cli(["validate"]) == 1

    # 5. cad check validate_all_scenes discovers scenes from all configured directories
    val_results = validate_all_scenes(config_file=cfg_file)
    found_stems = {Path(r.file_path).stem for r in val_results if r.file_path}
    assert {"box_a", "cyl_b", "sphere_c"}.issubset(found_stems)

    # 6. SceneViewerApp discovers scenes from all configured directories
    app = SceneViewerApp(config_file=str(cfg_file), start_bridge=False, use_opengl=False)
    try:
        assert app.scenes_dirs == [dir_a.resolve(), dir_b.resolve(), dir_c.resolve()]
        assert app.scenes_dir == dir_a.resolve()
        app_stems = {e.stem for e in app.scene_entries.values()}
        assert {"box_a", "cyl_b", "sphere_c"}.issubset(app_stems)
    finally:
        if getattr(app, "bridge", None) is not None:
            app.bridge.stop()


def test_panel_section_folded_state_persistence(tmp_path, monkeypatch):
    """Verify properties panel collapsing header states persist in layered editor settings across restarts."""
    from unittest.mock import patch
    from cad.core.config import load_editor_settings, save_editor_settings
    from cad.view import SceneViewerApp

    global_dir = tmp_path / "global_cfg"
    ws = tmp_path / "workspace_panels"
    (ws / "scenes").mkdir(parents=True)

    monkeypatch.delenv("CAD_DISABLE_SETTINGS_SAVE", raising=False)
    monkeypatch.setenv("CAD_GLOBAL_CONFIG_DIR", str(global_dir))

    # 1. Global + Workspace layering merges panel_sections dicts
    save_editor_settings({"panel_sections": {"header_file_manager": False}}, scope="global")
    save_editor_settings({"panel_sections": {"header_printability_ui": False}}, scope="workspace", config_dir=ws)
    eff = load_editor_settings(config_dir=ws)
    assert eff["panel_sections"]["header_file_manager"] is False
    assert eff["panel_sections"]["header_printability_ui"] is False

    # 2. Simulate DPG header state store across two viewer sessions (both panel & inner section states)
    dpg_headers = {
        "panel_workspace": True,
        "header_scene_selector": True,
        "header_file_manager": True,
        "header_printability_ui": True,
        "header_editor_settings": False,
    }

    with patch("cad.view.dpg.does_item_exist", side_effect=lambda t: t in dpg_headers), \
         patch("cad.view.dpg.get_value", side_effect=lambda t: dpg_headers[t]), \
         patch("cad.view.dpg.set_value", side_effect=lambda t, v: dpg_headers.__setitem__(t, bool(v))):
        app1 = SceneViewerApp(config_dir=str(ws), start_bridge=False, use_opengl=False)
        app1._apply_panel_sections_ui()
        # Saved states from global + workspace were restored into DPG headers
        assert dpg_headers["header_file_manager"] is False
        assert dpg_headers["header_printability_ui"] is False
        assert dpg_headers["header_scene_selector"] is True
        assert dpg_headers["panel_workspace"] is True

        # User folds the Workspace panel while keeping Scene Selector unfolded inside it,
        # and opens Editor Settings
        dpg_headers["panel_workspace"] = False
        dpg_headers["header_scene_selector"] = True
        dpg_headers["header_editor_settings"] = True
        app1._poll_panel_section_states(force=True)

        # Simulate restart: reset DPG widgets to defaults, create fresh app2, apply saved states
        dpg_headers["panel_workspace"] = True
        dpg_headers["header_scene_selector"] = False
        dpg_headers["header_editor_settings"] = False
        app2 = SceneViewerApp(config_dir=str(ws), start_bridge=False, use_opengl=False)
        app2._apply_panel_sections_ui()
        assert dpg_headers["panel_workspace"] is False
        assert dpg_headers["header_scene_selector"] is True
        assert dpg_headers["header_editor_settings"] is True
        assert dpg_headers["header_file_manager"] is False


def test_panel_sections_auto_discovery_and_defaults():
    """Verify PanelGroup folders and inner PanelSection classes are auto-discovered in order with unique tags."""
    from cad.viewer.panels import (
        PanelGroup,
        PanelSection,
        discover_panel_groups,
        discover_panel_sections,
        get_panel_section_defaults,
    )

    groups = discover_panel_groups(force_refresh=True)
    assert len(groups) == 5
    panel_orders = [(p.panel_order, p.__name__) for p, _ in groups]
    assert panel_orders == sorted(panel_orders)

    seen_tags = set()
    for panel_cls, sections in groups:
        assert issubclass(panel_cls, PanelGroup)
        assert panel_cls.panel_tag
        assert panel_cls.panel_tag not in seen_tags
        seen_tags.add(panel_cls.panel_tag)
        assert len(sections) >= 1
        sec_orders = [(s.section_order, s.__name__) for s in sections]
        assert sec_orders == sorted(sec_orders)
        for cls in sections:
            assert issubclass(cls, PanelSection)
            assert callable(getattr(cls, "build_section_ui", None))
            for tag in cls.section_headers:
                assert tag not in seen_tags, f"Duplicate panel/section tag: {tag}"
                seen_tags.add(tag)

    flat_sections = discover_panel_sections(force_refresh=True)
    assert len(flat_sections) == sum(len(s) for _, s in groups)

    defaults = get_panel_section_defaults(force_refresh=True)
    assert defaults["panel_workspace"] is True
    assert defaults["panel_settings"] is True
    assert defaults["header_scene_selector"] is True
    assert defaults["header_editor_settings"] is False
    assert defaults["header_scene_controls"] is True
    assert set(defaults.keys()) == seen_tags


# ==============================================================================
# 7. CLI Help Rendering Regression Tests
# ==============================================================================


def test_all_cad_cli_help_renders_without_error():
    """Ensure `--help` / `format_help()` renders cleanly across all CAD CLIs (catches unescaped '%' in argparse)."""
    from cad.check.cli_parser import build_arg_parser as build_check_parser
    from cad.save.cli_parser import build_arg_parser as build_save_parser
    from cad.scene.project_cli import run_project_cli, run_trust_cli
    from cad.viewer.cli import build_arg_parser as build_viewer_parser

    for parser in (build_viewer_parser(), build_save_parser(), build_check_parser()):
        text = parser.format_help()
        assert "--sandbox-strict" in text
        assert "--sandbox-max-memory" in text
        assert "--sandbox-max-cpu-percent" in text
        assert "--sandbox-max-cpu-count" in text
        assert "--sandbox-max-cpu-time" in text
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--help"])
        assert exc_info.value.code == 0

    for cli_fn, subcmds in (
        (run_project_cli, ([], ["init"], ["pack"], ["unpack"])),
        (run_trust_cli, ([], ["list"], ["add"], ["remove"])),
    ):
        for sub in subcmds:
            with pytest.raises(SystemExit) as exc_info:
                cli_fn([*sub, "--help"])
            assert exc_info.value.code == 0
