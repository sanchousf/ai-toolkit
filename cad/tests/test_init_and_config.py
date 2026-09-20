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
