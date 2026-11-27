"""
Unit Tests for CAD Runtime Introspection, Schemas, Scene Templates,
Domain-Level Error Diagnostics, and CollabBridge State Inspection Endpoints.
"""

from __future__ import annotations
import ast
import json
import sys
import tempfile
import urllib.request
from pathlib import Path
import pytest

try:
    from cad.core.introspection import (
        get_primitives_schema,
        get_operations_schema,
        get_schema_for_type,
        generate_scene_template,
        run_introspection_cli,
    )
    from cad.core.common.errors import (
        CADDomainError,
        CADSceneError,
        CADGeometryError,
        CADUIError,
        CADAssemblyError,
        CADExportError,
        extract_location_from_exc,
    )
    from cad.core.bridge import CollabBridge
    from cad.check import validate_scene, main as check_main
    from cad.scene import BaseScene, BoxModel, ObjectGroup
except (ImportError, ModuleNotFoundError):
    from cad.core.introspection import (
        get_primitives_schema,
        get_operations_schema,
        get_schema_for_type,
        generate_scene_template,
        run_introspection_cli,
    )
    from cad.core.common.errors import (
        CADDomainError,
        CADSceneError,
        CADGeometryError,
        CADUIError,
        CADAssemblyError,
        CADExportError,
        extract_location_from_exc,
    )
    from cad.core.bridge import CollabBridge
    from cad.check import validate_scene, main as check_main
    from cad.scene import BaseScene, BoxModel, ObjectGroup


def test_get_primitives_schema():
    """Verify all 10 primitives are documented with full parameter metadata."""
    schemas = get_primitives_schema()
    expected_primitives = [
        "BoxModel",
        "SphereModel",
        "CylinderModel",
        "CapsuleModel",
        "ConeModel",
        "TorusModel",
        "WedgeModel",
        "RegularPrismModel",
        "TextModel",
        "PolylineModel",
    ]
    for prim in expected_primitives:
        assert prim in schemas, f"Missing primitive schema for {prim}"
        info = schemas[prim]
        assert "description" in info
        assert "parameters" in info
        assert len(info["parameters"]) > 0
        assert info.get("units") == "mm"

    box_params = schemas["BoxModel"]["parameters"]
    assert "length" in box_params
    assert "width" in box_params
    assert "height" in box_params
    assert box_params["length"]["type"] == "float"


def test_get_operations_schema():
    """Verify all CAD operations are documented with signatures and descriptions."""
    ops = get_operations_schema()
    expected_ops = [
        "CSG_Union",
        "CSG_Difference",
        "CSG_Intersection",
        "ExtrusionModel",
        "RevolveModel",
        "LoftModel",
        "SweepModel",
        "Assembly",
        "SDFModel",
        "simplify_mesh",
    ]
    for op in expected_ops:
        assert op in ops, f"Missing operation schema for {op}"
        assert "description" in ops[op]
        assert ("parameters" in ops[op] or "methods" in ops[op])


def test_get_schema_for_type_case_insensitive():
    """Verify case-insensitive lookup works across primitives and operations."""
    assert get_schema_for_type("boxmodel") is not None
    assert get_schema_for_type("BoxModel") is not None
    assert get_schema_for_type("CYLINDERMODEL") is not None
    assert get_schema_for_type("extrusionmodel") is not None
    assert get_schema_for_type("assembly") is not None
    assert get_schema_for_type("nonexistenttype") is None


def test_generate_scene_templates_and_execution():
    """Verify generated scene templates are syntactically valid and executable."""
    template_types = ["parametric", "basic", "assembly", "sdf", "sketch"]
    for ttype in template_types:
        code = generate_scene_template(ttype, f"TestScene_{ttype.capitalize()}")
        assert isinstance(code, str) and len(code) > 100

        # 1. Parse AST to guarantee zero syntax errors
        parsed = ast.parse(code)
        assert parsed is not None

        # 2. Execute script in isolated namespace
        ns = {}
        exec(code, ns)
        assert "create_scene" in ns, f"create_scene() missing in template {ttype}"

        scene = ns["create_scene"]()
        assert isinstance(scene, BaseScene) or hasattr(scene, "get_model")
        model = scene.get_model()
        assert model is not None, f"Template {ttype} generated None model"
        assert model.vertex_count > 0, f"Template {ttype} produced 0 vertices"


def test_generate_scene_template_default_fallback():
    """Verify default generation and invalid type validation."""
    code = generate_scene_template()
    assert "BaseScene" in code
    parsed = ast.parse(code)
    assert parsed is not None

    with pytest.raises(ValueError):
        generate_scene_template("invalid_unknown_type")


def test_domain_errors_formatting_and_dict():
    """Verify CADDomainError subclasses provide structured JSON and human diagnostics."""
    try:
        raise ValueError("Invalid dimension -5.0 mm")
    except Exception as exc:
        original = exc
        loc = extract_location_from_exc(exc)

    err = CADGeometryError(
        code=201,
        title="Invalid Bounding Dimensions",
        message="Length cannot be negative",
        location=loc,
        hint="Clamp dimensions to >= 0.1 mm",
        original_exc=original,
    )

    d = err.to_dict()
    assert d["code"] == 201
    assert d["category"] == "Geometry"
    assert d["title"] == "Invalid Bounding Dimensions"
    assert "Length cannot be negative" in d["message"]
    assert d["hint"] == "Clamp dimensions to >= 0.1 mm"
    assert d["location"] is not None

    diag_clean = err.format_diagnostic(show_traceback=False)
    assert "[CAD Error 201] [Geometry] Invalid Bounding Dimensions" in diag_clean
    assert "Hint: Clamp dimensions to >= 0.1 mm" in diag_clean

    diag_debug = err.format_diagnostic(show_traceback=True)
    assert "Call Stack:" in diag_debug
    assert "ValueError: Invalid dimension -5.0 mm" in diag_debug


def test_domain_error_subclasses():
    """Test all error subclasses instantiate with appropriate categories and defaults."""
    e_scene = CADSceneError(101, "Scene Failed", "Cannot load")
    assert e_scene.category == "Scene"

    e_ui = CADUIError(301, "UI Failed", "Bad tag")
    assert e_ui.category == "UI"

    e_asm = CADAssemblyError(401, "Assembly Failed", "Unsolvable constraint")
    assert e_asm.category == "Assembly"

    e_exp = CADExportError(501, "Export Failed", "Write error")
    assert e_exp.category == "Export"


def test_collab_bridge_new_endpoints():
    """Verify CollabBridge handles /schema, /scene/tree, /diagnostics/last-error, and /action/validate."""
    test_port = 8991
    bridge = CollabBridge(port=test_port)
    started = bridge.start()
    assert started, "Bridge failed to bind to port"

    try:
        base_url = f"http://127.0.0.1:{bridge.port}"

        # 1. /schema
        req = urllib.request.Request(f"{base_url}/schema", headers={"User-Agent": "TestClient"})
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert data["status"] == "ok"
            assert "primitives" in data
            assert "BoxModel" in data["primitives"]

        # 2. /api/schema with ?type=
        req = urllib.request.Request(f"{base_url}/api/schema?type=CylinderModel", headers={"User-Agent": "TestClient"})
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert data["status"] == "ok"
            assert data["type"] == "CylinderModel"
            assert "radius" in data["schema"]["parameters"]

        # 3. /schema unknown type -> 404
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            req = urllib.request.Request(f"{base_url}/schema?type=NonExistent", headers={"User-Agent": "TestClient"})
            urllib.request.urlopen(req, timeout=3.0)
        assert exc_info.value.code == 404

        # 4. /scene/tree (when no model is loaded)
        req = urllib.request.Request(f"{base_url}/scene/tree", headers={"User-Agent": "TestClient"})
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert "active_scene" in data
            assert data["tree"] is None

        # 5. /diagnostics/last-error (initially None)
        req = urllib.request.Request(f"{base_url}/diagnostics/last-error", headers={"User-Agent": "TestClient"})
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert data["status"] == "ok"
            assert data["last_error"] is None

        # Set last error on bridge and query again
        test_err = CADSceneError(105, "Test Failure", "Simulated scene crash")
        bridge.set_last_error(test_err)
        assert bridge.get_last_error() is not None
        assert bridge.get_last_error()["code"] == 105

        req = urllib.request.Request(f"{base_url}/api/diagnostics/last-error", headers={"User-Agent": "TestClient"})
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert data["status"] == "ok"
            assert data["last_error"]["code"] == 105

        # 6. /action/validate (dry run validation)
        req = urllib.request.Request(
            f"{base_url}/action/validate",
            data=json.dumps({"type": "check", "scene": "test"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "TestClient"},
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert data["status"] == "ok"
            assert "valid" in data

    finally:
        bridge.stop()


def test_collab_bridge_scene_tree_with_objects():
    """Verify get_scene_tree formats hierarchical models correctly."""
    bridge = CollabBridge(port=8992)
    b1 = BoxModel(length=10, width=10, height=10, name="ChildBox")
    grp = ObjectGroup(name="RootGroup", objects=[b1])

    class DummyApp:
        class ActiveScene:
            def get_model(self):
                return grp
        active_scene = ActiveScene()

    bridge.app = DummyApp()
    bridge.update_scene("DummyScene", None)

    tree_data = bridge.get_scene_tree()
    assert tree_data["active_scene"] == "DummyScene"
    assert tree_data["tree"] is not None
    assert tree_data["tree"]["name"] == "RootGroup"
    assert len(tree_data["tree"]["children"]) == 1
    assert tree_data["tree"]["children"][0]["name"] == "ChildBox"
    assert tree_data["tree"]["children"][0]["type"] == "BoxModel"


def test_introspection_cli_runner(capsys):
    """Verify CLI subcommands info, schema, and new-scene execute cleanly."""
    # 1. info --primitives
    code = run_introspection_cli(["info", "--primitives"])
    assert code == 0
    out = capsys.readouterr().out
    assert "BoxModel" in out
    assert "SphereModel" in out

    # 2. info --operations
    code = run_introspection_cli(["info", "--operations"])
    assert code == 0
    out = capsys.readouterr().out
    assert "ExtrusionModel" in out
    assert "CSG" in out

    # 3. schema BoxModel (human and json)
    code = run_introspection_cli(["schema", "BoxModel"])
    assert code == 0
    out = capsys.readouterr().out
    assert "=== Schema: BoxModel ===" in out
    assert "length" in out

    code = run_introspection_cli(["schema", "BoxModel", "--json"])
    assert code == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["name"] == "BoxModel"
    assert "parameters" in data

    # 4. new-scene
    with tempfile.NamedTemporaryFile(suffix=".py", delete=False) as tf:
        tmp_path = tf.name

    try:
        code = run_introspection_cli(["new-scene", "--type", "parametric", "-o", tmp_path])
        assert code == 0
        content = Path(tmp_path).read_text(encoding="utf-8")
        assert "BaseScene" in content
        assert "construct_model" in content
    finally:
        if Path(tmp_path).exists():
            Path(tmp_path).unlink()


def test_cad_check_cli_with_debug():
    """Verify cad check CLI executes with --debug flag without error."""
    code = check_main(["--all", "--debug"])
    assert code == 0


def test_all_pyi_type_stubs_syntax():
    """Verify all .pyi type stubs across cad package are syntactically valid and non-empty."""
    cad_dir = Path(__file__).parent.parent
    pyi_files = [p for p in cad_dir.glob("**/*.pyi") if ".venv" not in p.parts]
    assert len(pyi_files) >= 20, f"Expected at least 20 .pyi files, found {len(pyi_files)}"

    for pyi_path in pyi_files:
        code = pyi_path.read_text(encoding="utf-8")
        assert len(code.strip()) > 0, f"Empty .pyi file found: {pyi_path}"
        try:
            tree = ast.parse(code, filename=str(pyi_path))
            assert tree is not None
        except SyntaxError as e:
            pytest.fail(f"Syntax error in type stub {pyi_path.relative_to(cad_dir)}: {e}")


def test_version_module():
    """Verify cad.version module and root version.py define consistent semver strings."""
    try:
        from cad.version import __version__, VERSION
        import cad
    except (ImportError, ModuleNotFoundError):
        from cad.version import __version__, VERSION
        import __init__ as cad

    assert isinstance(__version__, str)
    assert len(__version__.split(".")) >= 3
    assert VERSION == __version__
    assert cad.__version__ == __version__
    assert getattr(cad, "VERSION", None) == __version__

    root_version_file = Path(__file__).resolve().parent.parent.parent / "version.py"
    if root_version_file.exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location("root_version", str(root_version_file))
        root_v = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(root_v)
        assert isinstance(root_v.__version__, str)
        assert len(root_v.__version__.split(".")) >= 3
        assert root_v.VERSION == root_v.__version__


def test_cli_commands_version_flags(capsys):
    """Verify cad, cad-save, cad-check, and cad-bridge CLI entrypoints support -v, -V, --version and exit with code 0."""
    try:
        from cad.view import main as view_main
        from cad.save import main as save_main
        from cad.check import main as check_main
        from cad.core.bridge.bridge import main as bridge_main
        from cad import __version__
    except (ImportError, ModuleNotFoundError):
        from cad.view import main as view_main
        from cad.save import main as save_main
        from cad.check import main as check_main
        from cad.core.bridge.bridge import main as bridge_main
        from __init__ import __version__

    # 1. view.py / cad
    for flag in ["-v", "-V", "--version", "version"]:
        with pytest.raises(SystemExit) as exc_info:
            view_main([flag])
        assert exc_info.value.code == 0
        captured = capsys.readouterr().out
        assert __version__ in captured
        assert "cad" in captured

    # 2. save.py / cad-save
    for flag in ["-v", "-V", "--version"]:
        with pytest.raises(SystemExit) as exc_info:
            save_main([flag])
        assert exc_info.value.code == 0
        captured = capsys.readouterr().out
        assert __version__ in captured
        assert "cad-save" in captured

    # 3. check.py / cad-check
    for flag in ["-v", "-V", "--version"]:
        with pytest.raises(SystemExit) as exc_info:
            check_main([flag])
        assert exc_info.value.code == 0
        captured = capsys.readouterr().out
        assert __version__ in captured
        assert "cad-check" in captured

    # 4. bridge.py / cad-bridge
    for flag in ["-v", "-V", "--version"]:
        with pytest.raises(SystemExit) as exc_info:
            bridge_main([flag])
        assert exc_info.value.code == 0
        captured = capsys.readouterr().out
        assert __version__ in captured
        assert "cad-bridge" in captured


class TestSkillInstaller:
    """Tests for cad.skills.install_skill() and cad --install-skill CLI."""

    @pytest.fixture()
    def _imports(self):
        try:
            from cad.skills.install import install_skill, get_skill_dir, list_agents, _AGENT_PATHS
        except (ImportError, ModuleNotFoundError):
            from cad.skills.install import install_skill, get_skill_dir, list_agents, _AGENT_PATHS
        return install_skill, get_skill_dir, list_agents, _AGENT_PATHS

    # ------------------------------------------------------------------
    # Source directory
    # ------------------------------------------------------------------

    def test_get_skill_dir_exists(self, _imports):
        _, get_skill_dir, _, _ = _imports
        skill_dir = get_skill_dir()
        assert skill_dir.exists(), f"Bundled skill dir missing: {skill_dir}"
        assert (skill_dir / "SKILL.md").exists(), "SKILL.md not found in bundled skill"

    # ------------------------------------------------------------------
    # list_agents
    # ------------------------------------------------------------------

    def test_list_agents_returns_known_agents(self, _imports):
        _, _, list_agents, _ = _imports
        agents = list_agents()
        for expected in ("antigravity", "claude", "cursor", "windsurf", "copilot"):
            assert expected in agents
        # alias 'agy' should not appear in the public list
        assert "agy" not in agents

    # ------------------------------------------------------------------
    # print destination
    # ------------------------------------------------------------------

    def test_print_returns_source_dir(self, _imports, capsys):
        fn, get_skill_dir, _, _ = _imports
        result = fn(destination="print")
        assert result == get_skill_dir()
        out = capsys.readouterr().out
        assert str(get_skill_dir()) in out

    # ------------------------------------------------------------------
    # Workspace installs — all agent presets
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("agent,expected_subdir", [
        ("antigravity", ".agents/skills"),
        ("agy",         ".agents/skills"),
        ("claude",      ".claude/skills"),
        ("cursor",      ".cursor/rules"),
        ("windsurf",    ".windsurf/skills"),
        ("copilot",     ".github/instructions"),
    ])
    def test_workspace_install_agent_paths(self, tmp_path, _imports, monkeypatch, agent, expected_subdir):
        fn, _, _, _ = _imports
        (tmp_path / ".git").mkdir()
        try:
            from cad.skills import install as install_mod
        except (ImportError, ModuleNotFoundError):
            from cad.skills import install as install_mod
        monkeypatch.setattr(install_mod, "find_workspace_root", lambda *a, **kw: tmp_path)

        result = fn(destination="workspace", agent=agent, folder_name="cad-tool")

        assert result.exists()
        rel = result.relative_to(tmp_path)
        assert str(rel).replace("\\", "/").startswith(expected_subdir), (
            f"agent='{agent}' expected subdir '{expected_subdir}', got '{rel}'"
        )
        assert result.name == "cad-tool"
        assert (result / "SKILL.md").exists()

    # ------------------------------------------------------------------
    # folder_name override
    # ------------------------------------------------------------------

    def test_folder_name_override_workspace(self, tmp_path, _imports, monkeypatch):
        fn, _, _, _ = _imports
        try:
            from cad.skills import install as install_mod
        except (ImportError, ModuleNotFoundError):
            from cad.skills import install as install_mod
        monkeypatch.setattr(install_mod, "find_workspace_root", lambda *a, **kw: tmp_path)

        result = fn(destination="workspace", agent="antigravity", folder_name="my-company-cad")

        assert result.name == "my-company-cad"
        assert (result / "SKILL.md").exists()

    def test_folder_name_override_global(self, tmp_path, _imports, monkeypatch):
        fn, _, _, _ = _imports
        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)

        result = fn(destination="global", agent="antigravity", folder_name="acme-cad")

        assert result.name == "acme-cad"
        assert (result / "SKILL.md").exists()

    # ------------------------------------------------------------------
    # Global installs
    # ------------------------------------------------------------------

    def test_global_install_antigravity(self, tmp_path, _imports, monkeypatch):
        fn, _, _, _ = _imports
        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)

        result = fn(destination="global", agent="antigravity", folder_name="cad-tool")

        assert result == tmp_path / ".gemini" / "config" / "skills" / "cad-tool"
        assert (result / "SKILL.md").exists()

    def test_global_install_claude(self, tmp_path, _imports, monkeypatch):
        fn, _, _, _ = _imports
        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)

        result = fn(destination="global", agent="claude", folder_name="cad-tool")

        assert result == tmp_path / ".claude" / "skills" / "cad-tool"
        assert (result / "SKILL.md").exists()

    # ------------------------------------------------------------------
    # Agents without a file-based global path
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("agent", ["cursor", "windsurf", "copilot"])
    def test_global_install_no_file_based_path_raises(self, _imports, agent):
        fn, _, _, _ = _imports
        with pytest.raises(ValueError, match="file-based global"):
            fn(destination="global", agent=agent)

    # ------------------------------------------------------------------
    # Unknown agent
    # ------------------------------------------------------------------

    def test_unknown_agent_raises(self, _imports):
        fn, _, _, _ = _imports
        with pytest.raises(ValueError, match="Unknown agent"):
            fn(destination="workspace", agent="nonexistent-agent-xyz")

    # ------------------------------------------------------------------
    # Custom target_path override
    # ------------------------------------------------------------------

    def test_custom_target_path(self, tmp_path, _imports):
        fn, _, _, _ = _imports
        custom = tmp_path / "custom" / "location" / "cad-tool"

        result = fn(target_path=custom)

        assert result == custom
        assert (result / "SKILL.md").exists()

    def test_custom_destination_auto_appends_folder(self, tmp_path, _imports):
        """When destination is a plain dir path (not ending in folder_name), the folder is appended."""
        fn, _, _, _ = _imports
        base = tmp_path / "my-skills"

        result = fn(destination=str(base), folder_name="cad-tool")

        assert result.name == "cad-tool"
        assert result.parent == base
        assert (result / "SKILL.md").exists()

    # ------------------------------------------------------------------
    # Idempotent — installing onto source doesn't crash
    # ------------------------------------------------------------------

    def test_install_onto_source_is_noop(self, _imports, capsys):
        fn, get_skill_dir, _, _ = _imports
        result = fn(target_path=get_skill_dir())
        assert result == get_skill_dir()
        out = capsys.readouterr().out
        assert "already present" in out

    # ------------------------------------------------------------------
    # CLI passthrough via view.py --install-skill
    # ------------------------------------------------------------------

    def test_view_cli_install_skill_print(self, capsys):
        """cad --install-skill print exits cleanly and prints the skill path."""
        try:
            from cad.view import main as view_main
        except (ImportError, ModuleNotFoundError):
            from cad.view import main as view_main

        view_main(["--install-skill", "print"])
        out = capsys.readouterr().out
        assert "cad-tool" in out

    def test_view_cli_install_skill_with_agent_and_folder(self, tmp_path, capsys, monkeypatch):
        """cad --install-skill workspace --agent claude --folder-name x installs to .claude/skills/x."""
        try:
            from cad.view import main as view_main
            from cad.skills import install as install_mod
        except (ImportError, ModuleNotFoundError):
            from cad.view import main as view_main
            from cad.skills import install as install_mod
        monkeypatch.setattr(install_mod, "find_workspace_root", lambda *a, **kw: tmp_path)

        view_main(["--install-skill", "workspace", "--agent", "claude", "--folder-name", "test-cad"])

        installed = tmp_path / ".claude" / "skills" / "test-cad"
        assert installed.exists(), f"Expected install at {installed}"
        assert (installed / "SKILL.md").exists()

    def test_skills_installer_cli_version_flag(self, capsys):
        """python -m cad.skills -v prints the installer version."""
        try:
            from cad.skills.install import main as install_main
            from cad import __version__
        except (ImportError, ModuleNotFoundError):
            from cad.skills.install import main as install_main
            from __init__ import __version__

        with pytest.raises(SystemExit) as exc_info:
            install_main(["-v"])
        assert exc_info.value.code == 0
        out = capsys.readouterr().out
        assert __version__ in out

    def test_skills_installer_cli_list_agents(self, capsys):
        """python -m cad.skills --list-agents prints supported agents."""
        try:
            from cad.skills.install import main as install_main
        except (ImportError, ModuleNotFoundError):
            from cad.skills.install import main as install_main

        install_main(["--list-agents"])
        out = capsys.readouterr().out
        assert "antigravity" in out
        assert "claude" in out
        assert "cursor" in out

    def test_view_cli_list_skills_and_install_all_or_single(self, tmp_path, capsys, monkeypatch):
        """cad --list-skills, --install-skills, and --skill cad-rigging install bundled skills."""
        from cad.view import main as view_main
        from cad.skills import install as install_mod, list_bundled_skills

        bundled = list_bundled_skills()
        assert "cad-tool" in bundled
        assert "cad-rigging" in bundled

        view_main(["--list-skills"])
        out = capsys.readouterr().out
        assert "cad-tool" in out
        assert "cad-rigging" in out

        # Single skill install via --skill
        ws_single = tmp_path / "single"
        ws_single.mkdir()
        monkeypatch.setattr(install_mod, "find_workspace_root", lambda *a, **kw: ws_single)
        view_main(["--install-skill", "workspace", "--skill", "cad-rigging"])
        assert (ws_single / ".agents" / "skills" / "cad-rigging" / "SKILL.md").exists()
        assert not (ws_single / ".agents" / "skills" / "cad-tool").exists()

        # Default / --install-skills / --all installs all bundled skills
        ws_all = tmp_path / "all"
        ws_all.mkdir()
        monkeypatch.setattr(install_mod, "find_workspace_root", lambda *a, **kw: ws_all)
        view_main(["--install-skills", "workspace", "--agent", "claude"])
        for sk in bundled:
            assert (ws_all / ".claude" / "skills" / sk / "SKILL.md").exists()

    def test_pyproject_bundles_all_cad_skills(self):
        """Ensure cad/pyproject.toml package-data includes all bundled skills, not only cad-tool."""
        pyproject_text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8")
        assert '"skills/**/*"' in pyproject_text
        assert '"skills/cad-tool/**/*"' not in pyproject_text


# ==============================================================================
# Runtime Introspection CLI and Schema Coverage
# ==============================================================================



def test_introspection_full_coverage(capsys):
    # 1. run_introspection_cli with empty argv
    assert run_introspection_cli([]) == 1
    capsys.readouterr()

    # 2. run_introspection_cli info --json
    assert run_introspection_cli(["info", "--json"]) == 0
    captured = capsys.readouterr().out
    assert "primitives" in json.loads(captured)

    # 3. run_introspection_cli schema config formatted
    assert run_introspection_cli(["schema", "config"]) == 0
    captured = capsys.readouterr().out
    assert "CAD Workspace Configuration" in captured

    # 4. run_introspection_cli schema unknown entity
    assert run_introspection_cli(["schema", "NonExistentThing"]) == 1

    # 5. run_introspection_cli new-scene without output file (prints to stdout)
    assert run_introspection_cli(["new-scene", "--type", "parametric"]) == 0
    captured = capsys.readouterr().out
    assert "class" in captured

    # 6. run_introspection_cli unknown subcommand
    assert run_introspection_cli(["bogus_cmd"]) == 1

    # 7. get_schema_for_type for various keywords
    assert get_schema_for_type("cad.config") is not None
    assert get_schema_for_type("workspace") is not None
    assert get_schema_for_type(".cadrc") is not None
    assert get_schema_for_type("RoundedBoxModel") is not None


def test_introspection_inspect_mesh_file(tmp_path):
    """Verify cad info --mesh CLI and inspect_mesh_file for STL and 3MF."""
    from cad.core.introspection import inspect_mesh_file, run_introspection_cli
    from cad.core.io import CADExporter
    from cad.scene import BoxModel

    stl_path = tmp_path / "box.stl"
    tmf_path = tmp_path / "box.3mf"
    box = BoxModel(20.0, 10.0, 5.0)
    CADExporter.export(box, stl_path, file_format="stl")
    CADExporter.export(box, tmf_path, file_format="3mf")

    stl_info = inspect_mesh_file(stl_path)
    assert stl_info["format"] == "stl"
    assert stl_info["is_watertight"] is True
    assert stl_info["extents_mm"] == [20.0, 10.0, 5.0]

    tmf_info = inspect_mesh_file(tmf_path)
    assert tmf_info["format"] == "3mf"
    assert len(tmf_info["objects"]) >= 1

    assert run_introspection_cli(["info", "--mesh", str(stl_path), "--json"]) == 0
    assert run_introspection_cli(["info", "--mesh", str(tmf_path)]) == 0
    assert run_introspection_cli(["info", "--mesh", str(tmp_path / "missing.stl")]) == 1


# ==============================================================================
# 3. core.modeling.features
# ==============================================================================
