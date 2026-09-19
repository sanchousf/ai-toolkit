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
    from core.introspection import (
        get_primitives_schema,
        get_operations_schema,
        get_schema_for_type,
        generate_scene_template,
        run_introspection_cli,
    )
    from core.common.errors import (
        CADDomainError,
        CADSceneError,
        CADGeometryError,
        CADUIError,
        CADAssemblyError,
        CADExportError,
        extract_location_from_exc,
    )
    from core.bridge import CollabBridge
    from check import validate_scene, main as check_main
    from scene import BaseScene, BoxModel, ObjectGroup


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


def test_cli_commands_version_flags(capsys):
    """Verify cad, cad-save, cad-check, and cad-bridge CLI entrypoints support -v, -V, --version and exit with code 0."""
    try:
        from cad.view import main as view_main
        from cad.save import main as save_main
        from cad.check import main as check_main
        from cad.core.bridge.bridge import main as bridge_main
        from cad import __version__
    except (ImportError, ModuleNotFoundError):
        from view import main as view_main
        from save import main as save_main
        from check import main as check_main
        from core.bridge.bridge import main as bridge_main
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

