"""
Unit Tests for CAD Core Engine, CADPart, CADAssembly, and SceneLoader.
Validates the decoupled 3D architecture, modular subpackages, and arbitrary disk scene loading.
"""

import math
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import pytest

TESTS_DIR = Path(__file__).resolve().parent
CAD_DIR = TESTS_DIR.parent
if str(CAD_DIR) not in sys.path:
    sys.path.insert(0, str(CAD_DIR))

from cad.core.geometry import (
    MeshObject,
    ObjectGroup,
    CADPart,
    CADAssembly,
    OriginMode,
    CSGOperation,
)
from cad.core.geometry.vector import Vector3, Axis
from cad.core.primitives import (
    BoxModel,
    SphereModel,
    CylinderModel,
    CapsuleModel,
    ConeModel,
    TorusModel,
)
from cad.core.sdf import SDFModel, SDFGroup, UnionOp, DifferenceOp
from cad.core.scratchpad import SceneScratchpad, DrawStroke
from cad.core.bridge import CollabBridge
from cad.scene import (
    BaseScene,
    SceneEntry,
    SceneLoader,
    load_scene_from_file,
    discover_scenes,
    resolve_scene,
)


def test_cad_part_and_assembly():
    """Verify CADPart and CADAssembly inheritance, materials, and hierarchy."""
    part1 = CADPart(name="MountingPlate", material="Aluminum 6061")
    box = BoxModel(length=100.0, width=50.0, height=10.0, origin_mode=OriginMode.GROUND)
    part1.vertices = box.vertices
    part1.faces = box.faces
    part1.recompute_normals()

    assert part1.name == "MountingPlate"
    assert part1.material == "Aluminum 6061"
    assert part1.vertex_count == 8
    assert part1.face_count == 12

    part2 = CADPart(name="ShaftPin", material="Steel 316L")
    cyl = CylinderModel(radius=5.0, height=30.0, origin_mode=OriginMode.GROUND)
    part2.vertices = cyl.vertices
    part2.faces = cyl.faces
    part2.recompute_normals()
    part2.translate(0, 0, 10.0)

    assembly = CADAssembly(name="MechanicalSubassembly", objects=[part1, part2])
    assert len(assembly) == 2
    assert assembly.name == "MechanicalSubassembly"

    # Compound bounding box
    min_xyz, max_xyz, size_xyz = assembly.bounding_box
    assert size_xyz[0] >= 100.0
    assert size_xyz[2] >= 40.0


def test_scratchpad_decoupled_annotations():
    """Verify SceneScratchpad produces pure 3D summary with normal, length, and bounds."""
    scratchpad = SceneScratchpad()
    stroke = DrawStroke(stroke_id=1)

    # 3 collinear points on XY plane
    stroke.add_point((100, 100), np.array([0.0, 0.0, 5.0], dtype=np.float32))
    stroke.add_point((150, 100), np.array([10.0, 0.0, 5.0], dtype=np.float32))
    stroke.add_point((200, 100), np.array([20.0, 0.0, 5.0], dtype=np.float32))
    scratchpad.strokes.append(stroke)

    summary = scratchpad.get_annotations_summary()
    assert summary["stroke_count"] == 1
    s0 = summary["strokes"][0]
    assert s0["stroke_id"] == 1
    assert s0["point_count"] == 3
    assert s0["length_mm"] == 20.0
    assert s0["bounds_3d"]["size_mm"] == [20.0, 0.0, 0.0]
    assert s0["centroid_3d"] == [10.0, 0.0, 5.0]
    assert "normal_3d" in s0
    # No floor_uv should be present since no scene with room dimensions was attached
    assert "floor_uv" not in s0


def test_scene_loader_from_arbitrary_temp_file():
    """Verify loading a scene from an arbitrary standalone file outside the repository."""
    scene_code = """
from cad.scene import BaseScene
from cad.core.primitives import CylinderModel

class DynamicExternalScene(BaseScene):
    name = "External Flange Part"
    def __init__(self):
        super().__init__()
        self.cyl = CylinderModel(radius=12.0, height=25.0)
    def get_model(self):
        return self.cyl
"""
    with tempfile.NamedTemporaryFile(suffix=".py", delete=False, mode="w", encoding="utf-8") as f:
        f.write(scene_code)
        temp_path = Path(f.name)

    try:
        entry = load_scene_from_file(temp_path)
        assert entry.display_name == "External Flange Part"
        assert entry.stem == temp_path.stem

        inst = entry.factory()
        assert isinstance(inst, BaseScene)
        model = inst.get_model()
        assert model.vertex_count > 0

        # Test reload capability
        reloaded = entry.reload()
        assert isinstance(reloaded, BaseScene)
    finally:
        try:
            temp_path.unlink()
        except Exception:
            pass


def test_scene_resolver_flexible_matching():
    """Verify resolving scenes by direct file path, name, or stem."""
    scenes_dir = CAD_DIR / "scenes"
    discovered = discover_scenes([scenes_dir])
    assert len(discovered) >= 1

    # Match by stem
    name, entry = resolve_scene(discovered, "test")
    assert entry.stem == "test"

    # Default fallback (first available)
    first_name, first_entry = resolve_scene(discovered, None)
    assert first_entry is not None


def test_core_and_scene_modular_imports():
    """Verify modular imports from cad.core and scene packages."""
    from cad.core.geometry.object import MeshObject
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.primitives import BoxModel, SphereModel
    from cad.scene.base import BaseScene
    from cad.core.bridge import CollabBridge
    from cad.core.scratchpad import SceneScratchpad

    assert MeshObject is not None
    assert BoxModel is not None
    assert BaseScene is not None
    assert CollabBridge is not None
    assert SceneScratchpad is not None


def test_cad_constants():
    """Verify CAD numerical and geometric constants and import paths."""
    import cad.core
    import cad.core.common
    from cad.core.common.constants import (
        GEOMETRIC_TOLERANCE,
        MIN_FEATURE_SIZE,
        BLEND_EPSILON,
        DEFAULT_GRADIENT_EPS,
        EPSILON,
    )

    assert GEOMETRIC_TOLERANCE == 1e-4
    assert MIN_FEATURE_SIZE == 1e-4
    assert BLEND_EPSILON == 1e-4
    assert DEFAULT_GRADIENT_EPS == 1e-4
    assert EPSILON == 1e-4

    # Check re-exports from cad.core and cad.core.common
    assert cad.core.GEOMETRIC_TOLERANCE == GEOMETRIC_TOLERANCE
    assert cad.core.MIN_FEATURE_SIZE == MIN_FEATURE_SIZE
    assert cad.core.BLEND_EPSILON == BLEND_EPSILON
    assert cad.core.DEFAULT_GRADIENT_EPS == DEFAULT_GRADIENT_EPS
    assert cad.core.EPSILON == EPSILON

    assert cad.core.common.GEOMETRIC_TOLERANCE == GEOMETRIC_TOLERANCE
    assert cad.core.common.MIN_FEATURE_SIZE == MIN_FEATURE_SIZE
    assert cad.core.common.BLEND_EPSILON == BLEND_EPSILON
    assert cad.core.common.DEFAULT_GRADIENT_EPS == DEFAULT_GRADIENT_EPS
    assert cad.core.common.EPSILON == EPSILON


def test_scene_loader_expanduser_support(monkeypatch, tmp_path):
    """Verify ~ path expansion works in discover_scenes, load_scene_from_file, and resolve_scene."""
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir()
    scenes_subdir = fake_home / "my_scenes"
    scenes_subdir.mkdir()

    scene_code = """
from cad.scene import BaseScene
from cad.core.geometry import MeshObject

class CustomHomeScene(BaseScene):
    name = "Custom Home Scene"
    def get_model(self):
        return MeshObject("HomeMesh")
"""
    scene_file = scenes_subdir / "custom_home.py"
    scene_file.write_text(scene_code)

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))

    # Test discover_scenes with ~/my_scenes
    discovered = discover_scenes(directories=["~/my_scenes"])
    assert len(discovered) >= 1
    key = next(k for k in discovered if "Custom Home Scene" in k or "custom_home" in k)
    assert discovered[key].file_path == scene_file.resolve()
    inst = discovered[key].factory()
    try:
        assert inst.name == "Custom Home Scene"
    finally:
        if hasattr(inst, "close"):
            inst.close()

    # Test load_scene_from_file with ~/my_scenes/custom_home.py
    entry = load_scene_from_file("~/my_scenes/custom_home.py", sandbox=False)
    assert entry.cls.name == "Custom Home Scene"

    # Test resolve_scene with ~/my_scenes/custom_home.py
    _, resolved = resolve_scene({}, "~/my_scenes/custom_home.py")
    assert resolved.file_path == scene_file.resolve()

    # Test SceneLoader init with ~/my_scenes
    loader = SceneLoader(directories=["~/my_scenes"])
    assert len(loader.scenes) >= 1


def test_empty_scene_fallback_in_empty_dir(tmp_path):
    """Verify viewer handles directory with no scenes without crashing."""
    from cad.view import SceneViewerApp, EmptyScene

    empty_dir = tmp_path / "empty_scenes_dir"
    empty_dir.mkdir()

    app = SceneViewerApp(scenes_dir=empty_dir, use_opengl=False, start_bridge=False)
    try:
        assert len(app.scene_entries) == 1
        entry = list(app.scene_entries.values())[0]
        assert issubclass(entry.cls, EmptyScene)
        assert isinstance(app.active_scene, EmptyScene)
        assert app.get_model_safe() is not None
    finally:
        if getattr(app, "bridge", None) is not None:
            app.bridge.stop()


def test_view_cli_argument_resolution(tmp_path):
    """Verify view.py CLI target resolution for directories, files, scene names, and cwd."""
    from cad.view import main
    from unittest.mock import patch

    # 1. No arguments: defaults scenes_dir to Path.cwd()
    with patch("sys.argv", ["view.py"]), \
         patch("cad.view.SceneViewerApp") as mock_app:
        main()
        mock_app.assert_called_once()
        _, kwargs = mock_app.call_args
        assert kwargs["scenes_dir"] == str(Path.cwd().resolve())
        assert kwargs["initial_scene"] is None

    # 2. Directory target
    test_dir = tmp_path / "custom_dir"
    test_dir.mkdir()
    with patch("sys.argv", ["view.py", str(test_dir)]), \
         patch("cad.view.SceneViewerApp") as mock_app:
        main()
        _, kwargs = mock_app.call_args
        assert kwargs["scenes_dir"] == str(test_dir.resolve())

    # 3. File target
    test_file = tmp_path / "custom_scene.py"
    test_file.touch()
    with patch("sys.argv", ["view.py", str(test_file)]), \
         patch("cad.view.SceneViewerApp") as mock_app:
        main()
        _, kwargs = mock_app.call_args
        assert kwargs["scene_file"] == str(test_file.resolve())

    # 4. Scene name target
    with patch("sys.argv", ["view.py", "MySceneName"]), \
         patch("cad.view.SceneViewerApp") as mock_app:
        main()
        _, kwargs = mock_app.call_args
        assert kwargs["initial_scene"] == "MySceneName"





# ==============================================================================
# Domain Error and Traceback Extraction Coverage
# ==============================================================================
from unittest.mock import patch, MagicMock
from cad.core.common.errors import CADDomainError, extract_location_from_exc


def test_errors_full_coverage():
    # 1. code as string, no message
    err1 = CADDomainError("only message", title="MyTitle")
    assert err1.code == 100
    assert err1.title == "MyTitle"
    assert err1.message == "only message"

    # Invalid code
    err_bad = CADDomainError(code="not_int", message="msg")
    assert err_bad.code == 100

    # 2. no message at all
    err2 = CADDomainError(code=102, title="T")
    assert err2.message == ""

    # 3. Class name not CAD...Error -> category is General
    class OtherError(CADDomainError):
        pass

    assert OtherError("msg").category == "General"

    class CADError(CADDomainError):
        pass

    assert CADError("msg").category == "General"

    # 4. to_dict with __traceback__ on self
    try:
        raise CADDomainError(101, "Test", "Msg")
    except CADDomainError as e:
        d = e.to_dict()
        assert d["traceback"] is not None
        diag = e.format_diagnostic(show_traceback=True)
        assert "Call Stack:" in diag

    # 5. extract_location_from_exc branches
    class DummyNoTB(Exception):
        pass

    e_notb = DummyNoTB()
    assert extract_location_from_exc(e_notb) is None

    # Traceback handling
    try:
        raise ValueError("inner")
    except ValueError as exc:
        e_tb = exc

    with patch("traceback.extract_tb", return_value=[]):
        assert extract_location_from_exc(e_tb) is None

    # Only cad frames
    fake_frame = MagicMock()
    fake_frame.filename = "cad/core/something.py"
    fake_frame.lineno = 42
    with patch("traceback.extract_tb", return_value=[fake_frame]):
        loc = extract_location_from_exc(e_tb)
        assert loc == "cad/core/something.py: line 42"


# ==============================================================================
# 2. core.introspection
# ==============================================================================


def test_normalize_color_utility():
    """Verify normalize_color utility function across all input variations."""
    from cad.core.common.color import normalize_color
    from cad.core.common.constants import DEFAULT_CAD_COLOR

    # 1. None input
    assert normalize_color(None) == DEFAULT_CAD_COLOR
    assert normalize_color(None, default=None) is None
    custom_def = (10, 20, 30, 40)
    assert normalize_color(None, default=custom_def) == custom_def

    # 3. Empty sequence
    assert normalize_color([]) == DEFAULT_CAD_COLOR
    assert normalize_color([], default=None) is None

    # 4. Floats normalized (0.0 .. 1.0)
    res_rgb_f = normalize_color([0.2, 0.4, 0.8])
    assert res_rgb_f == (51, 102, 204, 255)
    res_rgba_f = normalize_color([0.2, 0.4, 0.8, 0.5])
    assert res_rgba_f == (51, 102, 204, 128)

    # 5. Integers (0 .. 255)
    assert normalize_color([255, 128, 64]) == (255, 128, 64, 255)
    assert normalize_color([255, 128, 64, 100]) == (255, 128, 64, 100)

    # 6. Single channel (grayscale)
    assert normalize_color([0.5]) == (128, 128, 128, 255)
    assert normalize_color([128]) == (128, 128, 128, 255)

    # 7. Two channels (grayscale + alpha)
    assert normalize_color([0.5, 0.8]) == (128, 128, 128, 204)
    assert normalize_color([128, 200]) == (128, 128, 128, 200)

    # 8. Extra channels (5+)
    assert normalize_color([10, 20, 30, 40, 50, 60]) == (10, 20, 30, 40)

    # 9. Hex strings (#RGB, #RGBA, #RRGGBB, #RRGGBBAA)
    assert normalize_color("#F00") == (255, 0, 0, 255)
    assert normalize_color("#F08C") == (255, 0, 136, 204)
    assert normalize_color("#3465A4") == (52, 101, 164, 255)
    assert normalize_color("#12345678") == (18, 52, 86, 120)

    # 10. Invalid input exception fallback
    assert normalize_color("invalid_color_string") == DEFAULT_CAD_COLOR
    assert normalize_color("invalid_color_string", default=None) is None
    assert normalize_color([object()]) == DEFAULT_CAD_COLOR


def test_vector3_and_axis_operations():
    """Verify Vector3 arithmetic, numpy conversions, reductions, and Axis vector parsing."""
    # Constructors & Reductions
    v = Vector3(1.0, 2.0, 3.0)
    assert v.x == 1.0 and v.y == 2.0 and v.z == 3.0
    reduced = v.__reduce__()
    assert reduced[0] is Vector3 and reduced[1] == (1.0, 2.0, 3.0)

    # Array representations
    arr = np.asarray(v)
    assert isinstance(arr, np.ndarray) and len(arr) == 3
    assert np.allclose(v.to_np_array(), [1, 2, 3])
    assert np.allclose(v.to_numpy(), [1, 2, 3])
    assert np.allclose(v.to_array(), [1, 2, 3])
    assert np.allclose(v.as_array(), [1, 2, 3])
    assert np.allclose(v.as_numpy(), [1, 2, 3])
    assert np.allclose(v.numpy, [1, 2, 3])
    assert np.allclose(v.array, [1, 2, 3])
    assert v.to_tuple() == (1.0, 2.0, 3.0)
    assert repr(v) == "Vector3(1, 2, 3)"

    # Arithmetic
    v2 = Vector3(4.0, 5.0, 6.0)
    assert (v + [4, 5, 6]) == Vector3(5, 7, 9)
    assert ([4, 5, 6] + v) == Vector3(5, 7, 9)
    assert v.__add__(5) is NotImplemented
    assert (v - [1, 1, 1]) == Vector3(0, 1, 2)
    assert ([4, 5, 6] - v) == Vector3(3, 3, 3)
    assert v.__sub__(5) is NotImplemented
    assert (-v) == Vector3(-1, -2, -3)
    assert (v * 2.5) == Vector3(2.5, 5.0, 7.5)
    assert (2.5 * v) == Vector3(2.5, 5.0, 7.5)
    assert v.__mul__("bad") is NotImplemented

    v_div = v / 2.0
    assert v_div == Vector3(0.5, 1.0, 1.5)
    assert v.__truediv__("bad") is NotImplemented
    with pytest.raises(ZeroDivisionError):
        _ = v / 0.0

    # Geometric properties
    assert math.isclose(v.magnitude, math.sqrt(14.0))
    assert math.isclose(v.length_squared(), 14.0)
    norm = v.normalized()
    assert math.isclose(norm.length(), 1.0)
    zero_norm = Vector3.ZERO.normalized()
    assert zero_norm == Vector3(0, 0, 0)

    # Dot & Cross
    assert v.dot([1, 0, 0]) == 1.0
    assert Vector3.X.cross(Vector3.Y) == Vector3.Z

    # from_any
    assert Vector3.from_any("Z") == Vector3.Z

    # Axis class conversions
    assert Axis.to_vector(None) == Axis.Z
    assert Axis.to_vector(Vector3(0, 10, 0)) == Vector3.Y
    assert Axis.to_vector("Z") == Axis.Z
    assert Axis.to_vector("+Z") == Axis.Z
    assert Axis.to_vector("POS_Z") == Axis.Z
    assert Axis.to_vector("UP") == Axis.UP
    assert Axis.to_vector("-Z") == Axis.DOWN
    assert Axis.to_vector("NEG_Z") == Axis.DOWN
    assert Axis.to_vector("DOWN") == Axis.DOWN
    assert Axis.to_vector("X") == Axis.X
    assert Axis.to_vector("+X") == Axis.X
    assert Axis.to_vector("POS_X") == Axis.X
    assert Axis.to_vector("RIGHT") == Axis.RIGHT
    assert Axis.to_vector("-X") == Axis.LEFT
    assert Axis.to_vector("NEG_X") == Axis.LEFT
    assert Axis.to_vector("LEFT") == Axis.LEFT
    assert Axis.to_vector("Y") == Axis.Y
    assert Axis.to_vector("+Y") == Axis.Y
    assert Axis.to_vector("POS_Y") == Axis.Y
    assert Axis.to_vector("FORWARD") == Axis.FORWARD
    assert Axis.to_vector("FRONT") == Axis.FORWARD
    assert Axis.to_vector("-Y") == Axis.BACK
    assert Axis.to_vector("NEG_Y") == Axis.BACK
    assert Axis.to_vector("BACK") == Axis.BACK
    assert Axis.to_vector("REAR") == Axis.BACK
    assert Axis.to_vector("0, 0, 1") == Axis.Z
    assert Axis.to_vector("1 0 0") == Axis.X
    with pytest.raises(ValueError):
        Axis.to_vector("0, 0")
    with pytest.raises(ValueError):
        Axis.to_vector("INVALID_STRING")

    assert Axis.to_vector([0, 2, 0]) == Axis.Y
    assert Axis.to_vector((0, 0, 3)) == Axis.Z
    assert Axis.to_vector(np.array([4, 0, 0])) == Axis.X
    with pytest.raises(TypeError):
        Axis.to_vector(12345)
    with pytest.raises(TypeError):
        Axis.to_vector([1, 2])

    assert np.allclose(Axis.to_np_array("X"), [1, 0, 0])
    assert np.allclose(Axis.to_numpy("Y"), [0, 1, 0])


def test_cad_part_and_object_group_keyword_helpers():
    """Verify CADPart.from_mesh and ObjectGroup.from_objects keyword-friendly constructors."""
    from cad.scene import BoxModel, CADPart, ObjectGroup

    box = BoxModel(10.0, 10.0, 10.0)
    part = CADPart.from_mesh(box.vertices.copy(), box.faces.copy(), name="BoxPart")
    assert part.name == "BoxPart"
    assert len(part.vertices) == len(box.vertices)

    grp = ObjectGroup.from_objects([part], name="BoxGroup")
    assert grp.name == "BoxGroup"
    assert len(grp.children) == 1


def test_exporter_and_loader_cover_all_supported_formats():
    """Verify CADExporter and CADLoader dispatch maps cover every format and extension in SUPPORTED_FORMATS."""
    from cad.core.io.formats import SUPPORTED_FORMATS
    from cad.core.io.exporter import CADExporter
    from cad.core.io.loader import CADLoader

    for spec in SUPPORTED_FORMATS:
        keys = [spec.id] + [ext.lstrip(".") for ext in spec.extensions]
        if spec.can_export:
            for key in keys:
                assert key in CADExporter._EXPORT_HANDLERS, f"Missing CADExporter file handler for '{key}'"
                assert callable(CADExporter._EXPORT_HANDLERS[key])
                assert key in CADExporter._EXPORT_BYTES_HANDLERS, f"Missing CADExporter bytes handler for '{key}'"
                assert callable(CADExporter._EXPORT_BYTES_HANDLERS[key])
        if spec.can_import:
            for key in keys:
                assert key in CADLoader._LOAD_HANDLERS, f"Missing CADLoader file handler for '{key}'"
                assert callable(CADLoader._LOAD_HANDLERS[key])
                if spec.category != "scene":
                    assert key in CADLoader._LOAD_BYTES_HANDLERS, f"Missing CADLoader bytes handler for '{key}'"
                    assert callable(CADLoader._LOAD_BYTES_HANDLERS[key])


def test_package_relative_imports_and_pyproject_packages():
    """AST-verify all .py/.pyi relative imports resolve on disk and all subpackages are listed in pyproject.toml."""
    import ast
    from pathlib import Path
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib  # type: ignore[no-redef]

    cad_root = Path(__file__).resolve().parent.parent
    skip_dirs = {".venv", "htmlcov", "__pycache__", "skills", "ci"}

    broken_imports = []
    for ext in ("*.py", "*.pyi"):
        for file_path in sorted(cad_root.rglob(ext)):
            if any(part in skip_dirs for part in file_path.parts):
                continue
            tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level > 0 and node.module:
                    base = file_path.parent
                    for _ in range(node.level - 1):
                        base = base.parent
                    target = base.joinpath(*node.module.split("."))
                    exists = (
                        target.with_suffix(".py").exists()
                        or (target / "__init__.py").exists()
                        or (file_path.suffix == ".pyi" and target.with_suffix(".pyi").exists())
                    )
                    if not exists:
                        broken_imports.append(
                            f"{file_path.relative_to(cad_root)}:{node.lineno} -> {'.' * node.level}{node.module}"
                        )
    assert not broken_imports, f"Broken relative imports found:\n" + "\n".join(broken_imports)

    pyproject_data = tomllib.loads((cad_root / "pyproject.toml").read_text(encoding="utf-8"))
    declared_packages = set(pyproject_data["tool"]["setuptools"]["packages"])
    actual_packages = set()
    for init_file in cad_root.rglob("__init__.py"):
        if any(part in (skip_dirs | {"tests"}) for part in init_file.parts):
            continue
        rel = init_file.parent.relative_to(cad_root)
        pkg = "cad" if str(rel) == "." else "cad." + ".".join(rel.parts)
        actual_packages.add(pkg)

    missing_from_pyproject = sorted(actual_packages - declared_packages)
    assert not missing_from_pyproject, (
        f"Subpackages missing from cad/pyproject.toml [tool.setuptools] packages: {missing_from_pyproject}"
    )


def test_object_group_skinning_properties_and_edge_cases():
    from cad.core.geometry.bone import Bone
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.geometry.skinning import SkinBinding
    from cad.core.geometry.transform import Transform
    from cad.core.primitives import BoxModel

    b1 = BoxModel(10.0, 10.0, 10.0)
    b2 = BoxModel(10.0, 10.0, 10.0).translate(20.0, 0.0, 0.0)
    grp = ObjectGroup("RigGrp", [b1, b2])

    grp.add(grp)
    assert grp not in grp.children

    empty = ObjectGroup("Empty")
    assert empty.signed_distance_local(np.array([0.0, 0.0, 0.0], dtype=np.float32)) == float("inf")
    assert np.all(np.isinf(empty.signed_distance_local(np.zeros((2, 3), dtype=np.float32))))

    bone = Bone(name="Root", length=10.0)
    grp.binding = SkinBinding(bones=[bone], rest_vertices=b1.local_vertices.copy(), target_mesh=grp)
    assert grp.binding is grp.skin_binding
    grp.rest_vertices = b1.local_vertices.copy()
    assert grp.rest_vertices is not None
    grp.rest_transform = np.eye(4, dtype=np.float32)
    assert isinstance(grp.rest_transform, Transform)
    grp.rest_transform = Transform()
    grp.rest_transform = None
    assert grp.rest_transform is None
    grp.show_weights = True
    assert grp.show_weights is True
    grp.weight_bone_index = 0
    assert grp.weight_bone_index == 0
    assert grp.weights is not None
    grp.weights = np.ones((len(b1.local_vertices), 1), dtype=np.float32)
    grp.update_skin()
    grp.reset_pose()
    grp.skin_binding = None
    assert grp.weights is None
