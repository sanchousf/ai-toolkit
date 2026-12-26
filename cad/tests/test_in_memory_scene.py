"""
Comprehensive Unit Tests for In-Memory Scene Creation, Dynamic Code Reloading,
CLI Execution (cad save --code, cad check --code), and Bridge Code IPC.
"""

from __future__ import annotations
import sys
import os
import json
import time
import tempfile
import urllib.request
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cad.scene import (
    BaseScene,
    CadScene,
    SceneEntry,
    load_scene_from_code,
    ModelWrapperScene,
    BoxModel,
    CylinderModel,
)
from cad.core.bridge.bridge import CollabBridge, send_command, main as bridge_main
from cad.save import main as save_main, save_to_memory, save_scene
from cad.check import main as check_main, validate_scene


class TestInMemoryScene:
    """Tests for in-memory scene creation, introspection, and dynamic code reloading."""

    def test_load_scene_subclass(self):
        code = """
from cad.scene import BaseScene, BoxModel

class CustomBoxScene(BaseScene):
    name = "Custom Box Scene"

    def __init__(self):
        super().__init__()
        self.box_size = 25.0

    def construct_model(self):
        return BoxModel(self.box_size, self.box_size, self.box_size)

    def get_model(self):
        return self.construct_model()
"""
        entry = load_scene_from_code(code, name="custom_box", sandbox=False)
        assert entry.stem == "custom_box"
        assert entry.display_name == "Custom Box Scene"
        assert entry.file_path is None
        assert entry.get_code() == code

        scene = entry.factory()
        assert isinstance(scene, BaseScene)
        assert scene.box_size == 25.0
        model = scene.get_model()
        assert model.length == 25.0

        # Test updating in-memory code
        updated_code = code.replace("25.0", "50.0")
        scene2 = entry.update_code(updated_code)
        assert entry.get_code() == updated_code
        model2 = scene2.get_model()
        assert model2.length == 50.0

    def test_load_scene_cadscene_subclass(self):
        assert CadScene is BaseScene
        code = """from cad.scene import CadScene, BoxModel

class InMemScene(CadScene):
    name = "[Memory] New Scene 1"

    def __init__(self):
        super().__init__()
        self.box = BoxModel(30, 30, 20)
        self.box.name = "Box"
        self.box.color = (70, 160, 240, 255)

    def construct_model(self):
        return self.box
"""
        entry = load_scene_from_code(code, name="memory_1", sandbox=False)
        assert entry.stem == "memory_1"
        assert entry.display_name == "[Memory] New Scene 1"
        scene = entry.factory()
        assert isinstance(scene, BaseScene)
        assert isinstance(scene, CadScene)
        model = scene.get_model()
        assert model.length == 30.0
        assert model.width == 30.0
        assert model.height == 20.0
        model2 = scene.construct_model()
        assert model2.length == 30.0

    def test_basescene_bidirectional_get_model_and_construct_model(self):
        # 1. Scene implementing only construct_model
        class ConstructOnlyScene(BaseScene):
            def construct_model(self):
                return BoxModel(10, 20, 30)

        s1 = ConstructOnlyScene()
        m1 = s1.get_model()
        assert m1.length == 10.0
        assert m1.width == 20.0
        assert m1.height == 30.0

        # 2. Scene implementing only get_model
        class GetOnlyScene(BaseScene):
            def get_model(self):
                return BoxModel(15, 25, 35)

        s2 = GetOnlyScene()
        m2 = s2.construct_model()
        assert m2.length == 15.0

        # 3. Scene setting self.model in __init__
        class ModelAttrScene(BaseScene):
            def __init__(self):
                super().__init__()
                self.model = BoxModel(5, 5, 5)

        s3 = ModelAttrScene()
        assert s3.get_model().length == 5.0
        assert s3.construct_model().length == 5.0

        # 4. Scene implementing neither raises NotImplementedError
        class EmptySubclass(BaseScene):
            pass

        import pytest
        s4 = EmptySubclass()
        with pytest.raises(NotImplementedError):
            s4.get_model()
        with pytest.raises(NotImplementedError):
            s4.construct_model()

    def test_load_scene_create_scene_function(self):
        code = """
from cad.scene import CylinderModel

def create_scene():
    return CylinderModel(radius=8.0, height=20.0)
create_scene.name = "Custom Cylinder"
"""
        entry = load_scene_from_code(code, name="cyl_factory", sandbox=False)
        assert entry.display_name == "Custom Cylinder"
        scene = entry.factory()
        assert isinstance(scene, BaseScene)
        model = scene.get_model()
        assert model.radius == 8.0
        assert model.height == 20.0

    def test_load_scene_model_variable(self):
        code = """
from cad.scene import BoxModel
model = BoxModel(15.0, 30.0, 45.0)
"""
        entry = load_scene_from_code(code, name="direct_model", sandbox=False)
        scene = entry.factory()
        assert isinstance(scene, ModelWrapperScene)
        model = scene.get_model()
        assert model.length == 15.0
        assert model.width == 30.0
        assert model.height == 45.0

    def test_invalid_scene_raises(self):
        code = "x = 42\ny = 'hello'"
        with pytest.raises(ValueError, match="does not define a BaseScene subclass"):
            load_scene_from_code(code, name="invalid_script", sandbox=False)


class TestInMemoryCLI:
    """Tests for CLI tools operating directly with in-memory scene scripts without creating files."""

    def test_cad_save_with_code(self):
        code = "from cad.scene import BoxModel; model = BoxModel(12.0, 14.0, 16.0)"
        with tempfile.TemporaryDirectory() as tmpdir:
            out_stl = Path(tmpdir) / "test_output.stl"
            ret = save_main(["--code", code, "-o", str(out_stl)])
            assert out_stl.exists()
            assert out_stl.stat().st_size > 0

    def test_save_to_memory_programmatic(self):
        code = "from cad.scene import BoxModel; model = BoxModel(10.0, 10.0, 10.0)"
        raw_stl = save_to_memory(code=code, format="stl")
        assert isinstance(raw_stl, bytes)
        assert len(raw_stl) > 0

        # Direct model instance with obj format
        box = BoxModel(15.0, 15.0, 15.0)
        raw_obj = save_to_memory(scene=box, format="obj")
        assert isinstance(raw_obj, bytes)
        assert b"v " in raw_obj

        # save_scene wrapper
        raw_stl2 = save_scene(scene=box, output_path=None, in_memory=True, format="stl")
        assert isinstance(raw_stl2, bytes)
        assert len(raw_stl2) > 0

    def test_cad_save_cli_memory_json(self, capsys):
        code = "from cad.scene import BoxModel; model = BoxModel(8.0, 8.0, 8.0)"
        ret = save_main(["--code", code, "--memory", "--format", "stl", "--json"])
        assert isinstance(ret, bytes)
        assert len(ret) > 0

        captured = capsys.readouterr().out
        data = json.loads(captured)
        assert data["status"] == "success"
        assert data["in_memory"] is True
        assert data["format"] == "stl"
        assert data["size_bytes"] == len(ret)
        assert "data_base64" in data
        assert len(data["data_base64"]) > 0

    def test_save_ascii_stl(self, capsys):
        code = "from cad.scene import BoxModel; model = BoxModel(10.0, 10.0, 10.0)"
        # Programmatic ascii export
        ascii_bytes = save_to_memory(code=code, format="stl", ascii=True)
        assert ascii_bytes.startswith(b"solid ")
        assert b"endsolid" in ascii_bytes

        # CLI ascii export
        ret = save_main(["--code", code, "--memory", "--ascii", "--json"])
        assert isinstance(ret, bytes)
        assert ret.startswith(b"solid ")
        captured = capsys.readouterr().out
        data = json.loads(captured)
        assert data["status"] == "success"
        assert data["format"] == "stl"

    def test_cad_check_with_code(self, capsys):
        code = "from cad.scene import BoxModel; model = BoxModel(20.0, 20.0, 20.0)"
        ret = check_main(["--code", code, "--json"])
        assert ret == 0
        captured = capsys.readouterr().out
        data = json.loads(captured)
        assert data["passed"] == 1
        assert data["results"][0]["success"] is True
        assert data["results"][0]["file_path"] is None
        assert data["results"][0]["geometry"]["is_watertight"] is True


class TestBridgeSceneCodeIPC:
    """Tests for CollabBridge GET /scene/code and POST /scene/code endpoints."""

    @pytest.fixture
    def test_bridge(self):
        port = 8789
        bridge = CollabBridge(host="127.0.0.1", port=port)
        mock_app = MagicMock()
        code = "from cad.scene import BoxModel\nmodel = BoxModel(10, 10, 10)"
        entry = load_scene_from_code(code, name="test_stem")
        mock_app.active_scene_name = entry.key
        mock_app.scene_entries = {entry.key: entry}
        mock_app.scene_names = [entry.key]
        bridge.app = mock_app

        bridge.start()
        time.sleep(0.15)
        yield bridge, port
        bridge.stop()

    def test_get_and_post_scene_code(self, test_bridge):
        bridge, port = test_bridge

        # 1. GET /scene/code
        url = f"http://127.0.0.1:{port}/scene/code"
        req = urllib.request.Request(url, headers={"User-Agent": "TestClient"})
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        assert data["status"] == "ok"
        assert data["source"] == "memory"
        assert "BoxModel(10, 10, 10)" in data["code"]

        # 2. POST /scene/code
        new_code = "from cad.scene import CylinderModel\nmodel = CylinderModel(12, 24)"
        res = send_command("scene/code", {"code": new_code, "name": "injected_cyl"}, port=port)
        assert res.get("status") == "queued"
        assert res.get("action") == "load_scene_code"

        # Drain action queue on viewer main thread
        bridge.process_pending_actions()
        assert bridge.app.register_in_memory_scene.called or bridge.app.on_scene_changed.called

        # 3. CLI bridge code
        with patch("sys.stdout") as mock_stdout:
            bridge_main(["code", "--port", str(port)])
