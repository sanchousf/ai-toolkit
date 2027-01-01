"""
Unit tests for system and optional capabilities discovery,
and ensuring optional capabilities (like Blender and Remesh) are only displayed if installed.
"""

from __future__ import annotations
import json
import io
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
import numpy as np

from cad.core.common.capabilities import (
    is_blender_installed,
    get_blender_info,
    is_remesh_installed,
    get_remesh_info,
    get_installed_capabilities,
    get_all_capabilities,
    get_available_formats,
)
from cad.core.geometry.object import MeshObject
from cad.core.primitives import BoxModel
from cad.core.introspection import run_introspection_cli, get_operations_schema
from cad.check import main as check_main
from cad.scenes.test import TestScene


def test_blender_capability_detection():
    """Verify Blender capability detection and info dictionary."""
    info = get_blender_info()
    assert "installed" in info
    assert "description" in info

    with patch("cad.core.common.capabilities.is_blender_installed", return_value=False):
        info_false = get_blender_info()
        assert info_false["installed"] is False
        assert info_false["backend"] is None

    with patch("cad.core.common.capabilities.is_blender_installed", return_value=True), \
         patch("cad.core.io.blender.has_bpy", return_value=True), \
         patch("cad.core.io.blender.get_blender_version", return_value="5.2.2"):
        info_true = get_blender_info()
        assert info_true["installed"] is True
        assert info_true["backend"] == "bpy (in-process)"
        assert info_true["version"] == "5.2.2"


def test_remesh_capability_detection():
    """Verify Remesh capability detection and info dictionary."""
    info = get_remesh_info()
    assert "installed" in info
    assert "description" in info

    with patch("cad.core.common.capabilities.is_remesh_installed", return_value=False):
        info_false = get_remesh_info()
        assert info_false["installed"] is False
        assert info_false["backend"] is None

    with patch("cad.core.common.capabilities.is_remesh_installed", return_value=True):
        info_true = get_remesh_info()
        assert info_true["installed"] is True
        assert "PyVista" in info_true["backend"]


def test_installed_capabilities_filtering():
    """Verify that get_installed_capabilities ONLY returns capabilities that are installed."""
    # All active
    with patch("cad.core.common.capabilities.is_blender_installed", return_value=True), \
         patch("cad.core.common.capabilities.is_remesh_installed", return_value=True), \
         patch("cad.core.common.capabilities.is_brep_installed", return_value=True):
        caps = get_installed_capabilities()
        assert "blender" in caps
        assert "remesh" in caps
        assert "brep" in caps

    # Only remesh
    with patch("cad.core.common.capabilities.is_blender_installed", return_value=False), \
         patch("cad.core.common.capabilities.is_remesh_installed", return_value=True), \
         patch("cad.core.common.capabilities.is_brep_installed", return_value=False):
        caps = get_installed_capabilities()
        assert "blender" not in caps
        assert "remesh" in caps
        assert "brep" not in caps

    # Only blender
    with patch("cad.core.common.capabilities.is_blender_installed", return_value=True), \
         patch("cad.core.common.capabilities.is_remesh_installed", return_value=False), \
         patch("cad.core.common.capabilities.is_brep_installed", return_value=False):
        caps = get_installed_capabilities()
        assert "blender" in caps
        assert "remesh" not in caps
        assert "brep" not in caps

    # None installed
    with patch("cad.core.common.capabilities.is_blender_installed", return_value=False), \
         patch("cad.core.common.capabilities.is_remesh_installed", return_value=False), \
         patch("cad.core.common.capabilities.is_brep_installed", return_value=False):
        caps = get_installed_capabilities()
        assert len(caps) == 0

    # get_all_capabilities returns all keys
    all_caps = get_all_capabilities()
    assert "blender" in all_caps
    assert "remesh" in all_caps
    assert "brep" in all_caps


def test_available_formats_filtering():
    """Verify that get_available_formats only displays 'BLEND' if Blender is installed."""
    with patch("cad.core.common.capabilities.is_blender_installed", return_value=True):
        fmts = get_available_formats(include_auto=True)
        assert "AUTO" in fmts
        assert "BLEND" in fmts
        assert "GLB" in fmts
        assert "STL" in fmts
        assert "FBX" in fmts

    with patch("cad.core.common.capabilities.is_blender_installed", return_value=False):
        fmts_no_blender = get_available_formats(include_auto=True)
        assert "BLEND" not in fmts_no_blender
        assert "AUTO" in fmts_no_blender
        assert "GLB" in fmts_no_blender
        assert "STL" in fmts_no_blender
        assert "FBX" in fmts_no_blender

    fmts_no_auto = get_available_formats(include_auto=False)
    assert "AUTO" not in fmts_no_auto


def test_test_scene_backends_conditional():
    """Verify TestScene only displays PyVista backend if remesh is installed."""
    with patch("cad.scenes.test.is_remesh_installed", return_value=False):
        scene = TestScene()
        backends = scene.SIMPLIFY_BACKENDS
        assert "PyVista (VTK C++)" not in backends
        assert backends == ["Custom (Pure Python)"]

    with patch("cad.scenes.test.is_remesh_installed", return_value=True):
        scene = TestScene()
        backends = scene.SIMPLIFY_BACKENDS
        assert "PyVista (VTK C++)" in backends
        assert "Custom (Pure Python)" in backends


def test_introspection_operations_schema_conditional():
    """Verify operations schema dynamically filters allowed backends if remesh not installed."""
    with patch("cad.core.common.capabilities.is_remesh_installed", return_value=False):
        schema = get_operations_schema()
        assert "pyvista" not in schema["simplify_mesh"]["parameters"]["backend"]["allowed"]
        assert schema["simplify_mesh"]["parameters"]["backend"]["default"] == "custom"

    with patch("cad.core.common.capabilities.is_remesh_installed", return_value=True):
        schema_full = get_operations_schema()
        assert "pyvista" in schema_full["simplify_mesh"]["parameters"]["backend"]["allowed"]


def test_cad_info_cli_capabilities(capsys):
    """Verify 'cad info --capabilities' dumps active capabilities."""
    res = run_introspection_cli(["info", "--capabilities", "--json"])
    assert res == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert "capabilities" in data

    res_txt = run_introspection_cli(["info", "--capabilities"])
    assert res_txt == 0


def test_cad_check_cli_capabilities(capsys):
    """Verify 'cad-check --capabilities' outputs active capabilities."""
    with patch("sys.argv", ["cad-check", "--capabilities"]):
        ret = check_main(["--capabilities"])
        assert ret == 0
    capsys.readouterr()  # flush stdout

    with patch("sys.argv", ["cad-check", "--capabilities", "--json"]):
        ret_json = check_main(["--capabilities", "--json"])
        assert ret_json == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert isinstance(data, dict)


def test_view_decimate_selected_mesh():
    """Verify view decimate selected mesh callback executes cleanly when remesh is installed."""
    from cad.view import SceneViewerApp

    app = SceneViewerApp()
    box = BoxModel(length=10, width=10, height=10)
    app.active_scene = MagicMock()
    app.active_scene.get_model.return_value = box
    app.renderer = MagicMock()
    app.renderer.selected_object = box

    # Call decimate callback
    initial_faces = box.face_count
    assert initial_faces > 0

    app._on_decimate_selected_mesh_clicked()
    assert box.face_count > 0


def test_remesh_slider_range_and_percentage_conversion():
    """Verify remesh slider uses 0.0-99.9% range and converts percentages to [0.0, 0.999] target_reduction."""
    from cad.viewer.panels.tools.remesh import RemeshPanelMixin
    from cad.viewer.panels.scene.selected_properties import SelectedPropertiesPanelMixin

    # 1. Slider configuration uses 0.0..99.9% with %.1f%% formatting
    slider_kwargs = {}

    class _DummyPanel(RemeshPanelMixin):
        def _on_decimate_selected_mesh_clicked(self, *args):
            pass

    mock_dpg = MagicMock()
    mock_dpg.collapsing_header.return_value.__enter__ = MagicMock(return_value=None)
    mock_dpg.collapsing_header.return_value.__exit__ = MagicMock(return_value=False)
    mock_dpg.group.return_value.__enter__ = MagicMock(return_value=None)
    mock_dpg.group.return_value.__exit__ = MagicMock(return_value=False)

    def _capture_slider(**kw):
        slider_kwargs.update(kw)

    mock_dpg.add_slider_float.side_effect = _capture_slider
    with (
        patch("cad.viewer.panels.tools.remesh.is_remesh_installed", return_value=True),
        patch("cad.viewer.panels.tools.remesh.dpg", mock_dpg),
    ):
        _DummyPanel()._setup_ui_remesh_panel()

    assert slider_kwargs["tag"] == "slider_remesh_reduction"
    assert slider_kwargs["min_value"] == 0.0
    assert slider_kwargs["max_value"] == 99.9
    assert slider_kwargs["default_value"] == 50.0
    assert slider_kwargs["format"] == "%.1f%%"

    # 2. Callback converts percentage -> fraction and short-circuits cleanly at 0.0%
    class _DummyHost(SelectedPropertiesPanelMixin):
        def __init__(self, target):
            self.renderer = MagicMock()
            self.renderer.selected_object = target
            self.active_scene = None
            self.on_model_modified = MagicMock()

    box = BoxModel(length=10, width=10, height=10)
    host = _DummyHost(box)

    # 0.0% -> unchanged, MeshSimplifier is never called
    cb_dpg = MagicMock()
    cb_dpg.does_item_exist.return_value = True
    cb_dpg.get_value.side_effect = lambda tag: 0.0 if tag == "slider_remesh_reduction" else "Decimate Pro"
    with (
        patch("cad.viewer.panels.scene.selected_properties.dpg", cb_dpg),
        patch("cad.core.modeling.MeshSimplifier") as mock_simp,
    ):
        host._on_decimate_selected_mesh_clicked()
        mock_simp.assert_not_called()
        cb_dpg.set_value.assert_any_call("text_remesh_status", "0.0% reduction — mesh unchanged")

    # 75.5% -> target_reduction == 0.755; 120.0% -> clamped to 0.999
    for pct, expected in ((75.5, 0.755), (99.9, 0.999), (120.0, 0.999)):
        cb_dpg.reset_mock()
        cb_dpg.does_item_exist.return_value = True
        cb_dpg.get_value.side_effect = lambda tag, p=pct: p if tag == "slider_remesh_reduction" else "Decimate Pro"
        with (
            patch("cad.viewer.panels.scene.selected_properties.dpg", cb_dpg),
            patch("cad.core.modeling.MeshSimplifier") as mock_simp,
        ):
            mock_simp.return_value.simplify.return_value = box
            host._on_decimate_selected_mesh_clicked()
            assert mock_simp.call_args.kwargs["target_reduction"] == pytest.approx(expected)


def test_capabilities_import_fallback_branches():
    """Verify fallback exception branches in capabilities.py."""
    import builtins
    real_import = builtins.__import__

    # Test blender import failure
    def fake_blender_import(name, *args, **kwargs):
        if "blender" in name:
            raise ImportError("Simulated missing blender module")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=fake_blender_import):
        assert is_blender_installed() is False
        b_info = get_blender_info()
        assert b_info["installed"] is False

    # Test remesh import failure
    def fake_remesh_import(name, *args, **kwargs):
        if "remesh" in name or "pyvista" in name:
            raise ImportError("Simulated missing pyvista module")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=fake_remesh_import):
        assert is_remesh_installed() is False
        r_info = get_remesh_info()
        assert r_info["installed"] is False



def test_capabilities_fallback_and_import_error_branches():
    import sys
    from unittest.mock import patch

    from cad.core.common.capabilities import (
        get_blender_info,
        get_brep_info,
        get_remesh_info,
        is_brep_installed,
        is_remesh_installed,
    )

    with patch("cad.core.common.capabilities.is_blender_installed", return_value=False):
        assert get_blender_info()["installed"] is False
    with patch("cad.core.common.capabilities.is_remesh_installed", return_value=False):
        assert get_remesh_info()["installed"] is False
    with patch("cad.core.common.capabilities.is_brep_installed", return_value=False):
        assert get_brep_info()["installed"] is False

    assert isinstance(is_remesh_installed(), bool)
    assert isinstance(is_brep_installed(), bool)
    assert isinstance(get_remesh_info(), dict)
    assert isinstance(get_brep_info(), dict)

    with patch.dict(sys.modules, {"pyvista": None}):
        assert isinstance(get_remesh_info(), dict)
    with patch.dict(sys.modules, {"OCP": None}):
        assert isinstance(get_brep_info(), dict)
    with patch("cad.core.common.capabilities.is_blender_installed", return_value=True), \
         patch.dict(sys.modules, {"cad.core.io.blender": None}):
        assert isinstance(get_blender_info(), dict)
