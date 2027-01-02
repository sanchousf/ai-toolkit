"""
Unit tests for the refactored CollabBridge CLI parser, auto-discovered command classes,
and single/multi-command batch execution.
"""

from __future__ import annotations

import io
from unittest.mock import patch

import pytest

from cad.core.bridge.actions import (
    BridgeAction,
    build_action_map,
    discover_action_classes,
    get_action_map,
)
from cad.core.bridge.bridge import main as bridge_main, run_commands
from cad.core.bridge.cli_parser import (
    BATCH_SEPARATOR,
    build_epilog,
    build_parser,
    parse_bridge_args,
)
from cad.core.bridge.commands import (
    BridgeCommand,
    CommandContext,
    build_command_map,
    discover_command_classes,
    get_command_map,
)
from cad.core.bridge.requests import (
    BridgeRequest,
    RequestContext,
    build_request_router,
    discover_request_classes,
    get_request_router,
)


def test_command_discovery_covers_all_expected_commands():
    classes = discover_command_classes()
    assert len(classes) >= 35
    for cls in classes:
        assert issubclass(cls, BridgeCommand)
        assert cls.name

    cmd_map = get_command_map(refresh=True)
    expected_names = {
        "status", "scenes", "selected", "tweaks",
        "get", "inspect", "scene", "select", "deselect",
        "reload", "camera", "drawings", "annotations", "clear-drawings",
        "color", "tool", "measure", "translate", "rotate", "scale",
        "sweep", "polyline", "explode", "print-check", "auto-orient",
        "export", "topology", "inspect-topology", "section", "clip",
        "slice-center", "center-point",
        "scan-sections", "anatomy-scan",
        "rig-check", "verify-rig",
        "screenshot", "snapshot",
        "fill-cavity", "cavity", "solidify", "plug",
        "schema", "tree", "last-error", "diagnostics", "validate",
        "code", "get-code", "push-code", "load-code",
        "push-project", "load-project", "new-scene", "create-scene",
    }
    assert expected_names.issubset(set(cmd_map.keys()))

    # Aliases point to the exact same command instance
    assert cmd_map["get"] is cmd_map["inspect"]
    assert cmd_map["fill-cavity"] is cmd_map["solidify"] is cmd_map["plug"] is cmd_map["cavity"]
    assert cmd_map["code"] is cmd_map["get-code"]
    assert cmd_map["push-code"] is cmd_map["load-code"]
    assert cmd_map["push-project"] is cmd_map["load-project"]
    assert cmd_map["new-scene"] is cmd_map["create-scene"]


def test_build_command_map_rejects_duplicates():
    class DupA(BridgeCommand):
        name = "dup-cmd"

        def execute(self, args, ctx):
            return None

    class DupB(BridgeCommand):
        name = "other-cmd"
        aliases = ("dup-cmd",)

        def execute(self, args, ctx):
            return None

    with patch("cad.core.bridge.commands.discover_command_classes", return_value=[DupA, DupB]):
        with pytest.raises(ValueError, match="Duplicate bridge command name 'dup-cmd'"):
            build_command_map()


def test_cli_parser_single_and_epilog():
    cmd_map = get_command_map()
    parser = build_parser(command_map=cmd_map)
    epilog = build_epilog(cmd_map)
    assert "commands:" in epilog
    assert "examples:" in epilog
    assert "--then" in epilog

    parsed = parse_bridge_args(["--port", "9001", "select", "BoxA"], command_map=cmd_map)
    assert len(parsed) == 1
    assert parsed[0].command == "select"
    assert parsed[0].target == "BoxA"
    assert parsed[0].port == 9001

    # Help output renders cleanly via parser
    help_text = parser.format_help()
    assert "cad-bridge" in help_text


def test_cli_parser_batch_commands_and_option_inheritance():
    cmd_map = get_command_map()
    parsed = parse_bridge_args(
        [
            "--port", "19000",
            "select", "BoxA",
            BATCH_SEPARATOR,
            "translate", "10,0,5",
            BATCH_SEPARATOR,
            "camera", "reset",
            "--port", "19001",
        ],
        command_map=cmd_map,
    )
    assert len(parsed) == 3
    assert (parsed[0].command, parsed[0].target, parsed[0].port) == ("select", "BoxA", 19000)
    assert (parsed[1].command, parsed[1].target, parsed[1].port) == ("translate", "10,0,5", 19000)
    assert (parsed[2].command, parsed[2].target, parsed[2].port) == ("camera", "reset", 19001)


def test_cli_parser_rejects_empty_batch_segment():
    with pytest.raises(SystemExit):
        parse_bridge_args(["status", BATCH_SEPARATOR])

    with pytest.raises(SystemExit):
        parse_bridge_args([BATCH_SEPARATOR, "status"])


def test_main_executes_chained_command_batch():
    calls = []

    def fake_send(endpoint, payload=None, port=8765):
        calls.append((endpoint, payload, port))
        return {"status": "queued", "endpoint": endpoint}

    with patch("cad.core.bridge.bridge.send_command", side_effect=fake_send):
        with patch("sys.stdout", new_callable=io.StringIO):
            bridge_main([
                "--port", "18888",
                "select", "Box1",
                "--then",
                "translate", "1,2,3",
                "--then",
                "camera", "iso",
            ])

    assert calls == [
        ("select", {"name": "Box1"}, 18888),
        ("object/translate", {"name": None, "delta": [1.0, 2.0, 3.0]}, 18888),
        ("camera", {"action": "iso"}, 18888),
    ]


def test_run_commands_with_custom_command_map():
    class CustomEchoCommand(BridgeCommand):
        name = "echo-test"

        def execute(self, args, ctx: CommandContext):
            return {"target": args.target, "port": ctx.port}

    custom_map = {"echo-test": CustomEchoCommand()}
    parsed = parse_bridge_args(["--port", "12345", "echo-test", "hello"], command_map=custom_map)
    results = run_commands(parsed, command_map=custom_map)
    assert results == [{"target": "hello", "port": 12345}]


def test_action_discovery_covers_all_expected_actions():
    classes = discover_action_classes()
    assert len(classes) == 26
    for cls in classes:
        assert issubclass(cls, BridgeAction)
        assert cls.action_type

    action_map = get_action_map(refresh=True)
    expected_types = {
        "load_scene_code",
        "load_project",
        "switch_scene",
        "select_object",
        "deselect",
        "set_visibility",
        "set_visible",
        "hide_object",
        "show_object",
        "reload",
        "camera",
        "clear_drawings",
        "set_stroke_color",
        "set_tool_mode",
        "translate_object",
        "rotate_object",
        "scale_object",
        "clear_measurements",
        "add_measurement",
        "stroke_to_solid",
        "stroke_to_polyline",
        "set_exploded_ratio",
        "auto_orient",
        "set_section_plane",
        "set_sdf_inspection",
        "sdf_config",
        "sdf",
        "fill_cavity",
        "export_cad",
        "rig_guides",
        "auto_rig",
    }
    assert expected_types == set(action_map.keys())
    assert (
        action_map["set_visibility"]
        is action_map["set_visible"]
        is action_map["hide_object"]
        is action_map["show_object"]
    )


def test_build_action_map_rejects_duplicates():
    class DupActionA(BridgeAction):
        action_type = "dup_action"

        def execute(self, bridge, action):
            return None

    class DupActionB(BridgeAction):
        action_type = "other_action"
        aliases = ("dup_action",)

        def execute(self, bridge, action):
            return None

    with patch("cad.core.bridge.actions.discover_action_classes", return_value=[DupActionA, DupActionB]):
        with pytest.raises(ValueError, match="Duplicate bridge action type 'dup_action'"):
            build_action_map()


def test_request_discovery_and_router_resolution():
    classes = discover_request_classes()
    assert len(classes) == 58
    for cls in classes:
        assert issubclass(cls, BridgeRequest)
        assert cls.method in ("GET", "POST")
        assert cls.paths or cls.path_prefixes

    router = get_request_router(refresh=True)

    # Exact GET routes
    for path in (
        "", "/", "/status", "/scenes", "/selected", "/tweaks", "/objects",
        "/drawings", "/annotations", "/scratchpad",
        "/scratchpad/color", "/drawings/color", "/color",
        "/measurements", "/measures", "/tools", "/tool",
        "/analysis/print_check", "/print_check", "/printability",
        "/analysis/topology", "/diagnostics/topology", "/topology",
        "/analysis/scan_sections", "/scan_sections", "/scan-sections", "/analysis/anatomy",
        "/rig/guides/check", "/rig-guides/check", "/analysis/rig_guides_check",
        "/analysis/rig_check", "/rig_check", "/rig-check", "/analysis/verify_rig",
        "/rig/guides", "/rig-guides", "/analysis/rig_guides",
        "/assembly/status", "/assembly", "/object",
        "/schema", "/schemas", "/scene/tree", "/tree",
        "/scene/code", "/code",
        "/diagnostics/last-error", "/last-error", "/diagnostics",
    ):
        assert router.resolve("GET", path) is not None, f"Missing GET route '{path}'"

    # Prefix GET route (/object/<name>)
    assert router.resolve("GET", "/object/Box1") is router.resolve("GET", "/object")

    # Exact POST routes
    for path in (
        "/scene", "/select", "/deselect", "/visibility", "/hide", "/show",
        "/reload", "/camera",
        "/drawings/clear", "/clear_drawings", "/scratchpad/clear",
        "/scratchpad/color", "/drawings/color", "/color",
        "/gizmo/mode", "/tool",
        "/object/translate", "/translate",
        "/object/rotate", "/rotate",
        "/object/scale", "/scale",
        "/measure", "/measurement",
        "/scratchpad/to_solid", "/scratchpad/sweep",
        "/scratchpad/to_polyline", "/scratchpad/polyline",
        "/assembly/explode", "/explode",
        "/analysis/auto_orient", "/auto_orient",
        "/analysis/slice_center", "/slice_center", "/slice-center",
        "/screenshot", "/snapshot", "/render/screenshot", "/viewport/screenshot",
        "/section", "/clip", "/section_plane", "/clipping_plane",
        "/model/fill_cavity", "/fill_cavity", "/cavity/fill", "/cavity",
        "/export", "/export_cad",
        "/scene/code", "/load_code",
        "/project/load", "/project/push", "/load_project",
        "/scene/new", "/scene/create", "/new_scene",
        "/object", "/get_object", "/inspect",
        "/action/validate", "/validate",
    ):
        assert router.resolve("POST", path) is not None, f"Missing POST route '{path}'"

    # Unknown routes return None
    assert router.resolve("GET", "/does_not_exist") is None
    assert router.resolve("POST", "/does_not_exist") is None

    # Same path with different HTTP methods resolve to distinct handlers
    assert router.resolve("GET", "/object") is not router.resolve("POST", "/object")
    assert router.resolve("GET", "/scene/code") is not router.resolve("POST", "/scene/code")
    assert router.resolve("GET", "/color") is not router.resolve("POST", "/color")


def test_build_request_router_rejects_duplicate_routes_and_prefixes():
    class DupRouteA(BridgeRequest):
        method = "GET"
        paths = ("/dup",)

        def handle(self, ctx: RequestContext):
            return 200, {}

    class DupRouteB(BridgeRequest):
        method = "GET"
        paths = ("/dup",)

        def handle(self, ctx: RequestContext):
            return 200, {}

    with patch("cad.core.bridge.requests.discover_request_classes", return_value=[DupRouteA, DupRouteB]):
        with pytest.raises(ValueError, match="Duplicate bridge route GET '/dup'"):
            build_request_router()

    class DupPrefixA(BridgeRequest):
        method = "GET"
        path_prefixes = ("/items/",)

        def handle(self, ctx: RequestContext):
            return 200, {}

    class DupPrefixB(BridgeRequest):
        method = "GET"
        path_prefixes = ("/items/",)

        def handle(self, ctx: RequestContext):
            return 200, {}

    with patch("cad.core.bridge.requests.discover_request_classes", return_value=[DupPrefixA, DupPrefixB]):
        with pytest.raises(ValueError, match="Duplicate bridge route prefix GET '/items/'"):
            build_request_router()


def test_bridge_scene_updates_preserve_camera_position():
    """Verify bridge scene updates do not reset camera framing unless explicitly requested."""
    from unittest.mock import MagicMock

    from cad.core.bridge.collab_bridge import CollabBridge
    from cad.scene.loader import load_scene_from_code
    from cad.view import SceneViewerApp

    app = SceneViewerApp.__new__(SceneViewerApp)
    entry_a = load_scene_from_code("from cad.scene import BoxModel\nmodel = BoxModel(10, 10, 10)", name="part_a")
    entry_b = load_scene_from_code("from cad.scene import BoxModel\nmodel = BoxModel(20, 20, 20)", name="part_b")
    app.scene_entries = {entry_a.key: entry_a, entry_b.key: entry_b}
    app.scene_names = [entry_a.key, entry_b.key]
    app.scene_factories = {entry_a.key: entry_a.factory, entry_b.key: entry_b.factory}
    app.active_scene_name = entry_a.key
    app.reload_active_scene = MagicMock(return_value=True)

    bridge = CollabBridge(app=app, port=0)

    with patch("cad.view.dpg.does_item_exist", return_value=False):
        # 1. Bridge load_scene_code (updating existing or injecting new scene) -> reset_camera=False
        bridge.queue_action({
            "type": "load_scene_code",
            "code": "from cad.scene import BoxModel\nmodel = BoxModel(15, 15, 15)",
            "name": "part_a",
        })
        bridge.process_pending_actions()
        app.reload_active_scene.assert_called_with(force_file_reload=False, reset_camera=False)

        # 2. Bridge switch_scene -> reset_camera=False
        app.reload_active_scene.reset_mock()
        bridge.queue_action({"type": "switch_scene", "scene": "part_b"})
        bridge.process_pending_actions()
        app.reload_active_scene.assert_called_with(force_file_reload=False, reset_camera=False)

        # 3. Bridge load_project -> reset_camera=False
        app.reload_active_scene.reset_mock()
        bridge.queue_action({
            "type": "load_project",
            "scenes": [{"name": "proj_part", "code": "from cad.scene import BoxModel\nmodel = BoxModel(5, 5, 5)"}],
            "replace": False,
        })
        bridge.process_pending_actions()
        app.reload_active_scene.assert_called_with(force_file_reload=False, reset_camera=False)

        # 4. Explicit reset_camera=True via bridge -> reset_camera=True
        app.reload_active_scene.reset_mock()
        bridge.queue_action({"type": "switch_scene", "scene": "part_a", "reset_camera": True})
        bridge.process_pending_actions()
        app.reload_active_scene.assert_called_with(force_file_reload=False, reset_camera=True)

        # 5. Manual UI dropdown selection of a different scene still resets camera
        app.reload_active_scene.reset_mock()
        app.on_scene_changed("combo_scene_select", entry_b.key, None)
        app.reload_active_scene.assert_called_with(force_file_reload=False, reset_camera=True)

        # 6. Re-selecting the already active scene in the dropdown preserves camera
        app.reload_active_scene.reset_mock()
        app.on_scene_changed("combo_scene_select", entry_b.key, None)
        app.reload_active_scene.assert_called_with(force_file_reload=False, reset_camera=False)


def test_scene_reloads_when_py_module_or_local_helper_changes(tmp_path):
    """Verify scenes reload when their .py file or imported local helper .py changes without reloading core modules."""
    import os
    import sys

    from cad.core.geometry.file_model import FileModel as OrigFileModel
    from cad.scene.loader import load_scene_from_file

    helper_name = f"local_reload_helper_{abs(hash(str(tmp_path))) % 100000}"
    helper_file = tmp_path / f"{helper_name}.py"
    scene_file = tmp_path / "reloadable_scene.py"

    helper_file.write_text("BOX_SIZE = 10.0\n", encoding="utf-8")
    scene_file.write_text(
        f"import {helper_name}\n"
        "from cad.scene import BaseScene, BoxModel\n"
        "class ReloadableScene(BaseScene):\n"
        "    name = 'Reloadable'\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        f"        self.model = BoxModel({helper_name}.BOX_SIZE, 10.0, 10.0)\n"
        "    def construct_model(self):\n"
        "        return self.model\n",
        encoding="utf-8",
    )

    try:
        entry = load_scene_from_file(scene_file, sandbox=False)
        assert entry.has_file_changed() is False
        assert entry.factory().get_model().length == pytest.approx(10.0)

        # 1. Modify the local helper .py module on disk (advance mtime explicitly)
        helper_file.write_text("BOX_SIZE = 42.0\n", encoding="utf-8")
        new_helper_mtime = helper_file.stat().st_mtime + 2.0
        os.utime(helper_file, (new_helper_mtime, new_helper_mtime))

        assert entry.has_file_changed() is True
        reloaded_scene = entry.reload()
        assert reloaded_scene.get_model().length == pytest.approx(42.0)
        assert entry.has_file_changed() is False

        # 2. Modify the scene .py file itself on disk and verify load_scene_from_file picks it up
        scene_file.write_text(
            "from cad.scene import BaseScene, BoxModel\n"
            "class ReloadableScene(BaseScene):\n"
            "    name = 'Reloadable'\n"
            "    def __init__(self):\n"
            "        super().__init__()\n"
            "        self.model = BoxModel(77.0, 10.0, 10.0)\n"
            "    def construct_model(self):\n"
            "        return self.model\n",
            encoding="utf-8",
        )
        new_scene_mtime = scene_file.stat().st_mtime + 2.0
        os.utime(scene_file, (new_scene_mtime, new_scene_mtime))

        assert entry.has_file_changed() is True
        fresh_entry = load_scene_from_file(scene_file, sandbox=False)
        assert fresh_entry.factory().get_model().length == pytest.approx(77.0)

        # 3. Core framework class identity must remain untouched
        from cad.core.geometry.file_model import FileModel as CurrentFileModel
        assert CurrentFileModel is OrigFileModel
    finally:
        sys.modules.pop(helper_name, None)


def test_viewer_auto_reloads_on_py_file_change_by_default(tmp_path):
    """Verify SceneViewerApp auto-reloads whenever the active scene .py or helper .py changes."""
    from unittest.mock import MagicMock

    from cad.scene.loader import load_scene_from_file
    from cad.view import SceneViewerApp

    scenes_dir = tmp_path / "scenes"
    scenes_dir.mkdir()
    scene_file = scenes_dir / "auto_part.py"
    scene_file.write_text(
        "from cad.scene import BaseScene, BoxModel\n"
        "class AutoPart(BaseScene):\n"
        "    name = 'AutoPart'\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.model = BoxModel(10.0, 10.0, 10.0)\n"
        "    def construct_model(self):\n"
        "        return self.model\n",
        encoding="utf-8",
    )

    entry = load_scene_from_file(scene_file)
    app = SceneViewerApp.__new__(SceneViewerApp)
    app.auto_reload_enabled = True
    app._last_file_check_time = 0.0
    app._last_project_check_time = 1e12  # Skip folder scan in unit test
    app.active_scene_name = entry.key
    app.scene_entries = {entry.key: entry}
    app.reload_active_scene = MagicMock(return_value=True)

    # No change yet -> no reload
    app.check_active_scene_file_changes()
    app.reload_active_scene.assert_not_called()

    # Edit scene .py (even with same-second save, size & mtime_ns change) -> auto-reloads without jumping camera
    scene_file.write_text(
        "from cad.scene import BaseScene, BoxModel\n"
        "class AutoPart(BaseScene):\n"
        "    name = 'AutoPart'\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.model = BoxModel(25.0, 12.0, 10.0)\n"
        "    def construct_model(self):\n"
        "        return self.model\n",
        encoding="utf-8",
    )
    app._last_file_check_time = 0.0
    app.check_active_scene_file_changes()
    app.reload_active_scene.assert_called_once_with(force_file_reload=True, reset_camera=False)

    # Second check without further edits -> does not redundantly reload
    app.reload_active_scene.reset_mock()
    app._last_file_check_time = 0.0
    app.check_active_scene_file_changes()
    app.reload_active_scene.assert_not_called()


def test_drawings_summary_includes_points_and_endpoints():
    """SceneScratchpad.get_annotations_summary exposes start_point, end_point, and full points."""
    import numpy as np
    from cad.core.scratchpad.scratchpad import DrawStroke, SceneScratchpad

    pad = SceneScratchpad()
    stroke = DrawStroke(stroke_id=1, color=(255, 215, 0, 255))
    assert stroke.start_point is None
    assert stroke.end_point is None

    pts = [
        np.array([1.25, -2.5, 10.0], dtype=np.float32),
        np.array([2.5, -1.0, 20.0], dtype=np.float32),
        np.array([3.75, 0.5, 30.0], dtype=np.float32),
    ]
    for idx, pt in enumerate(pts):
        stroke.add_point((float(idx * 10), float(idx * 5)), pt)
    pad.strokes.append(stroke)

    assert np.allclose(stroke.start_point, pts[0])
    assert np.allclose(stroke.end_point, pts[-1])

    summary = pad.get_annotations_summary()
    assert summary["stroke_count"] == 1
    s0 = summary["strokes"][0]
    assert s0["start_point"] == [1.25, -2.5, 10.0]
    assert s0["end_point"] == [3.75, 0.5, 30.0]
    assert s0["points"] == [
        [1.25, -2.5, 10.0],
        [2.5, -1.0, 20.0],
        [3.75, 0.5, 30.0],
    ]
    assert len(s0["sampled_points_3d"]) >= 2


def test_bridge_drawings_json_and_text_output(capsys):
    """cad-bridge drawings --json emits raw JSON with points/endpoints, and text mode prints endpoints."""
    import json
    from cad.core.bridge.bridge import run_commands
    from cad.core.bridge.cli_parser import parse_bridge_args

    mock_drawings = {
        "stroke_count": 1,
        "active_color_name": "yellow",
        "strokes": [
            {
                "stroke_id": 1,
                "color": [255, 215, 0, 255],
                "color_name": "yellow",
                "color_hex": "#FFD700",
                "point_count": 2,
                "length_mm": 10.0,
                "closed": False,
                "start_point": [0.0, 0.0, 10.0],
                "end_point": [0.0, 0.0, 20.0],
                "points": [[0.0, 0.0, 10.0], [0.0, 0.0, 20.0]],
                "centroid_3d": [0.0, 0.0, 15.0],
                "bounds_3d": {"min": [0.0, 0.0, 10.0], "max": [0.0, 0.0, 20.0], "size_mm": [0.0, 0.0, 10.0]},
            }
        ],
    }

    # 1. --json prints pure JSON (no human-readable header)
    parsed = parse_bridge_args(["drawings", "--json"])
    run_commands(parsed, query_status_fn=lambda port=8765: {"drawings": mock_drawings})
    out = capsys.readouterr().out
    assert "=== Scratchpad Annotations" not in out
    payload = json.loads(out)
    assert payload["stroke_count"] == 1
    assert payload["strokes"][0]["start_point"] == [0.0, 0.0, 10.0]
    assert payload["strokes"][0]["end_point"] == [0.0, 0.0, 20.0]
    assert payload["strokes"][0]["points"] == [[0.0, 0.0, 10.0], [0.0, 0.0, 20.0]]

    # 2. --json on empty drawings prints valid JSON
    parsed_empty = parse_bridge_args(["drawings", "--json"])
    run_commands(parsed_empty, query_status_fn=lambda port=8765: {})
    empty_payload = json.loads(capsys.readouterr().out)
    assert empty_payload == {"stroke_count": 0, "strokes": []}

    # 3. --json on clear prints valid JSON
    parsed_clear = parse_bridge_args(["drawings", "clear", "--json"])
    run_commands(parsed_clear, send_command_fn=lambda ep, pl, port=8765: {"status": "queued", "endpoint": ep})
    clear_payload = json.loads(capsys.readouterr().out)
    assert clear_payload["status"] == "queued"

    # 4. Human-readable mode shows Start -> End
    parsed_text = parse_bridge_args(["drawings"])
    run_commands(parsed_text, query_status_fn=lambda port=8765: {"drawings": mock_drawings})
    text_out = capsys.readouterr().out
    assert "Start -> End (3D):" in text_out
    assert "[0.0, 0.0, 10.0] -> [0.0, 0.0, 20.0]" in text_out


def test_slice_center_single_and_multi_contour_selection():
    """slice_center projects a surface point onto its enclosing/nearest contour interior centroid."""
    import numpy as np
    from cad.core.analysis import slice_center
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.primitives import CylinderModel

    # Two parallel cylinders (like two legs or two fingers) at X=-25 and X=+25
    left_cyl = CylinderModel(radius=8.0, height=60.0, segments=32, name="LeftLeg").translate(-25.0, 4.0, 0.0)
    right_cyl = CylinderModel(radius=6.0, height=60.0, segments=32, name="RightLeg").translate(25.0, -3.0, 0.0)
    pair = ObjectGroup("Legs", [left_cyl, right_cyl])

    # Surface hit on outer skin of LeftLeg (+X side, slightly outside skin like scratchpad raycast)
    res_l = slice_center(pair, point=[-16.95, 4.0, 30.0], normal="Z")
    assert res_l.found is True
    assert res_l.loop_count == 2
    assert np.allclose(res_l.centroid, [-25.0, 4.0, 30.0], atol=0.3)
    assert res_l.is_inside is True
    assert res_l.signed_distance_mm is not None and res_l.signed_distance_mm < -5.0
    assert abs(res_l.radius_mm - 8.0) < 0.3

    # Surface hit on RightLeg selects RightLeg contour, NOT LeftLeg
    res_r = slice_center(pair, point=[31.05, -3.0, 20.0], normal=[0.0, 0.0, 1.0])
    assert res_r.found is True
    assert res_r.loop_count == 2
    assert np.allclose(res_r.centroid, [25.0, -3.0, 20.0], atol=0.3)
    assert abs(res_r.radius_mm - 6.0) < 0.3

    # Slice along X normal (sagittal cut through a horizontal limb)
    arm = CylinderModel(radius=5.0, height=40.0, segments=32, name="Arm").rotate_y(90.0).translate(0.0, 10.0, 50.0)
    res_arm = slice_center(arm, point=[20.0, 15.05, 50.0], normal="X")
    assert res_arm.found is True
    assert np.allclose(res_arm.centroid, [20.0, 10.0, 50.0], atol=0.3)
    assert "=== Slice Cross-Section Center ===" in res_arm.summary_text()

    # Plane missing geometry returns found=False cleanly
    res_miss = slice_center(pair, point=[0.0, 0.0, 200.0], normal="Z")
    assert res_miss.found is False
    assert "not found" in res_miss.summary_text().lower()


def test_bridge_slice_center_request_and_cli_command(capsys):
    """POST /analysis/slice_center and `cad-bridge slice-center` return centered interior coordinates."""
    import json
    from http import HTTPStatus
    from unittest.mock import MagicMock

    import numpy as np
    from cad.core.bridge.bridge import run_commands
    from cad.core.bridge.cli_parser import parse_bridge_args
    from cad.core.bridge.requests.base import RequestContext
    from cad.core.bridge.requests.post_slice_center import PostSliceCenterRequest
    from cad.core.primitives import CylinderModel

    cyl = CylinderModel(radius=10.0, height=40.0, segments=32, name="Torso").translate(5.0, -2.0, 0.0)
    mock_bridge = MagicMock()
    mock_bridge.get_active_model.return_value = cyl
    mock_bridge._find_object_by_name.return_value = cyl

    handler = PostSliceCenterRequest()
    status, payload = handler.handle(
        RequestContext(
            bridge=mock_bridge,
            method="POST",
            path="/analysis/slice_center",
            raw_path="/analysis/slice_center",
            query={},
            data={"point": [15.05, -2.0, 20.0], "normal": "Z"},
        )
    )
    assert status == HTTPStatus.OK
    assert payload["found"] is True
    assert np.allclose(payload["centroid"], [5.0, -2.0, 20.0], atol=0.3)

    # Bad input returns 400
    bad_status, bad_payload = handler.handle(
        RequestContext(
            bridge=mock_bridge,
            method="POST",
            path="/slice-center",
            raw_path="/slice-center",
            query={},
            data={"point": [1.0, 2.0]},
        )
    )
    assert bad_status == HTTPStatus.BAD_REQUEST
    assert "error" in bad_payload

    # CLI --json mode and text mode
    parsed_json = parse_bridge_args(["slice-center", "15.05,-2,20", "Z", "--json"])
    run_commands(parsed_json, send_command_fn=lambda ep, pl, port=8765: payload)
    cli_json = json.loads(capsys.readouterr().out)
    assert cli_json["found"] is True
    assert np.allclose(cli_json["centroid"], [5.0, -2.0, 20.0], atol=0.3)

    parsed_txt = parse_bridge_args(["center-point", "15.05,-2,20"])
    run_commands(parsed_txt, send_command_fn=lambda ep, pl, port=8765: payload)
    cli_txt = capsys.readouterr().out
    assert "Interior Centroid" in cli_txt


def test_scan_sections_transitions_and_pinches():
    """scan_sections detects 2->1 leg-to-pelvis transitions, neck pinch, and islands."""
    from cad.core.analysis import scan_sections
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.primitives import BoxModel, CylinderModel

    # Simple humanoid-like stack: two legs (Z=0..40) -> torso (Z=40..80) -> narrow neck (Z=80..90) -> head (Z=90..110)
    leg_l = CylinderModel(radius=6.0, height=40.0, segments=20, name="LegL").translate(-10.0, 0.0, 0.0)
    leg_r = CylinderModel(radius=6.0, height=40.0, segments=20, name="LegR").translate(10.0, 0.0, 0.0)
    torso = BoxModel(32.0, 16.0, 40.0, name="Torso").translate(0.0, 0.0, 40.0)
    neck = CylinderModel(radius=4.5, height=10.0, segments=20, name="Neck").translate(0.0, 0.0, 80.0)
    head = CylinderModel(radius=10.0, height=20.0, segments=24, name="Head").translate(0.0, 0.0, 90.0)
    fig = ObjectGroup("Figure", [leg_l, leg_r, torso, neck, head])

    rep = scan_sections(fig, axis="Z", num_slices=22)
    assert rep.axis == "Z"
    assert rep.slice_count == 22
    assert abs(rep.symmetry_x_mm) < 0.5
    # Must detect 2 -> 1 loop transition where legs meet torso
    assert any(tr["from_loops"] == 2 and tr["to_loops"] == 1 for tr in rep.transitions)
    # Must detect local area minimum around neck (Z ~ 80..90)
    assert any(75.0 <= m["coord_mm"] <= 95.0 for m in rep.area_minima)
    assert len(rep.islands) == 5
    assert "=== Mesh Cross-Section Scan" in rep.summary_text()


def test_verify_rig_passes_and_flags_defects():
    """verify_rig passes on clean symmetric interior rig and flags outside bones, drift, and leaks."""
    import numpy as np
    from cad.core.analysis import verify_rig
    from cad.core.geometry.bone import Bone
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.geometry.skinning import compute_bone_weights
    from cad.core.primitives import BoxModel

    # 1. Clean interior symmetric rig
    body = BoxModel(60.0, 24.0, 80.0, name="Body")
    spine = Bone.from_points("Spine", [0.0, 0.0, 10.0], [0.0, 0.0, 70.0], radius=3.0)
    arm_l = spine.add_child_bone_world("Arm_L", [10.0, 0.0, 60.0], [22.0, 0.0, 40.0], radius=2.0)
    arm_r = spine.add_child_bone_world("Arm_R", [-10.0, 0.0, 60.0], [-22.0, 0.0, 40.0], radius=2.0)
    bones = [spine, arm_l, arm_r]
    W = compute_bone_weights(body, bones, method="distance", isolate_sides=True)
    spine.skin(body, bones=bones, weights=W)

    rig_group = ObjectGroup("CleanRig", [body, spine])
    clean = verify_rig(rig_group)
    assert clean.passed is True
    assert clean.bone_count == 3
    assert clean.outside_bones == []
    assert len(clean.symmetry_pairs) == 1
    assert clean.symmetry_pairs[0]["symmetric"] is True
    assert clean.skinning_checks[0]["cross_side_leak_vertices"] == 0
    assert "[PASSED]" in clean.summary_text()

    # 2. Defective rig: Arm_R pokes outside box AND breaks symmetry
    arm_r_bad = spine.add_child_bone_world("Arm_R", [-10.0, 0.0, 60.0], [-45.0, 0.0, 40.0], radius=2.0)
    bad = verify_rig(body, bones=[spine, arm_l, arm_r_bad])
    assert bad.passed is False
    assert "Arm_R" in bad.outside_bones
    assert len(bad.symmetry_warnings) >= 1
    assert "[WARNINGS FOUND]" in bad.summary_text()


def test_bridge_scan_sections_and_rig_check_requests_and_cli(capsys):
    """GET /analysis/scan_sections, GET /analysis/rig_check, and their CLI commands work end-to-end."""
    import json
    from http import HTTPStatus
    from unittest.mock import MagicMock

    from cad.core.bridge.bridge import run_commands
    from cad.core.bridge.cli_parser import parse_bridge_args
    from cad.core.bridge.requests.base import RequestContext
    from cad.core.bridge.requests.get_rig_check import GetRigCheckRequest
    from cad.core.bridge.requests.get_scan_sections import GetScanSectionsRequest
    from cad.core.geometry.bone import Bone
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.primitives import BoxModel

    box = BoxModel(30.0, 20.0, 40.0, name="Torso")
    spine = Bone.from_points("Spine", [0.0, 0.0, 5.0], [0.0, 0.0, 35.0])
    scene_grp = ObjectGroup("RiggedTorso", [box, spine])

    mock_bridge = MagicMock()
    mock_bridge.get_active_model.return_value = scene_grp
    mock_bridge._find_object_by_name.return_value = scene_grp

    # Scan sections request
    s_status, s_payload = GetScanSectionsRequest().handle(
        RequestContext(
            bridge=mock_bridge,
            method="GET",
            path="/analysis/scan_sections",
            raw_path="/analysis/scan_sections?axis=Z&slices=6",
            query={"axis": ["Z"], "slices": ["6"]},
            data={},
        )
    )
    assert s_status == HTTPStatus.OK
    assert s_payload["slice_count"] == 6

    # Rig check request
    r_status, r_payload = GetRigCheckRequest().handle(
        RequestContext(
            bridge=mock_bridge,
            method="GET",
            path="/analysis/rig_check",
            raw_path="/analysis/rig_check",
            query={},
            data={},
        )
    )
    assert r_status == HTTPStatus.OK
    assert r_payload["passed"] is True
    assert r_payload["bone_count"] == 1

    # CLI commands (--json)
    from unittest.mock import patch

    with patch("cad.core.bridge.commands.base.CommandContext.get_json", return_value=s_payload):
        run_commands(parse_bridge_args(["scan-sections", "Z", "6", "--json"]))
        assert json.loads(capsys.readouterr().out)["slice_count"] == 6

    with patch("cad.core.bridge.commands.base.CommandContext.get_json", return_value=r_payload):
        run_commands(parse_bridge_args(["rig-check", "--json"]))
        assert json.loads(capsys.readouterr().out)["passed"] is True


def test_render_xray_bones_and_multiview_contact_sheet(tmp_path):
    """render_scene_to_image draws X-ray bone gizmos and render_multiview_to_file tiles contact sheets."""
    import numpy as np
    from PIL import Image
    from cad.core.geometry.bone import Bone
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.primitives import BoxModel
    from cad.core.rendering.image_renderer import (
        render_multiview_to_file,
        render_scene_to_image,
    )

    body = BoxModel(30.0, 20.0, 50.0, name="Body")
    spine = Bone.from_points("Spine", [0.0, 0.0, 5.0], [0.0, 0.0, 45.0], radius=3.0)
    arm = spine.add_child_bone_world("Arm_L", [5.0, 0.0, 35.0], [14.0, 0.0, 20.0], radius=2.0)
    rig = ObjectGroup("Rig", [body, spine])

    # 1. X-ray bones render visibly differs from plain mesh-only render
    img_plain = render_scene_to_image(rig, width=200, height=200, show_bones=False)
    img_xray = render_scene_to_image(rig, width=200, height=200, xray_bones=True, bone_labels=True)
    assert img_xray.size == (200, 200)
    assert not np.array_equal(np.asarray(img_plain), np.asarray(img_xray))

    # 2. Bone-only scene (no mesh faces) still renders visible skeleton
    img_bones_only = render_scene_to_image(spine, width=160, height=160, show_bones=True)
    arr_bo = np.asarray(img_bones_only)
    assert np.any(arr_bo != arr_bo[0, 0])

    # 3. Multi-view contact sheet with focus_target produces tiled width (3 * panel_width)
    sheet_path = tmp_path / "rig_sheet.png"
    saved = render_multiview_to_file(
        sheet_path,
        rig,
        views=("front", "side", "iso"),
        panel_width=160,
        panel_height=140,
        focus_target=arm,
        xray_bones=True,
    )
    assert saved.is_file()
    with Image.open(saved) as im:
        assert im.size == (480, 140)


def test_bridge_screenshot_request_and_cli(tmp_path, capsys):
    """POST /screenshot and `cad-bridge screenshot` write single and multi-view PNGs with X-ray bones."""
    import json
    from http import HTTPStatus
    from unittest.mock import MagicMock

    from PIL import Image
    from cad.core.bridge.bridge import run_commands
    from cad.core.bridge.cli_parser import parse_bridge_args
    from cad.core.bridge.requests.base import RequestContext
    from cad.core.bridge.requests.post_screenshot import PostScreenshotRequest
    from cad.core.geometry.bone import Bone
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.primitives import BoxModel

    body = BoxModel(30.0, 20.0, 50.0, name="Body")
    spine = Bone.from_points("Spine", [0.0, 0.0, 5.0], [0.0, 0.0, 45.0], radius=3.0)
    rig = ObjectGroup("Rig", [body, spine])

    mock_bridge = MagicMock()
    mock_bridge.get_active_model.return_value = rig
    mock_bridge._find_object_by_name.return_value = spine

    out_png = tmp_path / "shot.png"
    status, payload = PostScreenshotRequest().handle(
        RequestContext(
            bridge=mock_bridge,
            method="POST",
            path="/screenshot",
            raw_path="/screenshot",
            query={},
            data={
                "filepath": str(out_png),
                "views": "front,side",
                "width": 160,
                "height": 120,
                "xray_bones": True,
                "focus": "Spine",
            },
        )
    )
    assert status == HTTPStatus.OK
    assert payload["status"] == "ok"
    assert payload["bone_count"] == 1
    assert payload["xray_bones"] is True
    assert out_png.is_file()
    with Image.open(out_png) as im:
        assert im.size == (320, 120)

    # CLI screenshot command parses --xray-bones, --focus, and views
    captured = {}

    def fake_send(ep, pl, port=8765):
        captured["ep"] = ep
        captured["pl"] = pl
        return payload

    parsed = parse_bridge_args(["screenshot", str(out_png), "front,side", "--xray-bones", "--focus", "Spine", "--json"])
    run_commands(parsed, send_command_fn=fake_send)
    assert captured["ep"] == "screenshot"
    assert captured["pl"]["views"] == "front,side"
    assert captured["pl"]["xray_bones"] is True
    assert captured["pl"]["focus"] == "Spine"
    assert json.loads(capsys.readouterr().out)["status"] == "ok"


def test_cad_save_image_with_xray_bones_and_param(tmp_path):
    """cad save -i supports --param overrides, --xray-bones, and --views contact sheets."""
    from PIL import Image
    from cad.save import main as save_main

    scene_code = """\
from cad.scene import BaseScene, BoxModel, Bone, ObjectGroup

class PoseTestScene(BaseScene):
    name = "PoseTest"
    def __init__(self):
        super().__init__()
        self.bend = 0.0
        self.model = self.construct_model()
    def construct_model(self):
        box = BoxModel(20.0, 20.0, 40.0, name="Arm")
        b0 = Bone.from_points("Root", [0.0, 0.0, 0.0], [0.0, 0.0, 20.0])
        b1 = b0.add_child_bone_world("Tip", [0.0, 0.0, 20.0], [0.0, 0.0, 40.0])
        b0.skin(box)
        b1.set_pose_offset(self.bend, 0.0, 0.0)
        return ObjectGroup("RiggedArm", [box, b0])
"""
    out_img = tmp_path / "pose_sheet.png"
    save_main([
        "--code", scene_code,
        "-i", str(out_img),
        "--views", "front,side",
        "--resolution", "160x120",
        "--supersample", "1",
        "--xray-bones",
        "--param", "bend=45",
        "--no-progress",
    ])
    assert out_img.is_file()
    with Image.open(out_img) as im:
        assert im.size == (320, 120)


def test_builtin_bridge_commands_have_zero_argument_conflicts():
    """CI guard: ensure no built-in BridgeCommand introduces an incompatible flag collision."""
    from cad.core.bridge.cli_parser import GLOBAL_RESERVED_FLAGS, collect_command_arguments
    from cad.core.bridge.commands import get_command_map

    registrar = collect_command_arguments(get_command_map(), reserved_flags=GLOBAL_RESERVED_FLAGS)
    assert not registrar.has_conflicts, f"Unexpected bridge CLI conflicts: {registrar.conflicts}"
    assert registrar.conflicts == []


def test_dynamic_command_argument_registration_and_shared_merging(caplog):
    """Verify compatible shared flags merge cleanly and incompatible collisions are logged & skipped gracefully."""
    import logging
    from cad.core.bridge.cli_parser import (
        ArgumentConflictError,
        build_parser,
        collect_command_arguments,
    )
    from cad.core.bridge.commands.base import BridgeCommand

    # 1. Built-in commands merge shared flags (--axis, --clear, --min-z/--min-coord, --max-z/--max-coord)
    parser = build_parser()
    ns_fc = parser.parse_args(["solidify", "--axis", "X", "--min-z", "2.0", "--max-coord", "18.5", "--plug-only"])
    assert ns_fc.axis == "X"
    assert ns_fc.min_coord == pytest.approx(2.0)
    assert ns_fc.max_coord == pytest.approx(18.5)
    assert ns_fc.plug_only is True

    ns_sec = parser.parse_args(["section", "--clear", "--flip"])
    assert ns_sec.clear is True
    assert ns_sec.flip is True

    ns_snap = parser.parse_args(["snapshot", "out.png", "--live", "--resolution", "640x480", "--xray-bones"])
    assert ns_snap.live is True
    assert ns_snap.resolution == "640x480"
    assert ns_snap.xray_bones is True

    # 2. Custom compatible shared flag merges aliases, choices, and owners
    class CmdA(BridgeCommand):
        name = "cmd-a"

        @classmethod
        def register_arguments(cls, p):
            p.add_argument("--mode", type=str, default="fast", choices=["fast", "accurate"], help="Mode for A")

        def execute(self, args, ctx):
            return None

    class CmdB(BridgeCommand):
        name = "cmd-b"

        @classmethod
        def register_arguments(cls, p):
            p.add_argument("--mode", "--run-mode", dest="mode", type=str, default="fast", choices=["accurate", "ultra"], help="Mode for B")

        def execute(self, args, ctx):
            return None

    custom_parser = build_parser(command_map={"cmd-a": CmdA(), "cmd-b": CmdB()})
    ns_ultra = custom_parser.parse_args(["cmd-b", "--run-mode", "ultra"])
    assert ns_ultra.mode == "ultra"
    help_text = custom_parser.format_help()
    assert "cmd-a, cmd-b" in help_text

    # 3. Incompatible collision does NOT crash build_parser: it skips the colliding arg, records conflict, and logs an error
    class CmdConflict(BridgeCommand):
        name = "cmd-conflict"

        @classmethod
        def register_arguments(cls, p):
            p.add_argument("--mode", type=int, default=1, help="Integer mode")
            p.add_argument("--extra-ok", action="store_true", help="Non-colliding flag still registers")

        def execute(self, args, ctx):
            return None

    with caplog.at_level(logging.ERROR, logger="cad.core.bridge.cli_parser"):
        reg = collect_command_arguments({"cmd-a": CmdA(), "cmd-conflict": CmdConflict()})
        assert reg.has_conflicts
        assert len(reg.conflicts) == 1
        c = reg.conflicts[0]
        assert c.command == "cmd-conflict"
        assert c.flags == ("--mode",)
        assert "cmd-a" in c.existing_owners
        assert "type" in c.reason

        # Parser still builds and keeps CmdA's --mode AND CmdConflict's non-colliding --extra-ok
        resilient_parser = build_parser(command_map={"cmd-a": CmdA(), "cmd-conflict": CmdConflict()})
        ns_ok = resilient_parser.parse_args(["cmd-conflict", "--extra-ok", "--mode", "fast"])
        assert ns_ok.extra_ok is True
        assert ns_ok.mode == "fast"
    assert any("cmd-conflict" in rec.message and "--mode" in rec.message for rec in caplog.records)

    # Strict opt-in still raises ArgumentConflictError if explicitly requested
    with pytest.raises(ArgumentConflictError):
        reg.raise_for_conflicts()

    # 4. Colliding with a reserved global flag is also recorded & skipped gracefully
    class CmdReserved(BridgeCommand):
        name = "cmd-reserved"

        @classmethod
        def register_arguments(cls, p):
            p.add_argument("--port", type=int, default=9999)

        def execute(self, args, ctx):
            return None

    reg_res = collect_command_arguments({"cmd-reserved": CmdReserved()})
    assert reg_res.has_conflicts
    assert reg_res.conflicts[0].reason == "reserved_global_flag"
    # build_parser still succeeds with global --port intact
    p_res = build_parser(command_map={"cmd-reserved": CmdReserved()})
    assert p_res.parse_args(["cmd-reserved", "--port", "8765"]).port == 8765


def _make_rig_guide_mock_ctx():
    from types import SimpleNamespace

    sent = []
    got = []

    def _send(endpoint: str, payload: dict, timeout: float = 15.0):
        sent.append((endpoint, payload))
        return {"status": "queued", **payload}

    def _get(endpoint: str, timeout: float = 15.0):
        got.append(endpoint)
        return {
            "active": True,
            "passed": True,
            "pin_count": 2,
            "outside_pins": [],
            "asymmetric_pairs": [],
            "warnings": [],
        }

    ctx = SimpleNamespace(port=8765, get_json=_get, send_command=_send)
    return ctx, sent, got


def test_rig_guides_cli_set_pins_json_and_file(tmp_path):
    import json

    cmd = get_command_map(refresh=True)["rig-guides"]
    ctx, sent, _ = _make_rig_guide_mock_ctx()

    payload_str = json.dumps({"pelvis": [0, 22, 36.5], "ear_r": [-6.5, -36.0, 63.0]})
    args = parse_bridge_args(["rig-guides", "set-pins", payload_str])[0]
    cmd.execute(args, ctx)
    assert sent[-1][0] == "rig/guides"
    assert sent[-1][1] == {
        "action": "set_pins",
        "pins": {"pelvis": [0.0, 22.0, 36.5], "ear_r": [-6.5, -36.0, 63.0]},
    }

    pins_file = tmp_path / "pins.json"
    pins_file.write_text(json.dumps({"chest": [0.0, -16.0, 40.3]}), encoding="utf-8")
    args2 = parse_bridge_args(["rig-guides", "set-pins", "--pins-file", str(pins_file)])[0]
    cmd.execute(args2, ctx)
    assert sent[-1][1] == {"action": "set_pins", "pins": {"chest": [0.0, -16.0, 40.3]}}

    args3 = parse_bridge_args(["rig-guides", "set-pins", "-"])[0]
    with patch("sys.stdin", io.StringIO(json.dumps({"neck": [0, -26, 44]}))):
        cmd.execute(args3, ctx)
    assert sent[-1][1] == {"action": "set_pins", "pins": {"neck": [0.0, -26.0, 44.0]}}


def test_rig_guides_cli_pos_negative_and_no_mirror():
    cmd = get_command_map(refresh=True)["rig-guides"]
    ctx, sent, _ = _make_rig_guide_mock_ctx()

    args = parse_bridge_args(["rig-guides", "frontupper_r", "--pos=-9.5,-19.0,36.0", "--no-mirror"])[0]
    cmd.execute(args, ctx)
    assert sent[-1][1] == {
        "action": "set_pin",
        "pin": "frontupper_r",
        "position": [-9.5, -19.0, 36.0],
        "mirror": False,
    }

    args2 = parse_bridge_args(["rig-guides", "ear_l", "--pos=6.5,-36.0,63.0"])[0]
    cmd.execute(args2, ctx)
    assert sent[-1][1]["mirror"] is True

    args3 = parse_bridge_args(["rig-guides", "set-pin", "frontupper_l", "--pos=9.5,-10.63,36.0", "--no-mirror"])[0]
    cmd.execute(args3, ctx)
    assert sent[-1][1] == {
        "action": "set_pin",
        "pin": "frontupper_l",
        "position": [9.5, -10.63, 36.0],
        "mirror": False,
    }


def test_rig_guides_check_cli_and_endpoint():
    from http import HTTPStatus
    from types import SimpleNamespace

    from cad.core.bridge.collab_bridge import CollabBridge
    from cad.core.bridge.requests.get_rig_guides_check import evaluate_rig_guides
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.primitives import BoxModel
    from cad.core.rigging.auto_rig import RigGuideSet

    cmd = get_command_map(refresh=True)["rig-guides"]
    ctx, _, got = _make_rig_guide_mock_ctx()
    args = parse_bridge_args(["rig-guides", "check", "--json"])[0]
    cmd.execute(args, ctx)
    assert got == ["rig/guides/check"]

    body = BoxModel(20.0, 20.0, 20.0, name="Body")
    leg_l = BoxModel(6.0, 6.0, 12.0, name="Leg_L")
    leg_l.position = [10.0, 5.0, 0.0]
    leg_r = BoxModel(6.0, 6.0, 12.0, name="Leg_R")
    leg_r.position = [-10.0, 0.0, 0.0]
    group = ObjectGroup(name="Creature", objects=[body, leg_l, leg_r])

    guides = RigGuideSet(
        pins={
            "pelvis": [0.0, 0.0, 10.0],
            "leg_l": [10.0, 5.0, 6.0],
            "leg_r": [-10.0, 0.0, 6.0],
            "floating": [50.0, 50.0, 50.0],
        },
        symmetry_axis=0,
        symmetry_center=0.0,
    )

    report = evaluate_rig_guides(group, guides)
    assert report["active"] is True
    assert report["passed"] is False
    assert report["pin_count"] == 4
    assert report["outside_pins"] == ["floating"]
    assert report["pins"]["pelvis"]["inside"] is True
    assert report["pins"]["pelvis"]["part"] == "Body"
    assert report["pins"]["leg_l"]["part"] == "Leg_L"
    assert report["pins"]["floating"]["inside"] is False
    assert len(report["asymmetric_pairs"]) == 1
    assert report["asymmetric_pairs"][0]["delta_mm"] == pytest.approx(5.0, abs=0.05)

    router = get_request_router(refresh=True)
    handler = router.resolve("GET", "/rig/guides/check")
    assert handler is not None
    bridge = CollabBridge()
    bridge.app = SimpleNamespace(
        active_scene=SimpleNamespace(get_model=lambda: group),
        renderer=SimpleNamespace(rig_guides=guides),
    )
    code, resp = handler.handle(
        RequestContext(bridge=bridge, method="GET", path="/rig/guides/check", raw_path="/rig/guides/check", query={}, data={})
    )
    assert code == HTTPStatus.OK
    assert resp["outside_pins"] == ["floating"]


def test_screenshot_xray_guides_cli_and_render(tmp_path):
    from http import HTTPStatus
    from types import SimpleNamespace

    from cad.core.bridge.collab_bridge import CollabBridge
    from cad.core.primitives import BoxModel
    from cad.core.rendering.image_renderer import render_scene_to_image
    from cad.core.rigging.auto_rig import RigGuideSet

    cmd = get_command_map(refresh=True)["screenshot"]
    ctx, sent, _ = _make_rig_guide_mock_ctx()
    out_file = tmp_path / "guides_xray.png"

    args = parse_bridge_args(
        ["screenshot", str(out_file), "front,side", "--xray-guides", "--guide-labels", "--rulers"]
    )[0]
    cmd.execute(args, ctx)
    assert sent[-1][0] == "screenshot"
    assert sent[-1][1]["xray_guides"] is True
    assert sent[-1][1]["guide_labels"] is True
    assert sent[-1][1]["show_rulers"] is True

    box = BoxModel(20.0, 20.0, 20.0, name="Cube")
    guides = RigGuideSet(
        pins={"pelvis": [0.0, 0.0, 10.0], "hip_l": [5.0, 0.0, 10.0], "hip_r": [-5.0, 0.0, 10.0]},
        custom_edges=[("pelvis", "hip_l"), ("pelvis", "hip_r")],
    )
    img = render_scene_to_image(
        box,
        width=200,
        height=150,
        rig_guides=guides,
        xray_guides=True,
        guide_labels=True,
    )
    assert img.size == (200, 150)

    router = get_request_router(refresh=True)
    handler = router.resolve("POST", "/screenshot")
    bridge = CollabBridge()
    bridge.app = SimpleNamespace(
        active_scene=SimpleNamespace(get_model=lambda: box),
        renderer=SimpleNamespace(rig_guides=guides, camera=None),
    )
    code, resp = handler.handle(
        RequestContext(
            bridge=bridge,
            method="POST",
            path="/screenshot",
            raw_path="/screenshot",
            query={},
            data={"filepath": str(out_file), "views": "front,side", "width": 160, "height": 120, "xray_guides": True, "guide_labels": True},
        )
    )
    assert code == HTTPStatus.OK
    assert resp["xray_guides"] is True
    assert resp["guide_count"] == 3
    assert out_file.is_file()


def test_status_live_scene_objects_and_tree_world_bounds():
    from types import SimpleNamespace

    from cad.core.bridge.collab_bridge import CollabBridge
    from cad.core.geometry.object_group import ObjectGroup
    from cad.core.primitives import BoxModel

    initial_model = BoxModel(10.0, 10.0, 10.0, name="OldModel")
    new_part = BoxModel(10.0, 20.0, 30.0, name="MovedPart")
    new_part.position = [5.0, -4.0, 10.0]
    new_model = ObjectGroup(name="LiveModel", objects=[new_part])

    bridge = CollabBridge()
    bridge.update_scene("Showcase", "showcase.py", model=initial_model)
    bridge.app = SimpleNamespace(active_scene=SimpleNamespace(get_model=lambda: new_model))

    snap = bridge.get_snapshot()
    assert [o["name"] for o in snap["scene_objects"]] == ["LiveModel", "MovedPart"]

    tree_resp = bridge.get_scene_tree()
    child = tree_resp["tree"]["children"][0]
    assert child["name"] == "MovedPart"
    assert child["bounds_min"] == [0.0, -14.0, 10.0]
    assert child["bounds_max"] == [10.0, 6.0, 40.0]
    assert child["center"] == [5.0, -4.0, 25.0]


def _make_mock_cmd_ctx(get_res=None, send_res=None):
    from unittest.mock import MagicMock

    ctx = MagicMock()
    ctx.port = 8765
    ctx.get_json = MagicMock(return_value=get_res if get_res is not None else {})
    ctx.send_command = MagicMock(return_value=send_res if send_res is not None else {"status": "ok"})
    return ctx


def test_bridge_commands_skeleton_graph_topology_scan_sections():
    import argparse

    from cad.core.analysis.anatomy import extract_skeleton_graph, scan_sections
    from cad.core.analysis.topology import analyze_topology
    from cad.core.bridge.commands.scan_sections import ScanSectionsCommand
    from cad.core.bridge.commands.skeleton_graph import SkeletonGraphCommand
    from cad.core.bridge.commands.topology import TopologyCommand
    from cad.core.primitives import BoxModel

    ctx_err = _make_mock_cmd_ctx(get_res={"error": "no model"})
    cmd_sg = SkeletonGraphCommand()
    cmd_sg.execute(
        argparse.Namespace(target="16", value="20", min_branch_ratio=0.1, bend_angle=25.0, json=False),
        ctx_err,
    )
    cmd_sg.execute(
        argparse.Namespace(target="Hero", value=None, min_branch_ratio=None, bend_angle=None, json=True),
        ctx_err,
    )
    box_s = BoxModel(10.0, 10.0, 10.0, name="Hero")
    ctx_ok = _make_mock_cmd_ctx(get_res=extract_skeleton_graph(box_s, num_bands=6).to_dict())
    cmd_sg.execute(argparse.Namespace(target=None, value=None, json=False), ctx_ok)

    cmd_top = TopologyCommand()
    cmd_top.execute(argparse.Namespace(target="Box", json=True), _make_mock_cmd_ctx(get_res={"summary": "ok"}))
    cmd_top.execute(argparse.Namespace(target="Box", json=False), _make_mock_cmd_ctx(get_res={"summary": "Topology OK"}))
    top_dict = analyze_topology(box_s).to_dict()
    top_dict.pop("summary", None)
    cmd_top.execute(argparse.Namespace(target=None, json=False), _make_mock_cmd_ctx(get_res=top_dict))

    cmd_sc = ScanSectionsCommand()
    cmd_sc.execute(
        argparse.Namespace(
            target="12", value=None, axis="Z", min_coord=0.0, max_coord=100.0,
            origin="0,0,0", radius=15.0, json=False,
        ),
        _make_mock_cmd_ctx(get_res={"error": "failed"}),
    )
    cmd_sc.execute(
        argparse.Namespace(target="Hero", value=None, axis="Z", json=False),
        _make_mock_cmd_ctx(get_res=scan_sections(box_s, axis="Z", num_slices=4).to_dict()),
    )


def test_bridge_commands_screenshot_slice_center_rig_check_code_fill_cavity():
    import argparse

    from cad.core.analysis.anatomy import verify_rig
    from cad.core.bridge.commands.code import CodeCommand
    from cad.core.bridge.commands.fill_cavity import FillCavityCommand
    from cad.core.bridge.commands.rig_check import RigCheckCommand
    from cad.core.bridge.commands.screenshot import ScreenshotCommand
    from cad.core.bridge.commands.slice_center import SliceCenterCommand, _parse_normal_arg, _parse_point_arg
    from cad.core.primitives import BoxModel

    cmd_ss = ScreenshotCommand()
    with pytest.raises(ValueError):
        cmd_ss.execute(argparse.Namespace(target=None, value=None), _make_mock_cmd_ctx())
    cmd_ss.execute(
        argparse.Namespace(
            target="out.png", value="front", views=None,
            show_bones=True, xray_bones=True, bone_labels=True, bone_axes=True,
            focus="Head", show_rulers=True, ruler_step=10.0, json=False,
        ),
        _make_mock_cmd_ctx(send_res={"filepath": "out.png", "width": 640, "height": 480, "views": ["front"], "bone_count": 5}),
    )
    cmd_ss.execute(
        argparse.Namespace(target="out.png", value=None, views="front,side", json=False),
        _make_mock_cmd_ctx(send_res={"error": "render failed"}),
    )

    with pytest.raises(ValueError):
        _parse_point_arg("1,2")
    assert _parse_normal_arg("1,0,0") == [1.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        _parse_normal_arg("bad_axis")

    cmd_sl = SliceCenterCommand()
    with pytest.raises(ValueError):
        cmd_sl.execute(argparse.Namespace(target=None, value=None), _make_mock_cmd_ctx())
    cmd_sl.execute(
        argparse.Namespace(target="1,2,3", value="0,0,1", axis="Z", json=False),
        _make_mock_cmd_ctx(send_res={"error": "miss"}),
    )

    cmd_rc = RigCheckCommand()
    cmd_rc.execute(argparse.Namespace(target=None, json=False), _make_mock_cmd_ctx(get_res={"error": "no rig"}))
    cmd_rc.execute(
        argparse.Namespace(target="Hero", json=False),
        _make_mock_cmd_ctx(get_res=verify_rig(BoxModel(10.0, 10.0, 10.0)).to_dict()),
    )

    cmd_code = CodeCommand()
    cmd_code.execute(argparse.Namespace(target=None, json=False), _make_mock_cmd_ctx(get_res={"error": "none"}))
    cmd_code.execute(argparse.Namespace(target=None, json=False), _make_mock_cmd_ctx(get_res={"code": "x = 1", "scene_name": "s"}))
    cmd_code.execute(argparse.Namespace(target=None, json=True), _make_mock_cmd_ctx(get_res={"code": "x = 1", "scene_name": "s"}))
    with patch("builtins.print", side_effect=[UnicodeEncodeError("cp1252", "x", 0, 1, "bad"), None]):
        cmd_code.execute(argparse.Namespace(target=None, json=False), _make_mock_cmd_ctx(get_res={"code": "x = 1"}))

    cmd_fc = FillCavityCommand()
    cmd_fc.execute(
        argparse.Namespace(
            command="fill-cavity", target="Housing", plug_only=False, close_holes=True,
            algorithm="step_slice", auto_cap=True, axis="Z", step=1.0,
            min_vol=10.0, min_coord=0.0, max_coord=50.0,
        ),
        _make_mock_cmd_ctx(),
    )


def test_bridge_instances_and_shutdown_commands():
    import argparse
    from unittest.mock import MagicMock

    from cad.core.bridge.commands.instances import InstancesCommand
    from cad.core.bridge.commands.shutdown import ShutdownCommand

    ctx = CommandContext(
        port=8766,
        query_status_fn=MagicMock(return_value={}),
        send_command_fn=MagicMock(return_value={"status": "shutting_down"}),
        query_object_fn=MagicMock(return_value={}),
    )

    with patch("cad.core.bridge.collab_bridge.list_bridge_instances", return_value=[{"port": 8766, "mode": "gui"}]):
        inst_cmd = InstancesCommand()
        res = inst_cmd.execute(argparse.Namespace(no_probe=True), ctx)
        assert res["count"] == 1

    shut_cmd = ShutdownCommand()
    res_s = shut_cmd.execute(argparse.Namespace(), ctx)
    assert res_s["status"] == "shutting_down"
    ctx.send_command_fn.assert_called_with("shutdown", {}, port=8766)


def test_bridge_rig_guides_command_error_and_branch_paths(tmp_path):
    import argparse
    import json
    from unittest.mock import MagicMock

    from cad.core.bridge.commands.rig_guides import RigGuidesCommand

    sent = []

    def _send(ep, payload, port=8766, timeout=120.0):
        sent.append((ep, payload))
        return {"status": "ok"}

    ctx = CommandContext(
        port=8766,
        query_status_fn=MagicMock(return_value={}),
        send_command_fn=_send,
        query_object_fn=MagicMock(return_value={}),
    )
    cmd = RigGuidesCommand()

    for fake_resp in (
        {"error": "boom"},
        {"active": False, "message": "No guides"},
        {"active": True, "passed": False, "pin_count": 3, "outside_pins": ["a"], "asymmetric_pairs": [], "warnings": ["w1"]},
    ):
        with patch.object(ctx, "get_json", return_value=fake_resp):
            cmd.execute(argparse.Namespace(target="check", value=None, json=False), ctx)

    pf = tmp_path / "pins.json"
    pf.write_text(json.dumps({"root": "1,2,3", "head": [0, 0, 10]}), encoding="utf-8")
    cmd.execute(argparse.Namespace(target="set-pins", value=None, pins_file=str(pf), json=False), ctx)
    assert sent[-1][1]["action"] == "set_pins"

    with pytest.raises(ValueError):
        cmd.execute(argparse.Namespace(target="set-pins", value=None, pins_file=None, json=False), ctx)
    with pytest.raises(ValueError):
        cmd.execute(argparse.Namespace(target="set-pins", value="[]", pins_file=None, json=False), ctx)
    with pytest.raises(ValueError):
        cmd.execute(argparse.Namespace(target="set-pins", value='{"bad": 123}', pins_file=None, json=False), ctx)

    for ns in (
        argparse.Namespace(target="set-pin", value=None, pin=None, pos=None, no_mirror=False, json=False),
        argparse.Namespace(target="attach", value=None, pin=None, template=None, template_code=None, json=False),
        argparse.Namespace(target="add-child", value=None, pin=None, pos=None, json=False),
        argparse.Namespace(target="add-parent", value=None, pin=None, pos=None, json=False),
        argparse.Namespace(target="remove", value=None, pin=None, json=False),
        argparse.Namespace(target="mirror", value=None, pin=None, json=False),
        argparse.Namespace(target="copy", value=None, pin=None, json=False),
        argparse.Namespace(target="paste", value=None, pin=None, json=False),
        argparse.Namespace(target="symmetry", value=None, symmetry_axis=None, json=False),
    ):
        with pytest.raises(ValueError):
            cmd.execute(ns, ctx)

    cmd.execute(argparse.Namespace(target="elbow_l", value="1,2,3", pos=None, no_mirror=False, json=False), ctx)
    assert sent[-1][1]["pin"] == "elbow_l"
    with patch.object(ctx, "get_json", return_value={"active": False, "message": "none"}):
        cmd.execute(argparse.Namespace(target=None, value=None, pos=None, json=False), ctx)
    with patch.object(ctx, "get_json", return_value={"active": True, "pins": {"root": [0, 0, 0]}, "symmetry_center": 0.0}):
        cmd.execute(argparse.Namespace(target=None, value=None, pos=None, json=False), ctx)


def test_bridge_client_helpers_and_main_error_paths(tmp_path, monkeypatch):
    import argparse
    import urllib.error

    from cad.core.bridge.bridge import load_bridge_token, query_object, send_command

    monkeypatch.setenv("CAD_BRIDGE_TOKEN", "env-secret")
    assert load_bridge_token(8766) == "env-secret"
    monkeypatch.delenv("CAD_BRIDGE_TOKEN", raising=False)

    bad_tf = tmp_path / "bad_token.json"
    bad_tf.write_text("{bad json", encoding="utf-8")
    with patch("cad.core.bridge.bridge.bridge_token_file", return_value=bad_tf):
        assert load_bridge_token(9999) is None

    http_err = urllib.error.HTTPError("http://127.0.0.1:8765/x", 400, "Bad", {}, io.BytesIO(b"not json"))
    with patch("urllib.request.urlopen", side_effect=http_err):
        assert "error" in send_command("test", {})
    http_err2 = urllib.error.HTTPError("http://127.0.0.1:8765/object", 404, "Not Found", {}, io.BytesIO(b"not json"))
    with patch("urllib.request.urlopen", side_effect=http_err2):
        assert "error" in query_object("Missing")

    ns = argparse.Namespace(command="nonexistent_cmd", port=8766, config_dir=None, config=None)
    with pytest.raises(ValueError, match="Unknown bridge command"):
        run_commands([ns], command_map={})

    with patch("cad.core.bridge.bridge.run_commands", side_effect=ValueError("bad arg")):
        with pytest.raises(SystemExit) as e0:
            bridge_main(["status"])
        assert e0.value.code == 1

    http_err3 = urllib.error.HTTPError("http://127.0.0.1:8766/status", 500, "Err", {}, io.BytesIO(b"fail"))
    with patch("cad.core.bridge.bridge.run_commands", side_effect=http_err3):
        with pytest.raises(SystemExit) as e1:
            bridge_main(["status"])
        assert e1.value.code == 1

    with patch("cad.core.bridge.bridge.run_commands", side_effect=urllib.error.URLError("refused")):
        with pytest.raises(SystemExit) as e2:
            bridge_main(["status"])
        assert e2.value.code == 2

    with patch("cad.core.bridge.bridge.run_commands", side_effect=RuntimeError("boom")):
        with pytest.raises(SystemExit) as e3:
            bridge_main(["status"])
        assert e3.value.code == 1


def test_sdf_bridge_cli_command_all_subcommands(tmp_path):
    from unittest.mock import MagicMock

    from cad.core.bridge.commands.sdf import SDFCommand, _parse_points_spec

    # Verify parser builds with zero flag collisions for new SDFCommand
    parser = build_parser()
    assert parser is not None

    # Coordinate parser variants & validation
    assert _parse_points_spec("1,2,3") == [[1.0, 2.0, 3.0]]
    assert _parse_points_spec("1,2,3; 4,5,6") == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert _parse_points_spec("[1, 2, 3]") == [[1.0, 2.0, 3.0]]
    assert _parse_points_spec("[[1, 2, 3], [4, 5, 6]]") == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    for bad in ("", "1,2", "[1,2]", "[]"):
        with pytest.raises(ValueError):
            _parse_points_spec(bad)

    cmd = SDFCommand()
    sent = []

    def _send(ep, payload, port=8765, timeout=120.0):
        sent.append((ep, payload))
        if ep == "sdf/probe":
            return {"target": "Box", "count": 1, "probes": [{"point": [0, 0, 0], "sdf_mm": -5.0, "region": "inside", "gradient_norm": 0.0, "shape_type": "sphere", "critical_type": "attractor"}]}
        if ep == "sdf/flows":
            return {"target": "Box", "direction": "descent", "count": 1, "flows": []}
        if ep == "sdf/extrema":
            return {"target": "Box", "global_min": {"value_mm": -5.0, "position": [0, 0, 0]}, "global_max": {"value_mm": 5.0, "position": [10, 0, 0]}, "minima_count": 1, "maxima_count": 0, "saddles_count": 0}
        if ep == "sdf/screenshot":
            return {"status": "ok", "filepath": payload["filepath"], "width": 128, "height": 96, "mode": "2D Slice Heatmap + Contours", "view": "iso"}
        return {"status": "ok", "updated": payload}

    ctx = CommandContext(
        port=8765,
        query_status_fn=MagicMock(return_value={}),
        send_command_fn=_send,
        query_object_fn=MagicMock(return_value={}),
    )

    # 1. status & stats (GET)
    with patch.object(
        ctx,
        "get_json",
        return_value={
            "config": {"enabled": True, "mode": "2D Slice Heatmap + Contours", "resolution": 28, "show_hessian_minima": False},
            "stats": {"target": "Box", "grid_shape": [16, 16, 16], "analytical_sdf": True, "global_min": {"value_mm": -5.0}, "global_max": {"value_mm": 5.0}, "estimated_volume_mm3": 1000.0},
        },
    ):
        for argv in (["sdf", "status"], ["sdf", "stats", "Box", "--sdf-res", "20", "--json"]):
            ns = parse_bridge_args(argv)[0]
            cmd.execute(ns, ctx)

    # 2. probe (inline & from file)
    pf = tmp_path / "pts.json"
    pf.write_text("[[0,0,0],[1,2,3]]", encoding="utf-8")
    for argv in (
        ["sdf", "probe", "0,0,0;1,2,3", "--object", "Box", "--sdf-res", "24"],
        ["sdf", "probe", "--points-file", str(pf), "--no-hessian", "--json"],
    ):
        cmd.execute(parse_bridge_args(argv)[0], ctx)
    assert sent[-1][0] == "sdf/probe" and sent[-1][1]["include_hessian"] is False

    # 3. flows
    cmd.execute(
        parse_bridge_args(["sdf", "flows", "Box", "--seeds", "1,0,0", "--direction", "ascent", "--stride", "2.0", "--max-steps", "12", "--max-paths", "10", "--sdf-min", "-5", "--sdf-max", "5", "--sdf-res", "16"])[0],
        ctx,
    )
    assert sent[-1][0] == "sdf/flows" and sent[-1][1]["direction"] == "ascent"

    # 4. extrema / minima / maxima / saddles
    for sub in ("extrema", "minima", "maxima", "saddles"):
        cmd.execute(parse_bridge_args(["sdf", sub, "Box", "--sdf-res", "16", "--stride", "1.5", "--max-points", "20"])[0], ctx)
    assert sent[-1][0] == "sdf/extrema" and sent[-1][1]["kind"] == "saddles"

    # 5. screenshot
    cmd.execute(
        parse_bridge_args([
            "sdf", "screenshot", str(tmp_path / "out.png"),
            "--object", "Box", "--sdf-mode", "2d_slice", "--view", "top",
            "--width", "128", "--height", "96", "--render-mode", "Shaded",
            "--slice-axis", "Z", "--slice-offset", "5.0", "--slice-flip", "--no-cap",
            "--hessian", "--hide-mesh", "--opacity", "0.5", "--opaque-threshold", "-1.0",
            "--iso-levels", "6", "--point-size", "3.0", "--hessian-point-size", "8.0",
            "--no-slice-with-slicer",
        ])[0],
        ctx,
    )
    assert sent[-1][0] == "sdf/screenshot" and sent[-1][1]["cap"] is False
    with pytest.raises(ValueError):
        cmd.execute(parse_bridge_args(["sdf", "screenshot"])[0], ctx)

    # 6. enable / disable / config
    cmd.execute(parse_bridge_args(["sdf", "enable", "streamlines", "--sdf-res", "32"])[0], ctx)
    assert sent[-1][0] == "sdf/config" and sent[-1][1]["enabled"] is True
    cmd.execute(parse_bridge_args(["sdf", "disable"])[0], ctx)
    assert sent[-1][1]["enabled"] is False
    cmd.execute(parse_bridge_args(["sdf", "config", "opaque_3d", "--no-hessian", "--show-mesh"])[0], ctx)
    assert sent[-1][1]["show_hessian_minima"] is False and sent[-1][1]["hide_original_mesh"] is False

    with pytest.raises(ValueError):
        cmd.execute(parse_bridge_args(["sdf", "unknown_subcmd"])[0], ctx)
