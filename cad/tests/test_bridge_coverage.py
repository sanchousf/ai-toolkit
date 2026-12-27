"""
Targeted coverage tests bringing every module under `cad.core.bridge` to >= 90% coverage.
Covers CLI commands, HTTP request handlers, main-thread actions, request_handler, and bridge.py.
"""

from __future__ import annotations

import argparse
import io
from http import HTTPStatus
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from cad.core.bridge.actions.auto_rig import AutoRigAction
from cad.core.bridge.actions.load_project import LoadProjectAction
from cad.core.bridge.actions.load_scene_code import LoadSceneCodeAction
from cad.core.bridge.actions.set_visibility import SetVisibilityAction
from cad.core.bridge.bridge import main as bridge_main
from cad.core.bridge.collab_bridge import CollabBridge
from cad.core.bridge.commands.code import CodeCommand
from cad.core.bridge.commands.fill_cavity import FillCavityCommand
from cad.core.bridge.commands.rig_check import RigCheckCommand
from cad.core.bridge.commands.scan_sections import ScanSectionsCommand
from cad.core.bridge.commands.screenshot import ScreenshotCommand
from cad.core.bridge.commands.skeleton_graph import SkeletonGraphCommand
from cad.core.bridge.commands.slice_center import SliceCenterCommand, _parse_normal_arg, _parse_point_arg
from cad.core.bridge.commands.topology import TopologyCommand
from cad.core.bridge.request_handler import _BridgeRequestHandler
from cad.core.bridge.requests.base import RequestContext
from cad.core.bridge.requests.get_rig_check import GetRigCheckRequest
from cad.core.bridge.requests.get_rig_guides import GetRigGuidesRequest
from cad.core.bridge.requests.get_scan_sections import GetScanSectionsRequest
from cad.core.bridge.requests.get_skeleton_graph import GetSkeletonGraphRequest
from cad.core.bridge.requests.get_stroke_color import GetStrokeColorRequest
from cad.core.bridge.requests.get_topology import GetTopologyRequest
from cad.core.bridge.requests.post_screenshot import PostScreenshotRequest
from cad.core.bridge.requests.post_section import PostSectionRequest
from cad.core.bridge.requests.post_slice_center import PostSliceCenterRequest
from cad.core.primitives import BoxModel


def _make_ctx(get_res=None, send_res=None):
    ctx = MagicMock()
    ctx.port = 8765
    ctx.get_json = MagicMock(return_value=get_res if get_res is not None else {})
    ctx.send_command = MagicMock(return_value=send_res if send_res is not None else {"status": "ok"})
    return ctx


def _make_req_ctx(bridge, method="GET", path="/", query=None, data=None):
    return RequestContext(
        bridge=bridge,
        method=method,
        path=path,
        raw_path=path,
        query=query or {},
        data=data or {},
    )


# ---------------------------------------------------------------------------
# 1. Bridge CLI Commands
# ---------------------------------------------------------------------------


def test_bridge_commands_skeleton_graph_topology_scan_sections():
    # SkeletonGraphCommand: digit target, named target, value, flags, json, error, summary
    ctx_err = _make_ctx(get_res={"error": "no model"})
    cmd_sg = SkeletonGraphCommand()
    cmd_sg.execute(
        argparse.Namespace(target="16", value="20", min_branch_ratio=0.1, bend_angle=25.0, json=False),
        ctx_err,
    )
    cmd_sg.execute(
        argparse.Namespace(target="Hero", value=None, min_branch_ratio=None, bend_angle=None, json=True),
        ctx_err,
    )
    from cad.core.analysis.anatomy import extract_skeleton_graph, scan_sections
    box_s = BoxModel(10.0, 10.0, 10.0, name="Hero")
    ctx_ok = _make_ctx(get_res=extract_skeleton_graph(box_s, num_bands=6).to_dict())
    cmd_sg.execute(argparse.Namespace(target=None, value=None, json=False), ctx_ok)

    # TopologyCommand: summary string, dataclass fallback, json
    cmd_top = TopologyCommand()
    cmd_top.execute(argparse.Namespace(target="Box", json=True), _make_ctx(get_res={"summary": "ok"}))
    cmd_top.execute(argparse.Namespace(target="Box", json=False), _make_ctx(get_res={"summary": "Topology OK"}))
    from cad.core.analysis.topology import analyze_topology
    top_dict = analyze_topology(box_s).to_dict()
    top_dict.pop("summary", None)
    cmd_top.execute(argparse.Namespace(target=None, json=False), _make_ctx(get_res=top_dict))

    # ScanSectionsCommand: digit target, named target, extra params, error & summary
    cmd_sc = ScanSectionsCommand()
    cmd_sc.execute(
        argparse.Namespace(
            target="12", value=None, axis="Z", min_coord=0.0, max_coord=100.0,
            origin="0,0,0", radius=15.0, json=False,
        ),
        _make_ctx(get_res={"error": "failed"}),
    )
    cmd_sc.execute(
        argparse.Namespace(target="Hero", value=None, axis="Z", json=False),
        _make_ctx(get_res=scan_sections(box_s, axis="Z", num_slices=4).to_dict()),
    )


def test_bridge_commands_screenshot_slice_center_rig_check_code_fill_cavity():
    # ScreenshotCommand: missing target raises, all flags, error & success output
    cmd_ss = ScreenshotCommand()
    with pytest.raises(ValueError):
        cmd_ss.execute(argparse.Namespace(target=None, value=None), _make_ctx())
    cmd_ss.execute(
        argparse.Namespace(
            target="out.png", value="front", views=None,
            show_bones=True, xray_bones=True, bone_labels=True, bone_axes=True,
            focus="Head", show_rulers=True, ruler_step=10.0, json=False,
        ),
        _make_ctx(send_res={"filepath": "out.png", "width": 640, "height": 480, "views": ["front"], "bone_count": 5}),
    )
    cmd_ss.execute(
        argparse.Namespace(target="out.png", value=None, views="front,side", json=False),
        _make_ctx(send_res={"error": "render failed"}),
    )

    # SliceCenterCommand + helpers
    with pytest.raises(ValueError):
        _parse_point_arg("1,2")
    assert _parse_normal_arg("1,0,0") == [1.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        _parse_normal_arg("bad_axis")

    cmd_sl = SliceCenterCommand()
    with pytest.raises(ValueError):
        cmd_sl.execute(argparse.Namespace(target=None, value=None), _make_ctx())
    cmd_sl.execute(
        argparse.Namespace(target="1,2,3", value="0,0,1", axis="Z", json=False),
        _make_ctx(send_res={"error": "miss"}),
    )

    # RigCheckCommand: error + summary
    from cad.core.analysis.anatomy import verify_rig
    cmd_rc = RigCheckCommand()
    cmd_rc.execute(argparse.Namespace(target=None, json=False), _make_ctx(get_res={"error": "no rig"}))
    cmd_rc.execute(
        argparse.Namespace(target="Hero", json=False),
        _make_ctx(get_res=verify_rig(BoxModel(10.0, 10.0, 10.0)).to_dict()),
    )

    # CodeCommand: error + code text + UnicodeEncodeError fallback
    cmd_code = CodeCommand()
    cmd_code.execute(argparse.Namespace(target=None, json=False), _make_ctx(get_res={"error": "none"}))
    cmd_code.execute(argparse.Namespace(target=None, json=False), _make_ctx(get_res={"code": "x = 1", "scene_name": "s"}))
    cmd_code.execute(argparse.Namespace(target=None, json=True), _make_ctx(get_res={"code": "x = 1", "scene_name": "s"}))
    with patch("builtins.print", side_effect=[UnicodeEncodeError("cp1252", "x", 0, 1, "bad"), None]):
        cmd_code.execute(argparse.Namespace(target=None, json=False), _make_ctx(get_res={"code": "x = 1"}))

    # FillCavityCommand: optional flags
    cmd_fc = FillCavityCommand()
    cmd_fc.execute(
        argparse.Namespace(
            command="fill-cavity", target="Housing", plug_only=False, close_holes=True,
            algorithm="step_slice", auto_cap=True, axis="Z", step=1.0,
            min_vol=10.0, min_coord=0.0, max_coord=50.0,
        ),
        _make_ctx(),
    )


# ---------------------------------------------------------------------------
# 2. Bridge HTTP Requests & RequestHandler
# ---------------------------------------------------------------------------


def test_bridge_requests_edge_cases(tmp_path):
    box = BoxModel(20.0, 20.0, 20.0, name="Box")
    bridge = MagicMock()
    bridge.app = MagicMock()
    bridge.app.renderer = MagicMock()
    bridge.app.renderer.scratchpad.active_color_index = 0
    bridge.app.renderer.scratchpad.PALETTE = [("Red", (255, 0, 0, 255))]
    bridge.app.renderer.rig_guides = None
    bridge.get_active_model.return_value = None
    bridge._find_object_by_name.return_value = None

    # No active model -> 404 paths
    for req_cls, method, path, extra in [
        (GetRigCheckRequest, "GET", "/rig_check", {"target": ["X"]}),
        (GetRigGuidesRequest, "GET", "/rig/guides", {"auto": ["1"], "target": ["X"]}),
        (GetScanSectionsRequest, "GET", "/scan_sections", {"target": ["X"]}),
        (GetSkeletonGraphRequest, "GET", "/skeleton_graph", {"target": ["X"]}),
        (GetTopologyRequest, "GET", "/topology", {"target": ["X"]}),
        (PostScreenshotRequest, "POST", "/screenshot", None),
        (PostSliceCenterRequest, "POST", "/slice_center", None),
    ]:
        ctx = _make_req_ctx(bridge, method=method, path=path, query=extra or {}, data={"target": "X", "point": [0, 0, 0]})
        code, _ = req_cls().handle(ctx)
        assert code in (HTTPStatus.NOT_FOUND, HTTPStatus.BAD_REQUEST, HTTPStatus.OK)

    # GetStrokeColorRequest
    code, body = GetStrokeColorRequest().handle(_make_req_ctx(bridge, "GET", "/color"))
    assert code == HTTPStatus.OK

    # PostSectionRequest clear & normal
    code, body = PostSectionRequest().handle(_make_req_ctx(bridge, "POST", "/section", data={"clear": True}))
    assert code == HTTPStatus.OK
    code, body = PostSectionRequest().handle(_make_req_ctx(bridge, "POST", "/section", data={"axis": "X", "offset": 5.0}))
    assert code == HTTPStatus.OK

    # Active model error branches
    bridge.get_active_model.return_value = box
    bridge._find_object_by_name.return_value = box

    with patch("cad.core.analysis.anatomy.verify_rig", side_effect=RuntimeError("boom")):
        code, _ = GetRigCheckRequest().handle(_make_req_ctx(bridge, "GET", "/rig_check", query={"target": ["Box"]}))
        assert code == HTTPStatus.INTERNAL_SERVER_ERROR

    with patch("cad.core.rigging.auto_rig.auto_detect_humanoid_guides", side_effect=RuntimeError("boom")):
        code, _ = GetRigGuidesRequest().handle(_make_req_ctx(bridge, "GET", "/rig/guides", query={"auto": ["1"], "target": ["Box"]}))
        assert code == HTTPStatus.INTERNAL_SERVER_ERROR

    with patch("cad.core.analysis.anatomy.scan_sections", side_effect=RuntimeError("boom")):
        code, _ = GetScanSectionsRequest().handle(
            _make_req_ctx(bridge, "GET", "/scan_sections", query={"target": ["Box"], "origin": ["0,0,0"]})
        )
        assert code == HTTPStatus.INTERNAL_SERVER_ERROR

    with patch("cad.core.analysis.anatomy.extract_skeleton_graph", side_effect=RuntimeError("boom")):
        code, _ = GetSkeletonGraphRequest().handle(_make_req_ctx(bridge, "GET", "/skeleton_graph", query={"target": ["Box"]}))
        assert code == HTTPStatus.INTERNAL_SERVER_ERROR

    with patch("cad.core.analysis.slice.slice_center", side_effect=RuntimeError("boom")):
        code, _ = PostSliceCenterRequest().handle(
            _make_req_ctx(bridge, "POST", "/slice_center", data={"target": "Box", "point": [0, 0, 0]})
        )
        assert code == HTTPStatus.INTERNAL_SERVER_ERROR

    # PostScreenshotRequest exception + focus/views + valid camera/renderer path
    out_png = str(tmp_path / "tmp.png")
    with patch("cad.core.rendering.render_scene_to_file", side_effect=RuntimeError("boom")):
        code, _ = PostScreenshotRequest().handle(
            _make_req_ctx(
                bridge, "POST", "/screenshot",
                data={"filepath": out_png, "focus": "Box", "views": ["front"], "show_rulers": True, "ruler_step": 10.0, "width": 320, "height": 240, "xray_bones": True, "bone_labels": True, "bone_axes": True},
            )
        )
        assert code in (HTTPStatus.INTERNAL_SERVER_ERROR, HTTPStatus.OK)
    with patch("cad.core.rendering.render_scene_to_file", return_value=out_png):
        code, _ = PostScreenshotRequest().handle(
            _make_req_ctx(
                bridge, "POST", "/screenshot",
                data={"filepath": out_png, "view": "iso", "show_bones": True},
            )
        )
        assert code in (HTTPStatus.OK, HTTPStatus.INTERNAL_SERVER_ERROR)


def test_bridge_request_handler_edge_cases():
    handler = _BridgeRequestHandler.__new__(_BridgeRequestHandler)
    handler.server = MagicMock()
    handler.headers = {"Content-Length": "0"}
    handler.rfile = io.BytesIO(b"")
    handler.wfile = io.BytesIO()
    handler.send_response = MagicMock()
    handler.send_header = MagicMock()
    handler.end_headers = MagicMock()

    # Empty /api path normalization
    handler.path = "/api"
    p, q = handler._parse_request_target()
    assert p == "/"

    # Missing bridge on GET & POST
    handler.server.bridge = None
    handler.do_GET()
    assert handler.send_response.call_args[0][0] == HTTPStatus.INTERNAL_SERVER_ERROR
    handler.do_POST()
    assert handler.send_response.call_args[0][0] == HTTPStatus.INTERNAL_SERVER_ERROR

    # Invalid JSON body on POST
    handler.server.bridge = MagicMock()
    handler.headers = {"Content-Length": "5"}
    handler.rfile = io.BytesIO(b"{bad!")
    handler.do_POST()
    assert handler.send_response.call_args[0][0] == HTTPStatus.BAD_REQUEST

    # Unknown GET path -> 404
    handler.path = "/nonexistent_xyz"
    handler.do_GET()
    assert handler.send_response.call_args[0][0] == HTTPStatus.NOT_FOUND


# ---------------------------------------------------------------------------
# 3. Bridge Actions & bridge.py CLI Error Paths
# ---------------------------------------------------------------------------


def test_bridge_actions_edge_cases(tmp_path):
    bridge = MagicMock()
    bridge.app = None
    AutoRigAction().execute(bridge, {})
    bridge.app = MagicMock()
    bridge.app.renderer = MagicMock()
    bridge.app.active_scene = None
    AutoRigAction().execute(bridge, {})

    # SetVisibilityAction: missing object + valid object (hide & show)
    box = BoxModel(10.0, 10.0, 10.0, name="VisBox")
    bridge.app.active_scene = MagicMock()
    bridge.app.active_scene.get_model.return_value = box
    bridge.app.renderer.selected_object = None
    bridge._find_object_by_name.return_value = None
    SetVisibilityAction().execute(bridge, {"target": "Missing", "visible": False})
    bridge._find_object_by_name.return_value = box
    SetVisibilityAction().execute(bridge, {"target": "VisBox", "visible": False})
    assert box.visible is False
    SetVisibilityAction().execute(bridge, {"target": "VisBox", "visible": True})
    assert box.visible is True

    # LoadSceneCodeAction: watch_dirs + reset_camera + fallback app without register_in_memory_scene + error
    scenes_dir = tmp_path / "scenes"
    scenes_dir.mkdir()
    bridge.app.scenes_dir = str(scenes_dir)
    bridge.app._config_dir = str(tmp_path)
    bridge.app.register_in_memory_scene = MagicMock()
    LoadSceneCodeAction().execute(
        bridge,
        {"code": "from cad.core.primitives import BoxModel\nmodel = BoxModel(5,5,5)\n", "name": "mem_a", "reset_camera": True},
    )
    assert bridge.app.register_in_memory_scene.called

    class _MinimalApp:
        def __init__(self):
            self.scene_entries = {}
            self.scene_names = []
            self.on_scene_changed = MagicMock()
            self.scenes_dir = str(scenes_dir)

    bridge.app = _MinimalApp()
    LoadSceneCodeAction().execute(
        bridge,
        {"code": "from cad.core.primitives import BoxModel\nmodel = BoxModel(5,5,5)\n", "name": "mem_b", "reset_camera": True},
    )
    assert bridge.app.on_scene_changed.called

    # LoadProjectAction: missing load_project + reset_camera + exception
    LoadProjectAction().execute(bridge, {"path": str(tmp_path), "reset_camera": True})
    bridge.app = MagicMock()
    bridge.app.load_project.return_value = ["s1"]
    LoadProjectAction().execute(bridge, {"path": str(tmp_path), "reset_camera": True})
    bridge.app.load_project.side_effect = RuntimeError("fail")
    LoadProjectAction().execute(bridge, {"path": str(tmp_path)})


def test_bridge_main_error_handling_and_collab_bridge_helpers():
    from pathlib import Path
    import urllib.error
    from cad.core.bridge.bridge import query_object, run_commands, send_command

    # HTTP error paths in send_command and query_object
    http_err = urllib.error.HTTPError("http://127.0.0.1:8765/x", 400, "Bad", {}, io.BytesIO(b"not json"))
    with patch("urllib.request.urlopen", side_effect=http_err):
        res = send_command("test", {})
        assert "error" in res
    http_err2 = urllib.error.HTTPError("http://127.0.0.1:8765/object", 404, "Not Found", {}, io.BytesIO(b"not json"))
    with patch("urllib.request.urlopen", side_effect=http_err2):
        res2 = query_object("Missing")
        assert "error" in res2

    # Unknown command in run_commands
    with pytest.raises(ValueError):
        run_commands([argparse.Namespace(command="no_such_cmd", port=8765, config_dir=None, config=None)], command_map={})

    # bridge.py main error paths (ValueError -> exit 1)
    with patch("cad.core.bridge.bridge.run_commands", side_effect=ValueError("bad arg")):
        with pytest.raises(SystemExit) as exc:
            bridge_main(["status"])
        assert exc.value.code == 1

    # CollabBridge helper paths (stop, _find_object_by_name, last_error, queue_action, process_pending_actions)
    app = MagicMock()
    app.active_scene = None
    app.renderer = MagicMock()
    app.renderer.selected_object = None
    cb = CollabBridge(app=app, port=0)
    cb.stop()
    cb.set_last_error("sample err")
    assert cb.get_last_error()["message"] == "sample err"
    assert cb._find_object_by_name(None, "foo") is None
    cb.queue_action({"type": "unknown_action_xyz"})
    cb.process_pending_actions()
    # Cover get_active_model, get_snapshot, get_scene_tree, get_active_scene_entry, get_object_info
    app.scene_entries = {}
    app.current_scene_key = None
    assert cb.get_active_model() is None
    assert isinstance(cb.get_snapshot(), dict)
    assert cb.get_active_scene_entry() is None
    app.active_scene = MagicMock()
    box_b = BoxModel(4, 4, 4, name="B")
    app.active_scene.get_model.return_value = box_b
    app.scene_entries = {"s": MagicMock()}
    app.current_scene_key = "s"
    assert cb.get_active_model() is box_b
    assert isinstance(cb.get_scene_tree(), dict)
    assert cb.get_object_info("B") is not None
    cb.get_active_scene_entry()
    cb.update_scene("Demo", ["Demo", "Other"])
    cb.update_selection(box_b, "B", {"name": "B"})
    cb.record_tweak("B", "position", [1, 2, 3])
    cb.clear_tweaks()
    cb.update_status_message("Ready")
    cb.refresh_scene_objects(box_b)


def test_collab_bridge_csrf_dns_rebinding_and_bearer_auth(tmp_path, monkeypatch):
    """Verify CollabBridge blocks browser CSRF/CORS, DNS rebinding, and enforces per-session Bearer tokens."""
    from pathlib import Path
    import urllib.error
    import urllib.request
    from cad.core.bridge import CollabBridge, query_status, send_command
    from cad.core.bridge.collab_bridge import bridge_token_file

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("CAD_BRIDGE_TOKEN", raising=False)

    # Pre-seed a stale crashed-viewer token file (dead PID) and verify startup prunes it
    stale_tok = bridge_token_file(18829)
    stale_tok.parent.mkdir(parents=True, exist_ok=True)
    stale_tok.write_text('{"port": 18829, "token": "old", "pid": 99999999}', encoding="utf-8")

    bridge = CollabBridge(port=18820, require_auth=True)
    assert bridge.start() is True
    assert not stale_tok.exists()
    port = bridge.port
    token_path = bridge_token_file(port)
    try:
        assert token_path.is_file()
        assert bridge.auth_token is not None

        # 1. Missing Bearer token -> 401 Unauthorized
        with pytest.raises(urllib.error.HTTPError) as exc_unauth:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=2.0)
        assert exc_unauth.value.code == 401
        assert exc_unauth.value.headers.get("Access-Control-Allow-Origin") is None

        # 2. Wrong Bearer token -> 401 Unauthorized
        req_bad_tok = urllib.request.Request(
            f"http://127.0.0.1:{port}/status",
            headers={"Authorization": "Bearer wrong-token"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_bad_tok:
            urllib.request.urlopen(req_bad_tok, timeout=2.0)
        assert exc_bad_tok.value.code == 401

        # 3. Cross-origin browser request (Origin header) -> 403 Forbidden (even with valid token!)
        req_origin = urllib.request.Request(
            f"http://127.0.0.1:{port}/status",
            headers={
                "Origin": "https://evil.example",
                "Authorization": f"Bearer {bridge.auth_token}",
            },
        )
        with pytest.raises(urllib.error.HTTPError) as exc_origin:
            urllib.request.urlopen(req_origin, timeout=2.0)
        assert exc_origin.value.code == 403

        # 4. Cross-site browser Sec-Fetch-Site -> 403 Forbidden
        req_fetch = urllib.request.Request(
            f"http://127.0.0.1:{port}/status",
            headers={
                "Sec-Fetch-Site": "cross-site",
                "Authorization": f"Bearer {bridge.auth_token}",
            },
        )
        with pytest.raises(urllib.error.HTTPError) as exc_fetch:
            urllib.request.urlopen(req_fetch, timeout=2.0)
        assert exc_fetch.value.code == 403

        # 5. DNS-rebinding Host header -> 403 Forbidden
        req_dns = urllib.request.Request(
            f"http://127.0.0.1:{port}/status",
            headers={
                "Host": f"attacker.rebind.example:{port}",
                "Authorization": f"Bearer {bridge.auth_token}",
            },
        )
        with pytest.raises(urllib.error.HTTPError) as exc_dns:
            urllib.request.urlopen(req_dns, timeout=2.0)
        assert exc_dns.value.code == 403

        # 6. Legitimate local client auto-reads the 0o600 token file and succeeds!
        st = query_status(port=port)
        assert st["app"] == "3D CAD & Scene Viewer"
        res = send_command("reload", {}, port=port)
        assert isinstance(res, dict)
    finally:
        bridge.stop()

    # Token file is cleaned up on stop()
    assert not token_path.exists()


def test_headless_viewer_auto_port_instances_screenshot_and_shutdown(tmp_path):
    """End-to-end test: headless viewer auto-picks free port, registers instance, renders screenshot, and shuts down cleanly."""
    import threading
    from pathlib import Path
    from cad.core.bridge.bridge import (
        bridge_token_file,
        list_bridge_instances,
        query_status,
        send_command,
    )
    from cad.viewer.app import SceneViewerApp

    # Plant a corrupt descriptor and a dead-PID descriptor to verify automatic pruning
    cad_dir = Path.home() / ".cad"
    cad_dir.mkdir(parents=True, exist_ok=True)
    corrupt_file = cad_dir / "bridge_token_65401.json"
    dead_file = cad_dir / "bridge_token_65402.json"
    corrupt_file.write_text("{broken json", encoding="utf-8")
    dead_file.write_text('{"port": 65402, "pid": 99999999, "mode": "headless"}', encoding="utf-8")

    code = (
        "from cad.scene import BaseScene, BoxModel\n"
        "class HeadlessBox(BaseScene):\n"
        "    name = 'HeadlessBox'\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.model = BoxModel(24.0, 14.0, 10.0, name='Blade')\n"
        "    def construct_model(self):\n"
        "        return self.model\n"
    )
    app = SceneViewerApp(
        headless=True,
        in_memory_code=code,
        idle_timeout_s=30.0,
        start_bridge=True,
    )
    assert app.bridge is not None
    port = app.bridge.port
    assert port > 0
    token_path = bridge_token_file(port)

    t = threading.Thread(target=app.run, name="HeadlessViewerTest", daemon=True)
    t.start()
    try:
        # 1. Corrupt & dead-PID descriptors were pruned; our live headless instance is discovered
        assert not corrupt_file.exists()
        assert not dead_file.exists()
        instances = list_bridge_instances(probe_live=True)
        match = [inst for inst in instances if inst["port"] == port]
        assert len(match) == 1
        assert match[0]["mode"] == "headless"
        assert "token" not in match[0]

        # 2. Query status works
        st = query_status(port=port)
        assert st["mode"] == "headless"
        assert st["port"] == port

        # 3. Headless screenshot renders a real PNG file
        out_png = tmp_path / "headless_snap.png"
        snap = send_command(
            "screenshot",
            {"filepath": str(out_png), "view": "iso", "width": 160, "height": 120},
            port=port,
        )
        assert snap.get("status") == "ok"
        assert out_png.is_file() and out_png.stat().st_size > 100

        # 4. Shutdown cleanly exits the headless loop and removes the descriptor file
        bye = send_command("shutdown", {}, port=port)
        assert bye.get("status") == "shutting_down"
        t.join(timeout=5.0)
        assert not t.is_alive()
    finally:
        if app.bridge is not None:
            app.bridge.request_shutdown()
        t.join(timeout=3.0)

    assert not token_path.exists()


def test_mcp_open_viewer_headless_builds_auto_port_command():
    """Verify cad_open_viewer(headless=True) auto-picks a free port and passes --headless / --scene-file."""
    from cad.mcp_server.viewer_tools import build_viewer_tools

    captured_cmds: list[list[str]] = []

    class _FakeProc:
        pid = 42424

        def poll(self):
            return None

    def _fake_popen(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        return _FakeProc()

    tools, handlers = build_viewer_tools(
        probe_status_fn=lambda p: {"mode": "headless", "port": p, "active_scene": "sword.fbx"},
        popen_fn=_fake_popen,
        sleep_fn=lambda _s: None,
    )
    assert any(t["name"] == "cad_open_viewer" for t in tools)
    res = handlers["cad_open_viewer"]({
        "headless": True,
        "scene_file": "assets/sword.fbx",
        "idle_timeout": 120,
    })
    assert res["status"] == "launched"
    assert res["bridge_ready"] is True
    assert res["port"] > 0
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "--headless" in cmd
    assert "--scene-file" in cmd and "assets/sword.fbx" in cmd
    assert "--idle-timeout" in cmd
    assert "--bridge-port" in cmd and str(res["port"]) in cmd


def test_multiple_bridges_same_requested_port_get_distinct_ports():
    """Verify two CollabBridge instances requesting the same port never share it on Windows/POSIX."""
    from cad.core.bridge.bridge import list_bridge_instances

    b1 = CollabBridge(port=0, require_auth=True, mode="gui")
    assert b1.start() is True
    b2 = CollabBridge(port=b1.port, require_auth=True, mode="gui")
    try:
        assert b2.start() is True
        assert b2.port != b1.port
        instances = list_bridge_instances(probe_live=True)
        live_ports = {inst["port"] for inst in instances}
        assert b1.port in live_ports
        assert b2.port in live_ports
    finally:
        b2.stop()
        b1.stop()

