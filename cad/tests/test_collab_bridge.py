"""Unit and integration tests for CollabBridge HTTP server, requests, actions, auth, and lifecycle."""

from __future__ import annotations

import io
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from cad.core.bridge import CollabBridge, query_status, send_command
from cad.core.bridge.actions.auto_rig import AutoRigAction
from cad.core.bridge.actions.load_project import LoadProjectAction
from cad.core.bridge.actions.load_scene_code import LoadSceneCodeAction
from cad.core.bridge.actions.set_visibility import SetVisibilityAction
from cad.core.bridge.collab_bridge import (
    _is_pid_alive,
    _json_serializable,
    bridge_token_file,
    list_bridge_instances,
    prune_stale_bridge_tokens,
)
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
from cad.core.geometry.object import MeshObject
from cad.core.primitives import BoxModel


def _make_req_ctx(bridge, method="GET", path="/", query=None, data=None):
    return RequestContext(
        bridge=bridge,
        method=method,
        path=path,
        raw_path=path,
        query=query or {},
        data=data or {},
    )


def test_bridge_requests_edge_cases(tmp_path: Path):
    box = BoxModel(20.0, 20.0, 20.0, name="Box")
    bridge = MagicMock()
    bridge.app = MagicMock()
    bridge.app.renderer = MagicMock()
    bridge.app.renderer.scratchpad.active_color_index = 0
    bridge.app.renderer.scratchpad.PALETTE = [("Red", (255, 0, 0, 255))]
    bridge.app.renderer.rig_guides = None
    bridge.get_active_model.return_value = None
    bridge._find_object_by_name.return_value = None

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

    code, _ = GetStrokeColorRequest().handle(_make_req_ctx(bridge, "GET", "/color"))
    assert code == HTTPStatus.OK

    code, _ = PostSectionRequest().handle(_make_req_ctx(bridge, "POST", "/section", data={"clear": True}))
    assert code == HTTPStatus.OK
    code, _ = PostSectionRequest().handle(_make_req_ctx(bridge, "POST", "/section", data={"axis": "X", "offset": 5.0}))
    assert code == HTTPStatus.OK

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


def test_post_screenshot_live_framebuffer_and_error_paths(tmp_path: Path):
    from cad.core.rendering.camera import FlyingCamera

    box = BoxModel(20.0, 20.0, 20.0)
    renderer = MagicMock()
    renderer.get_last_frame_rgba.return_value = np.full((80, 100, 4), 128, dtype=np.uint8)
    renderer.camera = None
    renderer.rig_guides = None

    app = MagicMock()
    app.renderer = renderer
    bridge = MagicMock()
    bridge.app = app
    bridge.get_active_model.return_value = box

    handler = PostScreenshotRequest()

    st, body = handler.handle(RequestContext(bridge=bridge, method="POST", path="/screenshot", raw_path="/screenshot", data={}))
    assert st == HTTPStatus.BAD_REQUEST

    jpg_path = tmp_path / "live.jpg"
    st, body = handler.handle(
        RequestContext(
            bridge=bridge,
            method="POST",
            path="/screenshot",
            raw_path="/screenshot",
            data={"filepath": str(jpg_path), "width": 64, "height": 64, "live": True},
        )
    )
    assert st == HTTPStatus.OK
    assert body["source"] == "live_framebuffer"
    assert jpg_path.exists()

    renderer.get_last_frame_rgba.return_value = None
    renderer.camera = FlyingCamera()
    png_path = tmp_path / "live_cam.png"
    st, body = handler.handle(
        RequestContext(
            bridge=bridge,
            method="POST",
            path="/screenshot",
            raw_path="/screenshot",
            data={"filepath": str(png_path), "width": 64, "height": 64, "live": True},
        )
    )
    assert st == HTTPStatus.OK
    assert body["source"] == "live_camera_render"

    with patch("cad.core.rendering.image_renderer.render_scene_to_file", side_effect=RuntimeError("render fail")):
        st, body = handler.handle(
            RequestContext(
                bridge=bridge,
                method="POST",
                path="/screenshot",
                raw_path="/screenshot",
                data={"filepath": str(png_path), "view": "front", "width": 64, "height": 64},
            )
        )
        assert st == HTTPStatus.INTERNAL_SERVER_ERROR


def test_bridge_request_handler_edge_cases():
    handler = _BridgeRequestHandler.__new__(_BridgeRequestHandler)
    handler.server = MagicMock()
    handler.headers = {"Content-Length": "0"}
    handler.rfile = io.BytesIO(b"")
    handler.wfile = io.BytesIO()
    handler.send_response = MagicMock()
    handler.send_header = MagicMock()
    handler.end_headers = MagicMock()

    handler.path = "/api"
    p, _ = handler._parse_request_target()
    assert p == "/"

    handler.server.bridge = None
    handler.do_GET()
    assert handler.send_response.call_args[0][0] == HTTPStatus.INTERNAL_SERVER_ERROR
    handler.do_POST()
    assert handler.send_response.call_args[0][0] == HTTPStatus.INTERNAL_SERVER_ERROR

    handler.server.bridge = MagicMock()
    handler.headers = {"Content-Length": "5"}
    handler.rfile = io.BytesIO(b"{bad!")
    handler.do_POST()
    assert handler.send_response.call_args[0][0] == HTTPStatus.BAD_REQUEST

    handler.path = "/nonexistent_xyz"
    handler.do_GET()
    assert handler.send_response.call_args[0][0] == HTTPStatus.NOT_FOUND


def test_bridge_actions_edge_cases(tmp_path: Path):
    bridge = MagicMock()
    bridge.app = None
    AutoRigAction().execute(bridge, {})
    bridge.app = MagicMock()
    bridge.app.renderer = MagicMock()
    bridge.app.active_scene = None
    AutoRigAction().execute(bridge, {})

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

    LoadProjectAction().execute(bridge, {"path": str(tmp_path), "reset_camera": True})
    bridge.app = MagicMock()
    bridge.app.load_project.return_value = ["s1"]
    LoadProjectAction().execute(bridge, {"path": str(tmp_path), "reset_camera": True})
    bridge.app.load_project.side_effect = RuntimeError("fail")
    LoadProjectAction().execute(bridge, {"path": str(tmp_path)})


def test_collab_bridge_helpers_token_pruning_discovery_and_serialization(tmp_path: Path):
    assert _is_pid_alive(0) is False
    assert _is_pid_alive(-5) is False
    assert _is_pid_alive(os.getpid()) is True

    with patch.object(sys, "platform", "linux"):
        with patch("os.kill", return_value=None):
            assert _is_pid_alive(12345) is True
        with patch("os.kill", side_effect=ProcessLookupError()):
            assert _is_pid_alive(12345) is False
        with patch("os.kill", side_effect=PermissionError()):
            assert _is_pid_alive(12345) is True
        with patch("os.kill", side_effect=OSError()):
            assert _is_pid_alive(12345) is False

    assert prune_stale_bridge_tokens(tmp_path / "missing_dir") == 0
    assert list_bridge_instances(tmp_path / "missing_dir") == []

    (tmp_path / "bridge_token_9901.json").write_text("{corrupt", encoding="utf-8")
    (tmp_path / "bridge_token_9902.json").write_text(json.dumps({"port": 9902, "pid": 99999999}), encoding="utf-8")
    (tmp_path / "bridge_token_9903.json").write_text(
        json.dumps({"port": 9903, "pid": os.getpid(), "mode": "gui", "token": "tok123"}),
        encoding="utf-8",
    )

    with patch("cad.core.bridge.collab_bridge._is_pid_alive", side_effect=lambda p: p == os.getpid()):
        items = list_bridge_instances(tmp_path, probe_live=False)
        assert len(items) == 1
        assert items[0]["port"] == 9903
        assert "token" not in items[0]

    fake_resp = MagicMock()
    fake_resp.read.return_value = json.dumps({
        "mode": "gui",
        "workspace": "ws",
        "active_scene": "BoxScene",
        "selected_object": {"name": "Box"},
        "available_scenes": ["BoxScene"],
        "uptime_seconds": 1.2,
    }).encode("utf-8")
    fake_resp.__enter__.return_value = fake_resp
    with patch("urllib.request.urlopen", return_value=fake_resp):
        items_live = list_bridge_instances(tmp_path, probe_live=True)
        assert len(items_live) == 1 and items_live[0]["selected_object"] == "Box"

    with patch("urllib.request.urlopen", side_effect=OSError("unreachable")):
        items_dead = list_bridge_instances(tmp_path, probe_live=True)
        assert items_dead == []

    assert _json_serializable(np.array([1, 2])) == [1, 2]
    assert _json_serializable((1, {"a": object()}))[0] == 1

    # CollabBridge state, start/stop lifecycle, get_object_info fallbacks, and snapshot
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

    bridge = CollabBridge(app=None, port=0, require_auth=True)
    with patch("cad.core.bridge.collab_bridge.bridge_token_file", return_value=tmp_path / "tok.json"):
        assert bridge.start() is True
        assert bridge._is_running is True
        bridge.stop()
        assert bridge._is_running is False

    assert bridge.get_object_info("") is None
    with bridge._lock:
        bridge._state["scene_objects"] = [{"name": "CachedBox", "type": "BoxModel"}]
    assert bridge.get_object_info("cachedbox")["name"] == "CachedBox"
    assert bridge.get_object_info("missing") is None

    empty_obj = MeshObject("EmptyObj")
    bridge2 = CollabBridge(app=SimpleNamespace(active_scene=SimpleNamespace(get_model=lambda: empty_obj)))
    info = bridge2.get_object_info("EmptyObj")
    assert info is not None and info["name"] == "EmptyObj"

    bad_bbox = SimpleNamespace(name="BadBBox", bounding_box=None)
    no_geom = SimpleNamespace(name="NoGeom")
    for obj_case, obj_name in ((bad_bbox, "BadBBox"), (no_geom, "NoGeom")):
        b_tmp = CollabBridge(app=SimpleNamespace(active_scene=SimpleNamespace(get_model=lambda o=obj_case: o)))
        res_i = b_tmp.get_object_info(obj_name)
        assert res_i is not None and res_i["name"] == obj_name

    meas = SimpleNamespace(
        point1=np.array([0.0, 0.0, 0.0]),
        point2=np.array([10.0, 0.0, 0.0]),
        distance_mm=10.0,
        dx=10.0,
        dy=0.0,
        dz=0.0,
        delta=np.array([10.0, 0.0, 0.0]),
        label="10mm",
    )
    fake_rend = SimpleNamespace(
        measure_tool=SimpleNamespace(measurements=[meas]),
        selected_object=None,
        camera=None,
    )
    fake_asm = SimpleNamespace(to_dict=lambda: {"parts": []})
    app_state = SimpleNamespace(
        renderer=fake_rend,
        active_scene=SimpleNamespace(get_model=lambda: BoxModel(10, 10, 10)),
        _last_valid_model=fake_asm,
    )
    b3 = CollabBridge(app=app_state)
    st = b3.get_snapshot()
    assert "assembly" in st and "measurements" in st


def test_collab_bridge_csrf_dns_rebinding_and_bearer_auth(tmp_path: Path, monkeypatch):
    """Verify CollabBridge blocks browser CSRF/CORS, DNS rebinding, and enforces per-session Bearer tokens."""
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("CAD_BRIDGE_TOKEN", raising=False)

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

        with pytest.raises(urllib.error.HTTPError) as exc_unauth:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=2.0)
        assert exc_unauth.value.code == 401
        assert exc_unauth.value.headers.get("Access-Control-Allow-Origin") is None

        req_bad_tok = urllib.request.Request(
            f"http://127.0.0.1:{port}/status",
            headers={"Authorization": "Bearer wrong-token"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_bad_tok:
            urllib.request.urlopen(req_bad_tok, timeout=2.0)
        assert exc_bad_tok.value.code == 401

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

        st = query_status(port=port)
        assert st["app"] == "3D CAD & Scene Viewer"
        res = send_command("reload", {}, port=port)
        assert isinstance(res, dict)
    finally:
        bridge.stop()

    assert not token_path.exists()


def test_headless_viewer_auto_port_instances_screenshot_and_shutdown(tmp_path: Path):
    """End-to-end test: headless viewer auto-picks free port, registers instance, renders screenshot, and shuts down cleanly."""
    from cad.viewer.app import SceneViewerApp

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
        assert not corrupt_file.exists()
        assert not dead_file.exists()
        instances = list_bridge_instances(probe_live=True)
        match = [inst for inst in instances if inst["port"] == port]
        assert len(match) == 1
        assert match[0]["mode"] == "headless"
        assert "token" not in match[0]

        st = query_status(port=port)
        assert st["mode"] == "headless"
        assert st["port"] == port

        out_png = tmp_path / "headless_snap.png"
        snap = send_command(
            "screenshot",
            {"filepath": str(out_png), "view": "iso", "width": 160, "height": 120},
            port=port,
        )
        assert snap.get("status") == "ok"
        assert out_png.is_file() and out_png.stat().st_size > 100

        bye = send_command("shutdown", {}, port=port)
        assert bye.get("status") == "shutting_down"
        t.join(timeout=5.0)
        assert not t.is_alive()
    finally:
        if app.bridge is not None:
            app.bridge.request_shutdown()
        t.join(timeout=3.0)

    assert not token_path.exists()


def test_multiple_bridges_same_requested_port_get_distinct_ports():
    """Verify two CollabBridge instances requesting the same port never share it on Windows/POSIX."""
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


def test_sdf_bridge_requests_and_action(tmp_path: Path):
    from cad.core.analysis.sdf_inspection import SDFDisplayMode
    from cad.core.bridge.actions.set_sdf_inspection import SetSDFInspectionAction
    from cad.core.bridge.requests.get_sdf import GetSDFRequest
    from cad.core.bridge.requests.post_sdf_config import PostSDFConfigRequest
    from cad.core.bridge.requests.post_sdf_extrema import PostSDFExtremaRequest
    from cad.core.bridge.requests.post_sdf_flows import PostSDFFlowsRequest
    from cad.core.bridge.requests.post_sdf_probe import PostSDFProbeRequest
    from cad.core.bridge.requests.post_sdf_screenshot import PostSDFScreenshotRequest
    from cad.core.rendering.gl_preview import HAS_OPENGL
    from cad.core.rendering.preview import PreviewRenderer

    box = BoxModel(20.0, 20.0, 20.0, origin_mode="center", name="SDFBox")
    rend = PreviewRenderer(width=200, height=150, use_opengl=False)
    app = SimpleNamespace(renderer=rend, active_scene=SimpleNamespace(get_model=lambda: box))
    bridge = CollabBridge(app=app, port=0)

    # 1. GET /sdf & /sdf/stats
    code, body = GetSDFRequest().handle(_make_req_ctx(bridge, "GET", "/sdf", query={"resolution": ["14"]}))
    assert code == HTTPStatus.OK and body["stats"]["target"] == "SDFBox" and body["config"] is not None

    code_nf, _ = GetSDFRequest().handle(_make_req_ctx(bridge, "GET", "/sdf/stats", query={"target": ["Missing"]}))
    assert code_nf == HTTPStatus.NOT_FOUND

    empty_bridge = CollabBridge(app=None, port=0)
    assert GetSDFRequest().handle(_make_req_ctx(empty_bridge, "GET", "/sdf"))[0] == HTTPStatus.OK
    assert GetSDFRequest().handle(_make_req_ctx(empty_bridge, "GET", "/sdf/stats"))[0] == HTTPStatus.NOT_FOUND

    # 2. POST /sdf/probe
    code, body = PostSDFProbeRequest().handle(
        _make_req_ctx(bridge, "POST", "/sdf/probe", data={"points": [[0, 0, 0], [15, 0, 0]], "target": "SDFBox", "resolution": 14})
    )
    assert code == HTTPStatus.OK and body["count"] == 2
    assert PostSDFProbeRequest().handle(_make_req_ctx(bridge, "POST", "/sdf/probe", data={}))[0] == HTTPStatus.BAD_REQUEST
    assert PostSDFProbeRequest().handle(_make_req_ctx(bridge, "POST", "/sdf/probe", data={"point": [0, 0, 0], "target": "Nope"}))[0] == HTTPStatus.NOT_FOUND
    assert PostSDFProbeRequest().handle(_make_req_ctx(empty_bridge, "POST", "/sdf/probe", data={"point": [0, 0, 0]}))[0] == HTTPStatus.NOT_FOUND

    # 3. POST /sdf/flows
    code, body = PostSDFFlowsRequest().handle(
        _make_req_ctx(bridge, "POST", "/sdf/flows", data={"seeds": [[4, 0, 0]], "direction": "descent", "resolution": 14, "max_steps": 12})
    )
    assert code == HTTPStatus.OK and body["count"] == 1
    assert PostSDFFlowsRequest().handle(_make_req_ctx(bridge, "POST", "/sdf/flows", data={"direction": "bad"}))[0] == HTTPStatus.BAD_REQUEST
    assert PostSDFFlowsRequest().handle(_make_req_ctx(bridge, "POST", "/sdf/flows", data={"target": "Nope"}))[0] == HTTPStatus.NOT_FOUND
    assert PostSDFFlowsRequest().handle(_make_req_ctx(empty_bridge, "POST", "/sdf/flows", data={}))[0] == HTTPStatus.NOT_FOUND

    # 4. POST /sdf/extrema, /sdf/minima, /sdf/maxima
    for pth in ("/sdf/extrema", "/sdf/minima", "/sdf/maxima"):
        c_e, b_e = PostSDFExtremaRequest().handle(_make_req_ctx(bridge, "POST", pth, data={"resolution": 14, "stride": 2.0}))
        assert c_e == HTTPStatus.OK and "global_min" in b_e
    assert PostSDFExtremaRequest().handle(_make_req_ctx(bridge, "POST", "/sdf/extrema", data={"kind": "bad"}))[0] == HTTPStatus.BAD_REQUEST
    assert PostSDFExtremaRequest().handle(_make_req_ctx(bridge, "POST", "/sdf/extrema", data={"target": "Nope"}))[0] == HTTPStatus.NOT_FOUND
    assert PostSDFExtremaRequest().handle(_make_req_ctx(empty_bridge, "POST", "/sdf/extrema", data={}))[0] == HTTPStatus.NOT_FOUND

    # 5. POST /sdf/config + SetSDFInspectionAction
    code, body = PostSDFConfigRequest().handle(
        _make_req_ctx(
            bridge,
            "POST",
            "/sdf/config",
            data={
                "enabled": True,
                "mode": "streamlines",
                "resolution": 32,
                "min_val": -8.0,
                "max_val": 4.0,
                "opacity": 0.6,
                "opaque_threshold_enabled": True,
                "opaque_threshold": -2.0,
                "iso_levels": 6,
                "point_size": 5.0,
                "hessian_point_size": 9.0,
                "streamline_stride": 2.0,
                "slice_with_live_slicer": False,
                "hide_original_mesh": True,
                "show_hessian_minima": True,
            },
        )
    )
    assert code == HTTPStatus.OK
    bridge.process_pending_actions()
    cfg = rend.get_sdf_inspection_config()
    assert cfg.enabled is True and cfg.mode == SDFDisplayMode.STREAMLINES and cfg.resolution == 32
    assert cfg.show_hessian_minima is True and cfg.hide_original_mesh is True

    # Invalid mode -> 400; action with no renderer is safe no-op
    assert PostSDFConfigRequest().handle(_make_req_ctx(bridge, "POST", "/sdf/config", data={"mode": "invalid"}))[0] == HTTPStatus.BAD_REQUEST
    SetSDFInspectionAction().execute(empty_bridge, {"enabled": True})

    # 6. POST /sdf/screenshot
    assert PostSDFScreenshotRequest().handle(_make_req_ctx(empty_bridge, "POST", "/sdf/screenshot", data={"filepath": "x.png"}))[0] == HTTPStatus.NOT_FOUND
    assert PostSDFScreenshotRequest().handle(_make_req_ctx(bridge, "POST", "/sdf/screenshot", data={}))[0] == HTTPStatus.BAD_REQUEST
    assert PostSDFScreenshotRequest().handle(_make_req_ctx(bridge, "POST", "/sdf/screenshot", data={"filepath": "x.png", "target": "Nope"}))[0] == HTTPStatus.NOT_FOUND
    assert PostSDFScreenshotRequest().handle(_make_req_ctx(bridge, "POST", "/sdf/screenshot", data={"filepath": "x.png", "mode": "bad_mode"}))[0] == HTTPStatus.BAD_REQUEST

    if HAS_OPENGL:
        out_png = tmp_path / "bridge_sdf.png"
        code_s, body_s = PostSDFScreenshotRequest().handle(
            _make_req_ctx(
                bridge,
                "POST",
                "/sdf/screenshot",
                data={
                    "filepath": str(out_png),
                    "target": "SDFBox",
                    "mode": "2d_slice",
                    "resolution": 14,
                    "min_val": -10.0,
                    "max_val": 5.0,
                    "opacity": 0.6,
                    "opaque_threshold_enabled": True,
                    "opaque_threshold": -2.0,
                    "iso_levels": 4,
                    "point_size": 3.0,
                    "hessian_point_size": 8.0,
                    "streamline_stride": 2.0,
                    "slice_with_live_slicer": True,
                    "slice_axis": "-X",
                    "slice_offset": 0.0,
                    "slice_flip": True,
                    "show_hessian_minima": True,
                    "hide_original_mesh": False,
                    "width": 128,
                    "height": 96,
                    "view": "iso",
                },
            )
        )
        assert code_s == HTTPStatus.OK and out_png.is_file()

        # Also exercise renderer clip_plane fallback, Y/vector axis parsing, and error handling
        from cad.core.bridge.requests.post_sdf_screenshot import _parse_axis_normal

        assert _parse_axis_normal("Y").tolist() == [0.0, 1.0, 0.0]
        assert _parse_axis_normal([1.0, 0.0, 0.0]).tolist() == [1.0, 0.0, 0.0]
        assert _parse_axis_normal([0.0, 0.0, 0.0]).tolist() == [0.0, 0.0, 1.0]

        out_png2 = tmp_path / "bridge_sdf_live_clip.png"
        code_s2, _ = PostSDFScreenshotRequest().handle(
            _make_req_ctx(
                bridge,
                "POST",
                "/sdf/screenshot",
                data={"filepath": str(out_png2), "resolution": 12, "width": 64, "height": 64},
            )
        )
        assert code_s2 == HTTPStatus.OK and out_png2.is_file()

        with patch("cad.core.bridge.requests.post_sdf_screenshot.render_sdf_screenshot_to_file", side_effect=RuntimeError("boom")):
            code_err, _ = PostSDFScreenshotRequest().handle(
                _make_req_ctx(bridge, "POST", "/sdf/screenshot", data={"filepath": str(out_png2)})
            )
            assert code_err == HTTPStatus.INTERNAL_SERVER_ERROR
