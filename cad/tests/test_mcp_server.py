"""Unit tests for the AI-Toolkit CAD MCP stdio server."""

from __future__ import annotations

import io
import json
from typing import Any, Dict, List

from cad.check.commands import get_command_map as get_check_command_map
from cad.core.bridge.commands import get_command_map
from cad.mcp_server import SERVER_NAME, CadMCPServer
from cad.save.commands import get_command_map as get_save_command_map
from cad.version import __version__


def test_initialize_ping_and_notification() -> None:
    server = CadMCPServer()

    # Notification has no id -> no response
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    init_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26"},
        }
    )
    assert init_resp is not None
    assert init_resp["id"] == 1
    result = init_resp["result"]
    assert result["protocolVersion"] == "2025-03-26"
    assert result["serverInfo"] == {"name": SERVER_NAME, "version": __version__}
    assert "tools" in result["capabilities"]
    assert "resources" in result["capabilities"]

    ping_resp = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}


def test_tools_list_exposes_all_bridge_commands_and_flags() -> None:
    server = CadMCPServer()

    list_resp = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert list_resp is not None
    tools_by_name = {t["name"]: t for t in list_resp["result"]["tools"]}

    # Every unique command from get_command_map() must be exposed
    command_map = get_command_map()
    unique_names = {cmd.name for cmd in command_map.values()}
    for cmd_name in unique_names:
        expected_tool = f"cad_bridge_{cmd_name.replace('-', '_')}"
        assert expected_tool in tools_by_name, f"Missing MCP tool for bridge command '{cmd_name}'"

    # Static companion tools must also be present
    assert {
        "cad_bridge_cli",
        "cad_open_viewer",
        "cad_list_skills",
        "cad_project_init",
        "cad_project_pack",
        "cad_project_unpack",
        "cad_trust_list",
        "cad_trust_add",
        "cad_trust_remove",
    }.issubset(tools_by_name)

    # Every unique headless check command from cad.check.commands.get_command_map() must be exposed
    check_map = get_check_command_map()
    for check_cmd_name in {cmd.name for cmd in check_map.values()}:
        expected_tool = f"cad_check_{check_cmd_name.replace('-', '_')}"
        assert expected_tool in tools_by_name, f"Missing MCP tool for check command '{check_cmd_name}'"

    validate_props = tools_by_name["cad_check_validate"]["inputSchema"]["properties"]
    assert validate_props["target"]["type"] == "string"
    assert validate_props["code"]["type"] == "string"
    assert validate_props["cavities"]["type"] == "boolean"
    assert validate_props["cavity_algorithm"]["type"] == "string"

    # Every unique headless save command from cad.save.commands.get_command_map() must be exposed
    save_map = get_save_command_map()
    for save_cmd_name in {cmd.name for cmd in save_map.values()}:
        expected_tool = f"cad_save_{save_cmd_name.replace('-', '_')}"
        assert expected_tool in tools_by_name, f"Missing MCP tool for save command '{save_cmd_name}'"

    export_props = tools_by_name["cad_save_export"]["inputSchema"]["properties"]
    assert export_props["export_path"]["type"] == "string"
    assert export_props["in_memory"]["type"] == "boolean"
    assert export_props["code"]["type"] == "string"

    preview_props = tools_by_name["cad_save_preview"]["inputSchema"]["properties"]
    assert preview_props["image_path"]["type"] == "string"
    assert preview_props["views"]["type"] == "string"
    assert preview_props["xray_bones"]["type"] == "boolean"

    # Verify command-specific CLI flags are exposed in JSON schema
    screenshot_props = tools_by_name["cad_bridge_screenshot"]["inputSchema"]["properties"]
    assert screenshot_props["live"]["type"] == "boolean"
    assert screenshot_props["xray_bones"]["type"] == "boolean"
    assert screenshot_props["views"]["type"] == "string"
    assert screenshot_props["width"]["type"] == "integer"
    assert screenshot_props["port"]["type"] == "integer"


def test_bridge_tool_dispatches_through_run_commands() -> None:
    captured_parsed: List[Any] = []

    def _fake_run_commands(parsed_commands: Any, **_kwargs: Any) -> List[Any]:
        captured_parsed.extend(parsed_commands)
        print("snapshot saved")
        return [{"ok": True, "count": len(parsed_commands)}]

    server = CadMCPServer(run_commands_fn=_fake_run_commands)

    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "cad_bridge_screenshot",
                "arguments": {
                    "target": "out.png",
                    "live": True,
                    "width": 1280,
                    "port": 9001,
                },
            },
        }
    )
    assert resp is not None
    assert resp["result"]["isError"] is False
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["result"] == {"ok": True, "count": 1}
    assert "snapshot saved" in payload["stdout"]

    assert len(captured_parsed) == 1
    ns = captured_parsed[0]
    assert ns.command == "screenshot"
    assert ns.target == "out.png"
    assert ns.live is True
    assert ns.width == 1280
    assert ns.port == 9001


def test_bridge_cli_supports_then_chaining_via_run_commands() -> None:
    captured_parsed: List[Any] = []

    def _fake_run_commands(parsed_commands: Any, **_kwargs: Any) -> List[Any]:
        captured_parsed.extend(parsed_commands)
        return [{"step": i} for i in range(len(parsed_commands))]

    server = CadMCPServer(run_commands_fn=_fake_run_commands)
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "cad_bridge_cli",
                "arguments": {"args": ["select", "Box", "--then", "translate", "10,0,0"]},
            },
        }
    )
    assert resp is not None
    assert resp["result"]["isError"] is False
    assert [ns.command for ns in captured_parsed] == ["select", "translate"]
    assert captured_parsed[0].target == "Box"
    assert captured_parsed[1].target == "10,0,0"


def test_bridge_command_system_exit_returns_tool_error() -> None:
    server = CadMCPServer()
    # `select` calls sys.exit(1) when target is missing
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "cad_bridge_select", "arguments": {}},
        }
    )
    assert resp is not None
    assert resp["result"]["isError"] is True
    assert "Error:" in resp["result"]["content"][0]["text"]


def test_list_skills_and_resources_read() -> None:
    server = CadMCPServer()

    call_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "cad_list_skills", "arguments": {}},
        }
    )
    assert call_resp is not None
    assert call_resp["result"]["isError"] is False
    payload = json.loads(call_resp["result"]["content"][0]["text"])
    skill_names = {s["name"] for s in payload["skills"]}
    assert "cad-tool" in skill_names
    assert "cad-rigging" in skill_names

    res_list = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "resources/list"})
    assert res_list is not None
    uris = {r["uri"] for r in res_list["result"]["resources"]}
    assert "skill://cad-tool" in uris

    read_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "resources/read",
            "params": {"uri": "skill://cad-tool"},
        }
    )
    assert read_resp is not None
    contents = read_resp["result"]["contents"]
    assert len(contents) == 1
    assert contents[0]["uri"] == "skill://cad-tool"
    assert contents[0]["mimeType"] == "text/markdown"
    assert "cad-tool" in contents[0]["text"]


def test_custom_handler_and_error_handling() -> None:
    def _echo_handler(args: Dict[str, Any]) -> Dict[str, Any]:
        if args.get("boom"):
            raise RuntimeError("kaboom")
        return {"echo": args}

    server = CadMCPServer(
        tools=[{"name": "echo", "description": "Echo", "inputSchema": {"type": "object"}}],
        handlers={"echo": _echo_handler},
    )

    ok_resp = server.handle_message(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "echo", "arguments": {"x": 1}}}
    )
    assert ok_resp is not None
    assert ok_resp["result"]["isError"] is False
    assert json.loads(ok_resp["result"]["content"][0]["text"]) == {"echo": {"x": 1}}

    err_resp = server.handle_message(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "echo", "arguments": {"boom": True}}}
    )
    assert err_resp is not None
    assert err_resp["result"]["isError"] is True
    assert "kaboom" in err_resp["result"]["content"][0]["text"]

    unknown_tool = server.handle_message(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "nope", "arguments": {}}}
    )
    assert unknown_tool is not None
    assert unknown_tool["error"]["code"] == -32602

    unknown_method = server.handle_message({"jsonrpc": "2.0", "id": 4, "method": "foo/bar"})
    assert unknown_method is not None
    assert unknown_method["error"]["code"] == -32601


def test_serve_stdio_loop() -> None:
    server = CadMCPServer()
    stdin = io.StringIO(
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                "not-valid-json",
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "resources/list"}),
            ]
        )
        + "\n"
    )
    stdout = io.StringIO()
    server.serve(stdin=stdin, stdout=stdout)

    lines = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    assert len(lines) == 3
    assert lines[0] == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert lines[1]["error"]["code"] == -32700
    assert lines[2]["id"] == 2
    assert any(r["uri"] == "skill://cad-tool" for r in lines[2]["result"]["resources"])


def test_save_export_and_preview_end_to_end_via_mcp(tmp_path) -> None:
    server = CadMCPServer()
    code = "from cad.scene import BoxModel; model = BoxModel(20, 15, 10, name='McpBox')"

    # 1. Headless STL export via cad_save_export
    out_stl = tmp_path / "mcp_box.stl"
    export_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "cad_save_export",
                "arguments": {"code": code, "export_path": str(out_stl)},
            },
        }
    )
    assert export_resp is not None
    assert export_resp["result"]["isError"] is False
    export_data = json.loads(export_resp["result"]["content"][0]["text"])
    assert export_data["status"] == "success"
    assert export_data["model"] == "McpBox"
    assert out_stl.is_file()

    # 2. Headless PNG preview render via cad_save_preview
    out_png = tmp_path / "mcp_box.png"
    preview_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "cad_save_preview",
                "arguments": {
                    "code": code,
                    "image_path": str(out_png),
                    "width": 160,
                    "height": 120,
                    "supersample": 1,
                },
            },
        }
    )
    assert preview_resp is not None
    assert preview_resp["result"]["isError"] is False
    preview_data = json.loads(preview_resp["result"]["content"][0]["text"])
    assert preview_data["status"] == "success"
    assert out_png.is_file()


def test_save_cli_parser_collects_command_arguments_without_conflicts() -> None:
    from cad.check.cli_parser import collect_command_arguments as collect_check_args
    from cad.save.cli_parser import collect_command_arguments

    registrar = collect_command_arguments(get_save_command_map(), strict=True)
    assert not registrar.has_conflicts

    check_registrar = collect_check_args(get_check_command_map(), strict=True)
    assert not check_registrar.has_conflicts


def test_check_validate_and_capabilities_via_mcp() -> None:
    server = CadMCPServer()
    code = "from cad.scene import BoxModel; model = BoxModel(20, 20, 20, name='CheckBox')"

    val_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "cad_check_validate",
                "arguments": {"code": code, "details": True},
            },
        }
    )
    assert val_resp is not None
    assert val_resp["result"]["isError"] is False
    val_data = json.loads(val_resp["result"]["content"][0]["text"])
    assert val_data["passed"] == 1
    assert val_data["failed"] == 0

    cap_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "cad_check_capabilities", "arguments": {}},
        }
    )
    assert cap_resp is not None
    assert cap_resp["result"]["isError"] is False


def test_open_viewer_already_running_and_launch() -> None:
    from cad.mcp_server.viewer_tools import build_viewer_tools

    # 1. Already running -> reuses existing viewer without spawning
    spawned: list[list[str]] = []

    class _FakeProc:
        pid = 43210

        def poll(self):
            return None

    def _fake_popen(cmd, **_kwargs):
        spawned.append(cmd)
        return _FakeProc()

    _, handlers_running = build_viewer_tools(
        probe_status_fn=lambda port: {"scene": "Demo", "port": port},
        popen_fn=_fake_popen,
        sleep_fn=lambda _: None,
    )
    res_running = handlers_running["cad_open_viewer"]({"port": 8765})
    assert res_running["status"] == "already_running"
    assert res_running["port"] == 8765
    assert spawned == []

    # 2. Not running -> launches detached cad.view and waits until bridge responds
    probe_calls = {"n": 0}

    def _probe_becomes_ready(port: int):
        probe_calls["n"] += 1
        if probe_calls["n"] == 1:
            raise ConnectionRefusedError("not yet")
        return {"scene": "MyScene", "port": port}

    _, handlers_launch = build_viewer_tools(
        probe_status_fn=_probe_becomes_ready,
        popen_fn=_fake_popen,
        sleep_fn=lambda _: None,
    )
    res_launch = handlers_launch["cad_open_viewer"](
        {"scene": "my_scene.py", "port": 8799, "render_backend": "cpu"}
    )
    assert res_launch["status"] == "launched"
    assert res_launch["pid"] == 43210
    assert res_launch["bridge_ready"] is True
    assert len(spawned) == 1
    assert "--bridge-port" in spawned[0] and "8799" in spawned[0]
    assert "--scene" in spawned[0] and "my_scene.py" in spawned[0]
    assert "--cpu" in spawned[0]


def test_project_and_trust_mcp_tools(tmp_path, monkeypatch) -> None:
    from pathlib import Path

    reg_path = tmp_path / "trusted_projects.json"
    server = CadMCPServer(trust_registry_path=reg_path)

    def _call(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        assert resp is not None
        result = resp["result"]
        assert result.get("isError") is not True, f"Tool {name} failed: {result}"
        return json.loads(result["content"][0]["text"])

    # 1. Init a new trusted project
    proj_dir = tmp_path / "demo_proj"
    init_res = _call("cad_project_init", {"directory": str(proj_dir), "name": "DemoProj"})
    assert init_res["status"] == "ok"
    assert init_res["trusted"] is True
    assert (proj_dir / "cad_project.json").exists()
    assert (proj_dir / "scenes" / "main.py").exists()

    # 2. List trusted projects
    list_res = _call("cad_trust_list", {})
    assert list_res["count"] == 1
    assert str(proj_dir.resolve()) in list_res["trusted_projects"]

    # 3. Remove and re-add trust
    rm_res = _call("cad_trust_remove", {"directory": str(proj_dir)})
    assert rm_res["removed"] is True
    assert _call("cad_trust_list", {})["count"] == 0

    add_res = _call("cad_trust_add", {"directory": str(proj_dir)})
    assert add_res["trusted_dir"] == str(proj_dir.resolve())
    assert _call("cad_trust_list", {})["count"] == 1

    # 4. Pack into .cadpkg, inspect without executing code, and unpack into a clean folder
    pkg_path = tmp_path / "demo_proj.cadpkg"
    pack_res = _call(
        "cad_project_pack",
        {"directory": str(proj_dir), "output": str(pkg_path), "include_cache": False},
    )
    assert pack_res["status"] == "ok"
    assert Path(pack_res["package_path"]).exists()

    inspect_res = _call("cad_project_inspect", {"package": str(pkg_path)})
    assert inspect_res["status"] == "ok"
    assert inspect_res["risk_level"] == "clean"
    assert inspect_res["summary"]["scenes"]["count"] == 1
    assert inspect_res["findings"] == []

    # `cad_project_init_ignore` errors when .cadignore already exists, succeeds when missing
    dup_ignore_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": "cad_project_init_ignore", "arguments": {"directory": str(proj_dir)}},
        }
    )
    assert dup_ignore_resp is not None
    assert dup_ignore_resp["result"].get("isError") is True
    (proj_dir / ".cadignore").unlink()
    ign_res = _call("cad_project_init_ignore", {"directory": str(proj_dir)})
    assert ign_res["status"] == "ok"
    assert (proj_dir / ".cadignore").is_file()

    unpacked_dir = tmp_path / "unpacked_proj"
    unpack_res = _call(
        "cad_project_unpack",
        {"package": str(pkg_path), "directory": str(unpacked_dir), "trust": True},
    )
    assert unpack_res["status"] == "ok"
    assert unpack_res["trusted"] is True
    assert (unpacked_dir / "scenes" / "main.py").exists()
    assert _call("cad_trust_list", {})["count"] == 2

    # 5. Guardrail: refusing home directory returns isError=True
    err_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "cad_trust_add", "arguments": {"directory": str(Path.home())}},
        }
    )
    assert err_resp is not None
    assert err_resp["result"].get("isError") is True

    # 6. Ed25519 keygen, signed pack, key_add, verified inspect, key_list, key_remove via MCP
    keyring = tmp_path / "mcp_trusted_keys.json"
    monkeypatch.setenv("CAD_TRUSTED_KEYS_PATH", str(keyring))

    kg_res = _call("cad_trust_keygen", {"prefix": str(tmp_path / "mcp_author"), "name": "MCP Studio"})
    assert kg_res["status"] == "ok"
    assert Path(kg_res["private_key_path"]).is_file()
    assert Path(kg_res["public_key_path"]).is_file()

    signed_pkg = tmp_path / "mcp_signed.cadpkg"
    sp_res = _call(
        "cad_project_pack",
        {"directory": str(proj_dir), "output": str(signed_pkg), "sign_key": kg_res["private_key_path"]},
    )
    assert sp_res["integrity_status"] == "verified"
    assert sp_res["signature_status"] == "signed_unverified"

    ka_res = _call("cad_trust_key_add", {"name": "MCP Studio", "public_key": kg_res["public_key_path"]})
    assert ka_res["status"] == "ok"
    assert ka_res["key"]["key_id"] == kg_res["key_id"]

    insp_signed = _call("cad_project_inspect", {"package": str(signed_pkg)})
    assert insp_signed["signature_status"] == "verified"
    assert insp_signed["signature_signer"] == "MCP Studio"

    kl_res = _call("cad_trust_key_list", {})
    assert kl_res["count"] == 1
    kr_res = _call("cad_trust_key_remove", {"target": "MCP Studio"})
    assert kr_res["removed"] is True
    assert _call("cad_trust_key_list", {})["count"] == 0

    # 7. Simplified `cad_trust_new_signature` (auto-trusts) + `cad_project_pack(sign=True)`
    default_key = tmp_path / "home_cad" / ".cadkey.json"
    monkeypatch.setenv("CAD_DEFAULT_SIGNING_KEY_PATH", str(default_key))
    ns_res = _call("cad_trust_new_signature", {"name": "AutoMCP Studio"})
    assert ns_res["trusted"] is True
    assert Path(ns_res["private_key_path"]) == default_key
    auto_pkg = tmp_path / "mcp_auto_signed.cadpkg"
    ap_res = _call("cad_project_pack", {"directory": str(proj_dir), "output": str(auto_pkg), "sign": True})
    assert ap_res["signature_status"] == "verified"
    assert ap_res["signature_signer"] == "AutoMCP Studio"


def test_serve_reconfigures_stdio_to_utf8_and_preserves_unicode(monkeypatch: Any) -> None:
    """Verify serve() forces UTF-8 on default stdio so Unicode symbols like '°' are not mojibaked."""
    captured_args: List[Any] = []

    def _fake_run_commands(parsed_commands: Any, **_kwargs: Any) -> List[Any]:
        captured_args.extend(parsed_commands)
        return [{"status": "ok"}]

    reconfigured: Dict[str, List[str]] = {"in": [], "out": []}

    class _MockStdio(io.StringIO):
        def __init__(self, initial: str, bucket: str) -> None:
            super().__init__(initial)
            self._bucket = bucket

        def reconfigure(self, **kwargs: Any) -> None:
            if "encoding" in kwargs:
                reconfigured[self._bucket].append(str(kwargs["encoding"]))

    req = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "cad_bridge_push_code",
            "arguments": {"target": 'format="%.1f° ± α →"', "value": "unicode_test"},
        },
    }
    mock_in = _MockStdio(json.dumps(req, ensure_ascii=False) + "\n", "in")
    mock_out = _MockStdio("", "out")

    monkeypatch.setattr("sys.stdin", mock_in)
    monkeypatch.setattr("sys.stdout", mock_out)

    server = CadMCPServer(run_commands_fn=_fake_run_commands)
    server.serve()

    assert reconfigured["in"] == ["utf-8"]
    assert reconfigured["out"] == ["utf-8"]
    assert len(captured_args) == 1
    assert captured_args[0].target == 'format="%.1f° ± α →"'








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


def test_mcp_server_exposes_and_invokes_cad_bridge_sdf() -> None:
    """Verify CadMCPServer auto-exposes `cad_bridge_sdf` with full schema and routes tool calls."""
    captured: List[List[str]] = []

    def _fake_runner(parsed_cmds: List[Any], *, command_map: Any = None) -> List[Any]:
        out = []
        for ns in parsed_cmds:
            captured.append([ns.command, str(getattr(ns, "target", "")), str(getattr(ns, "value", ""))])
            out.append({"status": "ok", "command": ns.command, "sub": getattr(ns, "target", None)})
        return out

    server = CadMCPServer(run_commands_fn=_fake_runner)
    list_resp = server.handle_message({"jsonrpc": "2.0", "id": 10, "method": "tools/list"})
    assert list_resp is not None
    tools_by_name = {t["name"]: t for t in list_resp["result"]["tools"]}
    assert "cad_bridge_sdf" in tools_by_name

    props = tools_by_name["cad_bridge_sdf"]["inputSchema"]["properties"]
    for key in (
        "target",
        "value",
        "sdf_object",
        "sdf_mode",
        "sdf_res",
        "sdf_min",
        "sdf_max",
        "seeds",
        "direction",
        "stride",
        "hessian",
        "hide_mesh",
        "slice_axis",
        "slice_offset",
        "view",
        "width",
        "height",
    ):
        assert key in props, f"Missing '{key}' in cad_bridge_sdf MCP schema"

    # Invoke cad_bridge_sdf via JSON-RPC tools/call (probe, flows, extrema, screenshot)
    call_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "cad_bridge_sdf",
                "arguments": {
                    "target": "probe",
                    "value": "0,0,0",
                    "sdf_object": "Box",
                    "sdf_res": 24,
                    "json": True,
                },
            },
        }
    )
    assert call_resp is not None
    assert call_resp["result"].get("isError") is not True
    assert captured == [["sdf", "probe", "0,0,0"]]
