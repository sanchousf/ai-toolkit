"""Unit tests for the AI-Toolkit CAD MCP stdio server."""

from __future__ import annotations

import io
import json
from typing import Any, Dict

from cad.mcp_server import SERVER_NAME, CadMCPServer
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


def test_tools_list_and_list_skills_call() -> None:
    server = CadMCPServer()

    list_resp = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert list_resp is not None
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {
        "cad_bridge_status",
        "cad_bridge_object",
        "cad_bridge_command",
        "cad_bridge_cli",
        "cad_check_scene",
        "cad_list_skills",
    }.issubset(tool_names)

    call_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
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


def test_resources_list_and_read() -> None:
    server = CadMCPServer()

    res_list = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "resources/list"})
    assert res_list is not None
    uris = {r["uri"] for r in res_list["result"]["resources"]}
    assert "skill://cad-tool" in uris

    read_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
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
