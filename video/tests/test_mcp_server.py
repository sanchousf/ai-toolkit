"""Unit tests for the AI-Toolkit Video MCP stdio server."""

from __future__ import annotations

import io
import json

from video.mcp_server import SERVER_NAME, VideoMCPServer
from video.version import __version__


def test_initialize_ping_and_notification() -> None:
    server = VideoMCPServer()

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
    result = init_resp["result"]
    assert result["protocolVersion"] == "2025-03-26"
    assert result["serverInfo"] == {"name": SERVER_NAME, "version": __version__}
    assert "tools" in result["capabilities"]
    assert "resources" in result["capabilities"]

    ping_resp = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}


def test_tools_list_and_skills_call() -> None:
    server = VideoMCPServer()

    list_resp = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert list_resp is not None
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {
        "video_check_backends",
        "video_tracks_info",
        "video_tracks_cli",
        "video_list_skills",
    }.issubset(tool_names)

    skills_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "video_list_skills", "arguments": {}},
        }
    )
    assert skills_resp is not None
    assert skills_resp["result"]["isError"] is False
    payload = json.loads(skills_resp["result"]["content"][0]["text"])
    assert any(s["name"] == "video-tool" for s in payload["skills"])

    backends_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "video_check_backends", "arguments": {}},
        }
    )
    assert backends_resp is not None
    assert backends_resp["result"]["isError"] is False
    backends = json.loads(backends_resp["result"]["content"][0]["text"])
    assert "has_mkvtoolnix" in backends
    assert "has_ffmpeg" in backends


def test_tracks_cli_help_does_not_corrupt_stdout() -> None:
    server = VideoMCPServer()
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "video_tracks_cli", "arguments": {"args": ["--help"]}},
        }
    )
    assert resp is not None
    assert resp["result"]["isError"] is False
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["exit_code"] == 0
    assert "video-tracks" in payload["stdout"]


def test_resources_list_and_read() -> None:
    server = VideoMCPServer()

    res_list = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "resources/list"})
    assert res_list is not None
    uris = {r["uri"] for r in res_list["result"]["resources"]}
    assert "skill://video-tool" in uris

    read_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "resources/read",
            "params": {"uri": "skill://video-tool"},
        }
    )
    assert read_resp is not None
    contents = read_resp["result"]["contents"]
    assert len(contents) == 1
    assert contents[0]["uri"] == "skill://video-tool"
    assert "video-tool" in contents[0]["text"]


def test_serve_stdio_loop() -> None:
    server = VideoMCPServer()
    stdin = io.StringIO(
        "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                "{bad-json",
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "unknown/method"}),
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
    assert lines[2]["error"]["code"] == -32601
