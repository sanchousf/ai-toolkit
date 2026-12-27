"""
Zero-dependency JSON-RPC 2.0 MCP stdio server for AI-Toolkit 3D CAD.

Aggregates dynamically registered tools from:
- :mod:`cad.mcp_server.bridge_tools` (CollabBridge live viewer commands)
- :mod:`cad.mcp_server.save_tools` (headless `cad-save` commands)
- :mod:`cad.mcp_server.check_tools` (headless scene validation)
- :mod:`cad.mcp_server.project_tools` (project init, `.cadpkg` pack/unpack, Trusted Project Folders)
- :mod:`cad.mcp_server.skill_tools` (bundled `SKILL.md` tools & MCP resources)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, TextIO, Tuple

from cad.version import __version__

from .bridge_tools import build_bridge_tools
from .check_tools import build_check_tools
from .project_tools import build_project_tools
from .save_tools import build_save_tools
from .schema import ToolHandler, json_text
from .skill_tools import build_skill_tools, list_skill_resources, read_skill_resource
from .viewer_tools import build_viewer_tools

SERVER_NAME = "io.github.sanchousf/ai-toolkit-cad"
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
SUPPORTED_PROTOCOL_VERSIONS = (
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)


class CadMCPServer:
    """Minimal, zero-dependency JSON-RPC 2.0 MCP server over stdio."""

    def __init__(
        self,
        *,
        name: str = SERVER_NAME,
        version: str = __version__,
        tools: Optional[List[Dict[str, Any]]] = None,
        handlers: Optional[Dict[str, ToolHandler]] = None,
        command_map: Optional[Dict[str, Any]] = None,
        run_commands_fn: Optional[Callable[..., List[Any]]] = None,
        save_command_map: Optional[Dict[str, Any]] = None,
        save_run_commands_fn: Optional[Callable[..., Any]] = None,
        trust_registry_path: Optional[Path] = None,
    ) -> None:
        self.name = name
        self.version = version
        self._command_map = command_map
        self._run_commands_fn = run_commands_fn
        self._save_command_map = save_command_map
        self._save_run_commands_fn = save_run_commands_fn
        self._trust_registry_path = trust_registry_path
        self._tools: Optional[List[Dict[str, Any]]] = tools
        self._handlers: Optional[Dict[str, ToolHandler]] = handlers

    def _ensure_tools_loaded(self) -> Tuple[List[Dict[str, Any]], Dict[str, ToolHandler]]:
        if self._tools is not None and self._handlers is not None:
            return self._tools, self._handlers

        bridge_tools, bridge_handlers = build_bridge_tools(
            command_map=self._command_map,
            run_commands_fn=self._run_commands_fn,
        )
        save_tools, save_handlers = build_save_tools(
            save_command_map=self._save_command_map,
            save_run_commands_fn=self._save_run_commands_fn,
        )
        check_tools, check_handlers = build_check_tools()
        project_tools, project_handlers = build_project_tools(
            registry_path=self._trust_registry_path,
        )
        viewer_tools, viewer_handlers = build_viewer_tools()
        skill_tools, skill_handlers = build_skill_tools()

        self._tools = [
            *bridge_tools,
            *save_tools,
            *check_tools,
            *project_tools,
            *viewer_tools,
            *skill_tools,
        ]
        self._handlers = {
            **bridge_handlers,
            **save_handlers,
            **check_handlers,
            **project_handlers,
            **viewer_handlers,
            **skill_handlers,
        }
        return self._tools, self._handlers

    def handle_message(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process a single parsed JSON-RPC 2.0 message and return a response dict (or None for notifications)."""
        msg_id = message.get("id")
        method = message.get("method")
        params = message.get("params") or {}

        if msg_id is None:
            return None

        if not isinstance(method, str):
            return self._error(msg_id, -32600, "Invalid Request: missing 'method'.")

        try:
            if method == "initialize":
                req_ver = params.get("protocolVersion")
                proto = req_ver if req_ver in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
                return self._result(
                    msg_id,
                    {
                        "protocolVersion": proto,
                        "capabilities": {
                            "tools": {},
                            "resources": {},
                        },
                        "serverInfo": {
                            "name": self.name,
                            "version": self.version,
                        },
                    },
                )

            if method == "ping":
                return self._result(msg_id, {})

            if method == "tools/list":
                tools, _ = self._ensure_tools_loaded()
                return self._result(msg_id, {"tools": tools})

            if method == "tools/call":
                _, handlers = self._ensure_tools_loaded()
                tool_name = params.get("name")
                arguments = params.get("arguments") or {}
                if not isinstance(tool_name, str) or tool_name not in handlers:
                    return self._error(msg_id, -32602, f"Unknown tool: {tool_name!r}")
                if not isinstance(arguments, dict):
                    return self._error(msg_id, -32602, "Tool 'arguments' must be an object.")
                try:
                    with contextlib.redirect_stdout(sys.stderr):
                        output = handlers[tool_name](arguments)
                    return self._result(
                        msg_id,
                        {
                            "content": [{"type": "text", "text": json_text(output)}],
                            "isError": False,
                        },
                    )
                except Exception as exc:
                    return self._result(
                        msg_id,
                        {
                            "content": [{"type": "text", "text": f"Error: {exc}"}],
                            "isError": True,
                        },
                    )

            if method == "resources/list":
                return self._result(msg_id, {"resources": list_skill_resources()})

            if method == "resources/read":
                uri = params.get("uri")
                if not isinstance(uri, str):
                    return self._error(msg_id, -32602, "Missing string 'uri' parameter.")
                return self._result(msg_id, read_skill_resource(uri))

            return self._error(msg_id, -32601, f"Method not found: {method}")
        except FileNotFoundError as exc:
            return self._error(msg_id, -32002, str(exc))
        except ValueError as exc:
            return self._error(msg_id, -32602, str(exc))
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            return self._error(msg_id, -32603, f"Internal error: {exc}")

    @staticmethod
    def _result(msg_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}

    @staticmethod
    def _error(msg_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}

    def serve(self, stdin: Optional[TextIO] = None, stdout: Optional[TextIO] = None) -> None:
        """Run the newline-delimited JSON-RPC stdio event loop until EOF."""
        if stdin is None and hasattr(sys.stdin, "reconfigure"):
            try:
                sys.stdin.reconfigure(encoding="utf-8")
            except Exception:
                pass
        if stdout is None and hasattr(sys.stdout, "reconfigure"):
            try:
                sys.stdout.reconfigure(encoding="utf-8")
            except Exception:
                pass
        in_stream = stdin if stdin is not None else sys.stdin
        out_stream = stdout if stdout is not None else sys.stdout

        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                response = self._error(None, -32700, f"Parse error: {exc}")
                out_stream.write(json.dumps(response) + "\n")
                out_stream.flush()
                continue

            if not isinstance(message, dict):
                response = self._error(None, -32600, "Invalid Request: expected JSON object.")
                out_stream.write(json.dumps(response) + "\n")
                out_stream.flush()
                continue

            response = self.handle_message(message)
            if response is not None:
                out_stream.write(json.dumps(response) + "\n")
                out_stream.flush()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for the AI-Toolkit CAD MCP server."""
    parser = argparse.ArgumentParser(
        prog="cad-mcp",
        description="Model Context Protocol (MCP) stdio server for AI-Toolkit 3D CAD.",
    )
    parser.add_argument(
        "-v",
        "-V",
        "--version",
        action="version",
        version=f"{SERVER_NAME} {__version__}",
    )
    parser.parse_args(argv)

    server = CadMCPServer()
    server.serve()
    return 0
