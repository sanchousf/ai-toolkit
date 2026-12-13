"""
Zero-dependency Model Context Protocol (MCP) stdio server for AI-Toolkit 3D CAD.

Exposes 3D CAD tools (CollabBridge viewer control, headless scene/printability
validation, and skill discovery) plus bundled ``SKILL.md`` guides as MCP resources
over JSON-RPC 2.0 newline-delimited stdio.

Entrypoints:
    - ``sanchousf-ai-toolkit-cad`` (for ``uvx sanchousf-ai-toolkit-cad``)
    - ``cad-mcp``
    - ``python -m cad.mcp_server``
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, TextIO

# Allow running directly as `python cad/mcp_server.py` without editable install
_PACKAGE_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = _PACKAGE_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cad.skills.install import get_skill_dir, list_bundled_skills
from cad.version import __version__

SERVER_NAME = "io.github.sanchousf/ai-toolkit-cad"
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
SUPPORTED_PROTOCOL_VERSIONS = (
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)

ToolHandler = Callable[[Dict[str, Any]], Any]


def _json_text(data: Any) -> str:
    if isinstance(data, str):
        return data
    return json.dumps(data, indent=2, default=str)


def _tool_bridge_status(arguments: Dict[str, Any]) -> Dict[str, Any]:
    from cad.core.bridge.bridge import DEFAULT_PORT, query_status

    port = int(arguments.get("port", DEFAULT_PORT))
    return query_status(port=port)


def _tool_bridge_object(arguments: Dict[str, Any]) -> Dict[str, Any]:
    from cad.core.bridge.bridge import DEFAULT_PORT, query_object

    name = str(arguments["name"])
    port = int(arguments.get("port", DEFAULT_PORT))
    return query_object(name=name, port=port)


def _tool_bridge_command(arguments: Dict[str, Any]) -> Dict[str, Any]:
    from cad.core.bridge.bridge import DEFAULT_PORT, send_command

    endpoint = str(arguments["endpoint"])
    payload = arguments.get("payload")
    if payload is not None and not isinstance(payload, dict):
        raise ValueError("'payload' must be a JSON object when provided.")
    port = int(arguments.get("port", DEFAULT_PORT))
    return send_command(endpoint=endpoint, payload=payload, port=port)


def _tool_bridge_cli(arguments: Dict[str, Any]) -> Dict[str, Any]:
    from cad.core.bridge.bridge import DEFAULT_PORT, run_commands
    from cad.core.bridge.cli_parser import parse_bridge_args
    from cad.core.bridge.commands import get_command_map

    raw_args = arguments.get("args")
    if not isinstance(raw_args, list) or not all(isinstance(a, str) for a in raw_args):
        raise ValueError("'args' must be a list of CLI argument strings.")

    command_map = get_command_map()
    parsed = parse_bridge_args(raw_args, command_map=command_map, default_port=DEFAULT_PORT)
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        results = run_commands(parsed, command_map=command_map)
    return {
        "results": results,
        "stdout": captured.getvalue(),
    }


def _tool_check_scene(arguments: Dict[str, Any]) -> Dict[str, Any]:
    from cad.check import validate_scene
    from cad.scene import load_scene_from_code

    scene = arguments.get("scene")
    code = arguments.get("code")
    if not scene and not code:
        raise ValueError("Provide either 'scene' (file path or scene name) or 'code' (inline Python scene source).")

    bed_spec = arguments.get("bed_spec")
    params_override = arguments.get("params_override")
    check_cavities = bool(arguments.get("check_cavities", False))
    details = bool(arguments.get("details", False))

    source: Any
    if code:
        source = load_scene_from_code(str(code))
    else:
        source = str(scene)

    result = validate_scene(
        source,
        bed_spec=str(bed_spec) if bed_spec else None,
        params_override=params_override if isinstance(params_override, dict) else None,
        check_cavities=check_cavities,
        details=details,
    )
    return result.to_dict()


def _tool_list_skills(_arguments: Dict[str, Any]) -> Dict[str, Any]:
    skills = list_bundled_skills()
    return {
        "skills": [
            {
                "name": name,
                "uri": f"skill://{name}",
                "path": str(get_skill_dir(name) / "SKILL.md"),
            }
            for name in skills
        ]
    }


TOOLS: List[Dict[str, Any]] = [
    {
        "name": "cad_bridge_status",
        "description": "Query live scene, camera, selection, scratchpad, and rig status from a running CAD viewer via CollabBridge.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "port": {
                    "type": "integer",
                    "description": "CollabBridge HTTP port (default: 8765).",
                    "default": 8765,
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "cad_bridge_object",
        "description": "Fetch full metadata, transforms, bounding box, and geometry details for a named object in the running CAD viewer.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Exact object name in the active CAD scene.",
                },
                "port": {
                    "type": "integer",
                    "description": "CollabBridge HTTP port (default: 8765).",
                    "default": 8765,
                },
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cad_bridge_command",
        "description": "Send a CollabBridge HTTP POST command (e.g. push-code, new-scene, snapshot, slice, auto-rig, rig-guides, export) to the running CAD viewer.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "endpoint": {
                    "type": "string",
                    "description": "Bridge endpoint path (e.g. 'push-code', 'snapshot', 'slice', 'auto-rig').",
                },
                "payload": {
                    "type": "object",
                    "description": "Optional JSON payload dictionary for the endpoint.",
                },
                "port": {
                    "type": "integer",
                    "description": "CollabBridge HTTP port (default: 8765).",
                    "default": 8765,
                },
            },
            "required": ["endpoint"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cad_bridge_cli",
        "description": "Execute one or more `cad-bridge` CLI commands (supports `--then` command chaining).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "CLI arguments as passed to `cad-bridge` (e.g. ['status'] or ['snapshot', '--output', 'view.png']).",
                }
            },
            "required": ["args"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cad_check_scene",
        "description": "Headlessly validate a CAD scene file or inline Python code for watertightness, manifold integrity, bounding box, cavities, and 3D printer bed fit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scene": {
                    "type": "string",
                    "description": "Path to a .py CAD scene file or registered scene name.",
                },
                "code": {
                    "type": "string",
                    "description": "Inline Python source defining a BaseScene subclass (evaluated in memory).",
                },
                "bed_spec": {
                    "type": "string",
                    "description": "Optional printer bed preset or dimensions (e.g. 'bambu', 'prusa', '250x210x220').",
                },
                "params_override": {
                    "type": "object",
                    "description": "Optional scene parameter overrides.",
                },
                "check_cavities": {
                    "type": "boolean",
                    "description": "Whether to run trapped interior cavity analysis.",
                    "default": False,
                },
                "details": {
                    "type": "boolean",
                    "description": "Whether to include detailed defect and component topology diagnostics.",
                    "default": False,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "cad_list_skills",
        "description": "List all bundled CAD AI agent skills and their `skill://` MCP resource URIs.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]

TOOL_HANDLERS: Dict[str, ToolHandler] = {
    "cad_bridge_status": _tool_bridge_status,
    "cad_bridge_object": _tool_bridge_object,
    "cad_bridge_command": _tool_bridge_command,
    "cad_bridge_cli": _tool_bridge_cli,
    "cad_check_scene": _tool_check_scene,
    "cad_list_skills": _tool_list_skills,
}


class CadMCPServer:
    """Minimal, zero-dependency JSON-RPC 2.0 MCP server over stdio."""

    def __init__(
        self,
        *,
        name: str = SERVER_NAME,
        version: str = __version__,
        tools: Optional[List[Dict[str, Any]]] = None,
        handlers: Optional[Dict[str, ToolHandler]] = None,
    ) -> None:
        self.name = name
        self.version = version
        self.tools = tools if tools is not None else TOOLS
        self.handlers = handlers if handlers is not None else TOOL_HANDLERS

    def _list_resources(self) -> List[Dict[str, Any]]:
        resources: List[Dict[str, Any]] = []
        for skill_name in list_bundled_skills():
            resources.append(
                {
                    "uri": f"skill://{skill_name}",
                    "name": skill_name,
                    "description": f"Bundled AI-Toolkit CAD skill guide ({skill_name}/SKILL.md)",
                    "mimeType": "text/markdown",
                }
            )
        return resources

    def _read_resource(self, uri: str) -> Dict[str, Any]:
        if not uri.startswith("skill://"):
            raise ValueError(f"Unsupported resource URI: {uri}")
        skill_name = uri[len("skill://") :].strip("/")
        if skill_name not in list_bundled_skills():
            raise FileNotFoundError(f"Unknown bundled CAD skill: {skill_name}")
        skill_md = get_skill_dir(skill_name) / "SKILL.md"
        text = skill_md.read_text(encoding="utf-8")
        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "text/markdown",
                    "text": text,
                }
            ]
        }

    def handle_message(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process a single parsed JSON-RPC 2.0 message and return a response dict (or None for notifications)."""
        msg_id = message.get("id")
        method = message.get("method")
        params = message.get("params") or {}

        # Notifications have no 'id' and expect no response.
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
                return self._result(msg_id, {"tools": self.tools})

            if method == "tools/call":
                tool_name = params.get("name")
                arguments = params.get("arguments") or {}
                if not isinstance(tool_name, str) or tool_name not in self.handlers:
                    return self._error(msg_id, -32602, f"Unknown tool: {tool_name!r}")
                if not isinstance(arguments, dict):
                    return self._error(msg_id, -32602, "Tool 'arguments' must be an object.")
                try:
                    with contextlib.redirect_stdout(sys.stderr):
                        output = self.handlers[tool_name](arguments)
                    return self._result(
                        msg_id,
                        {
                            "content": [{"type": "text", "text": _json_text(output)}],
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
                return self._result(msg_id, {"resources": self._list_resources()})

            if method == "resources/read":
                uri = params.get("uri")
                if not isinstance(uri, str):
                    return self._error(msg_id, -32602, "Missing string 'uri' parameter.")
                return self._result(msg_id, self._read_resource(uri))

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


if __name__ == "__main__":
    raise SystemExit(main())
