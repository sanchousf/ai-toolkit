"""
Zero-dependency Model Context Protocol (MCP) stdio server for AI-Toolkit Video.

Exposes lossless (zero-reencode) video container & audio/subtitle track tools
plus bundled ``SKILL.md`` guides as MCP resources over JSON-RPC 2.0
newline-delimited stdio.

Entrypoints:
    - ``sanchousf-ai-toolkit-video`` (for ``uvx sanchousf-ai-toolkit-video``)
    - ``video-mcp``
    - ``python -m video.mcp_server``
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, TextIO

# Allow running directly as `python video/mcp_server.py` without editable install
_PACKAGE_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = _PACKAGE_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from video.skills.install import get_skill_dir, list_bundled_skills
from video.version import __version__

SERVER_NAME = "io.github.sanchousf/ai-toolkit-video"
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


def _tool_check_backends(arguments: Dict[str, Any]) -> Dict[str, Any]:
    from video.core.discovery import find_tools

    mkv_dir = arguments.get("mkvtoolnix_dir")
    ff_dir = arguments.get("ffmpeg_dir")
    tools = find_tools(
        mkvtoolnix_dir=Path(mkv_dir) if mkv_dir else None,
        ffmpeg_dir=Path(ff_dir) if ff_dir else None,
    )
    return {
        "has_mkvtoolnix": tools.has_mkvtoolnix,
        "has_ffmpeg": tools.has_ffmpeg,
        "mkvmerge": str(tools.mkvmerge) if tools.mkvmerge else None,
        "mkvextract": str(tools.mkvextract) if tools.mkvextract else None,
        "mkvpropedit": str(tools.mkvpropedit) if tools.mkvpropedit else None,
        "ffmpeg": str(tools.ffmpeg) if tools.ffmpeg else None,
        "ffprobe": str(tools.ffprobe) if tools.ffprobe else None,
    }


def _tool_tracks_info(arguments: Dict[str, Any]) -> Dict[str, Any]:
    from video.core.operations import inspect_target

    target = Path(str(arguments["target"]))
    recursive = bool(arguments.get("recursive", False))
    backend = str(arguments.get("backend", "auto"))
    infos = inspect_target(target=target, recursive=recursive, backend=backend)
    return {
        "files": [dataclasses.asdict(info) for info in infos],
        "count": len(infos),
    }


def _tool_tracks_cli(arguments: Dict[str, Any]) -> Dict[str, Any]:
    from video.tracks import main as tracks_main

    raw_args = arguments.get("args")
    if not isinstance(raw_args, list) or not all(isinstance(a, str) for a in raw_args):
        raise ValueError("'args' must be a list of CLI argument strings.")

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        try:
            exit_code = int(tracks_main(raw_args))
        except SystemExit as exc:
            exit_code = int(exc.code) if isinstance(exc.code, int) else 1

    return {
        "exit_code": exit_code,
        "stdout": stdout_buf.getvalue(),
        "stderr": stderr_buf.getvalue(),
    }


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
        "name": "video_check_backends",
        "description": "Check availability and paths of MKVToolNix (mkvmerge/mkvextract/mkvpropedit) and FFmpeg (ffmpeg/ffprobe) backends.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mkvtoolnix_dir": {
                    "type": "string",
                    "description": "Optional custom directory containing MKVToolNix executables.",
                },
                "ffmpeg_dir": {
                    "type": "string",
                    "description": "Optional custom directory containing FFmpeg executables.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "video_tracks_info",
        "description": "Inspect video, audio, and subtitle tracks (codecs, languages, default/forced flags, titles) in a video file or directory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Path to a video file or directory containing videos.",
                },
                "recursive": {
                    "type": "boolean",
                    "description": "Scan directories recursively (default: false).",
                    "default": False,
                },
                "backend": {
                    "type": "string",
                    "enum": ["auto", "mkvtoolnix", "ffmpeg"],
                    "description": "Container inspection backend (default: auto).",
                    "default": "auto",
                },
            },
            "required": ["target"],
            "additionalProperties": False,
        },
    },
    {
        "name": "video_tracks_cli",
        "description": "Execute any lossless `video-tracks` CLI subcommand (`info`, `add`, `extract`, `remove`, `set-flags`, `sample-audio`) with full flag support (including `--dry-run`, `--in-place`, `--auto-sidecars`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "CLI arguments as passed to `video-tracks` (e.g. ['info', 'movie.mkv', '--json']).",
                }
            },
            "required": ["args"],
            "additionalProperties": False,
        },
    },
    {
        "name": "video_list_skills",
        "description": "List all bundled Video AI agent skills and their `skill://` MCP resource URIs.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]

TOOL_HANDLERS: Dict[str, ToolHandler] = {
    "video_check_backends": _tool_check_backends,
    "video_tracks_info": _tool_tracks_info,
    "video_tracks_cli": _tool_tracks_cli,
    "video_list_skills": _tool_list_skills,
}


class VideoMCPServer:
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
                    "description": f"Bundled AI-Toolkit Video skill guide ({skill_name}/SKILL.md)",
                    "mimeType": "text/markdown",
                }
            )
        return resources

    def _read_resource(self, uri: str) -> Dict[str, Any]:
        if not uri.startswith("skill://"):
            raise ValueError(f"Unsupported resource URI: {uri}")
        skill_name = uri[len("skill://") :].strip("/")
        if skill_name not in list_bundled_skills():
            raise FileNotFoundError(f"Unknown bundled Video skill: {skill_name}")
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
    """CLI entrypoint for the AI-Toolkit Video MCP server."""
    parser = argparse.ArgumentParser(
        prog="video-mcp",
        description="Model Context Protocol (MCP) stdio server for AI-Toolkit Video.",
    )
    parser.add_argument(
        "-v",
        "-V",
        "--version",
        action="version",
        version=f"{SERVER_NAME} {__version__}",
    )
    parser.parse_args(argv)

    server = VideoMCPServer()
    server.serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
