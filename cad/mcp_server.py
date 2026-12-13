"""
Zero-dependency Model Context Protocol (MCP) stdio server for AI-Toolkit 3D CAD.

Dynamically discovers every CollabBridge command from
:func:`cad.core.bridge.commands.get_command_map`, converts each command's
registered CLI arguments into an MCP tool schema, and dispatches all bridge
operations through :func:`cad.core.bridge.bridge.run_commands` (preserving
multi-step viewer orchestration, config resolution, and ``--then`` chaining).

Also exposes headless scene validation (``cad_check_scene``) and bundled
``SKILL.md`` guides as MCP resources over JSON-RPC 2.0 newline-delimited stdio.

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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TextIO, Tuple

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


@dataclass
class _CapturedArg:
    """Metadata captured from a single ``parser.add_argument(...)`` call on a BridgeCommand."""

    flags: Tuple[str, ...]
    dest: str
    primary_flag: str
    action: str
    arg_type: Any
    nargs: Any
    choices: Optional[List[Any]]
    default: Any
    help_text: str


class _CommandArgCollector:
    """Lightweight parser stand-in passed to ``register_arguments``."""

    def __init__(self) -> None:
        self.args: List[_CapturedArg] = []

    def add_argument_group(self, *_args: Any, **_kwargs: Any) -> "_CommandArgCollector":
        return self

    def add_argument(self, *flags: str, **kwargs: Any) -> None:
        flag_tuple = tuple(str(f) for f in flags)
        if not flag_tuple or not all(f.startswith("-") for f in flag_tuple):
            return
        long_flags = [f for f in flag_tuple if f.startswith("--")]
        primary_flag = long_flags[0] if long_flags else flag_tuple[0]
        dest = kwargs.get("dest")
        if dest is None:
            dest = primary_flag.lstrip("-").replace("-", "_")
        action = str(kwargs.get("action", "store"))
        raw_choices = kwargs.get("choices")
        choices = list(raw_choices) if raw_choices is not None else None
        self.args.append(
            _CapturedArg(
                flags=flag_tuple,
                dest=str(dest),
                primary_flag=primary_flag,
                action=action,
                arg_type=kwargs.get("type"),
                nargs=kwargs.get("nargs"),
                choices=choices,
                default=kwargs.get("default"),
                help_text=str(kwargs.get("help") or ""),
            )
        )


def _python_type_to_json_type(arg_type: Any) -> str:
    if arg_type is int:
        return "integer"
    if arg_type is float:
        return "number"
    if arg_type is bool:
        return "boolean"
    return "string"


def _captured_arg_to_schema(arg: _CapturedArg) -> Dict[str, Any]:
    schema: Dict[str, Any] = {}
    if arg.action in ("store_true", "store_false"):
        schema["type"] = "boolean"
    elif (
        arg.action == "append"
        or arg.nargs in ("+", "*")
        or (isinstance(arg.nargs, int) and arg.nargs > 1)
    ):
        item_schema: Dict[str, Any] = {"type": _python_type_to_json_type(arg.arg_type)}
        if arg.choices is not None:
            item_schema["enum"] = arg.choices
        schema["type"] = "array"
        schema["items"] = item_schema
    else:
        schema["type"] = _python_type_to_json_type(arg.arg_type)
        if arg.choices is not None:
            schema["enum"] = arg.choices

    if arg.help_text:
        schema["description"] = arg.help_text
    if (
        arg.default is not None
        and arg.default is not argparse.SUPPRESS
        and isinstance(arg.default, (bool, int, float, str, list))
    ):
        schema["default"] = arg.default
    return schema


def _build_argv_for_command(
    cmd_name: str,
    captured_args: Sequence[_CapturedArg],
    arguments: Mapping[str, Any],
) -> List[str]:
    """Convert MCP tool arguments into a ``cad-bridge`` CLI argv list."""
    argv: List[str] = [cmd_name]

    target = arguments.get("target")
    value = arguments.get("value")
    if target is not None:
        argv.append(str(target))
        if value is not None:
            argv.append(str(value))
    elif value is not None:
        raise ValueError("'value' cannot be provided without 'target'.")

    if arguments.get("json"):
        argv.append("--json")
    if arguments.get("port") is not None:
        argv.extend(["--port", str(int(arguments["port"]))])
    if arguments.get("config_dir") is not None:
        argv.extend(["--config-dir", str(arguments["config_dir"])])
    if arguments.get("config") is not None:
        argv.extend(["--config", str(arguments["config"])])

    for arg in captured_args:
        if arg.dest not in arguments:
            continue
        val = arguments[arg.dest]
        if val is None:
            continue

        if arg.action == "store_true":
            if bool(val):
                argv.append(arg.primary_flag)
        elif arg.action == "store_false":
            if not bool(val):
                argv.append(arg.primary_flag)
        elif arg.action == "append":
            items = val if isinstance(val, list) else [val]
            for item in items:
                argv.extend([arg.primary_flag, str(item)])
        elif arg.nargs in ("+", "*") or (isinstance(arg.nargs, int) and arg.nargs > 1):
            items = val if isinstance(val, list) else [val]
            if items:
                argv.append(arg.primary_flag)
                argv.extend(str(item) for item in items)
        else:
            argv.extend([arg.primary_flag, str(val)])

    return argv


def _execute_bridge_argv(
    argv: Sequence[str],
    *,
    command_map: Optional[Dict[str, Any]] = None,
    run_commands_fn: Optional[Callable[..., List[Any]]] = None,
) -> Dict[str, Any]:
    """Parse ``cad-bridge`` CLI argv and execute via ``run_commands`` safely."""
    from cad.core.bridge.bridge import DEFAULT_PORT, run_commands
    from cad.core.bridge.cli_parser import parse_bridge_args
    from cad.core.bridge.commands import get_command_map

    cmds = command_map if command_map is not None else get_command_map()
    runner = run_commands_fn if run_commands_fn is not None else run_commands

    captured_out = io.StringIO()
    captured_err = io.StringIO()
    with contextlib.redirect_stdout(captured_out), contextlib.redirect_stderr(captured_err):
        try:
            parsed = parse_bridge_args(list(argv), command_map=cmds, default_port=DEFAULT_PORT)
            results = runner(parsed, command_map=cmds)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
            err_msg = (captured_err.getvalue() or captured_out.getvalue()).strip()
            raise RuntimeError(
                err_msg or f"Bridge command exited with status {code}."
            ) from exc

    return {
        "result": results[0] if len(results) == 1 else results,
        "stdout": captured_out.getvalue(),
    }


def _build_bridge_command_tools(
    *,
    command_map: Optional[Dict[str, Any]] = None,
    run_commands_fn: Optional[Callable[..., List[Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, ToolHandler]]:
    """Dynamically construct MCP tools and handlers from ``get_command_map()``."""
    from cad.core.bridge.commands import get_command_map

    cmds = command_map if command_map is not None else get_command_map()
    unique_commands = []
    seen_ids: set[int] = set()
    for cmd in cmds.values():
        if id(cmd) not in seen_ids:
            seen_ids.add(id(cmd))
            unique_commands.append(cmd)
    unique_commands.sort(key=lambda c: c.name)

    tools: List[Dict[str, Any]] = []
    handlers: Dict[str, ToolHandler] = {}

    for cmd in unique_commands:
        collector = _CommandArgCollector()
        cmd.register_arguments(collector)

        properties: Dict[str, Any] = {
            "target": {
                "type": "string",
                "description": (
                    f"Primary positional argument for `{cmd.usage or cmd.name}`."
                ),
            },
            "value": {
                "type": "string",
                "description": (
                    f"Secondary positional argument for `{cmd.usage or cmd.name}`."
                ),
            },
        }
        for captured in collector.args:
            if captured.dest not in properties:
                properties[captured.dest] = _captured_arg_to_schema(captured)

        properties.setdefault(
            "port",
            {
                "type": "integer",
                "description": "Optional CollabBridge HTTP port override (default: from config or 8765).",
            },
        )
        properties.setdefault(
            "json",
            {
                "type": "boolean",
                "description": "Emit raw JSON formatting in captured bridge stdout.",
            },
        )
        properties.setdefault(
            "config_dir",
            {
                "type": "string",
                "description": "Optional workspace directory for resolving bridge port config.",
            },
        )
        properties.setdefault(
            "config",
            {
                "type": "string",
                "description": "Optional explicit path to a CAD config file.",
            },
        )

        tool_name = f"cad_bridge_{cmd.name.replace('-', '_')}"
        desc_parts = [f"[{cmd.category}] {cmd.help}" if cmd.help else f"[{cmd.category}] CollabBridge `{cmd.name}` command."]
        if cmd.usage:
            desc_parts.append(f"Usage: {cmd.usage}.")
        if cmd.aliases:
            desc_parts.append(f"Aliases: {', '.join(cmd.aliases)}.")

        tools.append(
            {
                "name": tool_name,
                "description": " ".join(desc_parts),
                "inputSchema": {
                    "type": "object",
                    "properties": properties,
                    "additionalProperties": False,
                },
            }
        )

        def _make_handler(
            command_name: str,
            captured_args: Tuple[_CapturedArg, ...],
        ) -> ToolHandler:
            def _handler(arguments: Dict[str, Any]) -> Dict[str, Any]:
                argv = _build_argv_for_command(command_name, captured_args, arguments)
                return _execute_bridge_argv(
                    argv,
                    command_map=cmds,
                    run_commands_fn=run_commands_fn,
                )

            return _handler

        handlers[tool_name] = _make_handler(cmd.name, tuple(collector.args))

    return tools, handlers


def _build_argv_for_save_command(
    cmd_name: str,
    captured_args: Sequence[_CapturedArg],
    arguments: Mapping[str, Any],
) -> List[str]:
    """Convert MCP tool arguments into a headless ``cad-save`` CLI argv list."""
    argv: List[str] = [cmd_name, "--json", "--no-view", "--no-progress"]

    for arg in captured_args:
        if arg.dest not in arguments:
            continue
        val = arguments[arg.dest]
        if val is None:
            continue

        if arg.action == "store_true":
            if bool(val):
                argv.append(arg.primary_flag)
        elif arg.action == "store_false":
            if not bool(val):
                argv.append(arg.primary_flag)
        elif arg.action == "append":
            items = val if isinstance(val, list) else [val]
            for item in items:
                argv.extend([arg.primary_flag, str(item)])
        elif arg.nargs in ("+", "*") or (isinstance(arg.nargs, int) and arg.nargs > 1):
            items = val if isinstance(val, list) else [val]
            if items:
                argv.append(arg.primary_flag)
                argv.extend(str(item) for item in items)
        elif arg.nargs == "?":
            if isinstance(val, bool):
                if val:
                    argv.append(arg.primary_flag)
            else:
                argv.extend([arg.primary_flag, str(val)])
        else:
            argv.extend([arg.primary_flag, str(val)])

    return argv


def _execute_save_argv(
    argv: Sequence[str],
    *,
    save_command_map: Optional[Dict[str, Any]] = None,
    save_run_commands_fn: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Parse ``cad-save`` CLI argv and execute via ``cad.save.run_commands`` safely."""
    from cad.save.cli_parser import parse_save_args
    from cad.save.commands import get_command_map as get_save_command_map
    from cad.save.runner import run_commands as run_save_commands

    cmds = save_command_map if save_command_map is not None else get_save_command_map()
    runner = save_run_commands_fn if save_run_commands_fn is not None else run_save_commands

    captured_out = io.StringIO()
    captured_err = io.StringIO()
    with contextlib.redirect_stdout(captured_out), contextlib.redirect_stderr(captured_err):
        try:
            parsed = parse_save_args(list(argv), command_map=cmds)
            result = runner(parsed, command_map=cmds)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
            if code != 0:
                err_msg = (captured_err.getvalue() or captured_out.getvalue()).strip()
                raise RuntimeError(
                    err_msg or f"Save command exited with status {code}."
                ) from exc
            result = None

    stdout_text = captured_out.getvalue().strip()
    parsed_json: Any = None
    if stdout_text:
        try:
            parsed_json = json.loads(stdout_text)
        except json.JSONDecodeError:
            parsed_json = None

    if parsed_json is not None:
        return parsed_json
    if isinstance(result, bytes):
        return {"size_bytes": len(result), "stdout": stdout_text}
    return {"result": result, "stdout": stdout_text}


def _build_save_command_tools(
    *,
    save_command_map: Optional[Dict[str, Any]] = None,
    save_run_commands_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, ToolHandler]]:
    """Dynamically construct headless MCP tools from ``cad.save.commands.get_command_map()``."""
    from cad.save.cli_parser import register_common_arguments
    from cad.save.commands import get_command_map as get_save_command_map

    cmds = save_command_map if save_command_map is not None else get_save_command_map()
    unique_commands = []
    seen_ids: set[int] = set()
    for cmd in cmds.values():
        if id(cmd) not in seen_ids:
            seen_ids.add(id(cmd))
            unique_commands.append(cmd)
    unique_commands.sort(key=lambda c: c.name)

    common_collector = _CommandArgCollector()
    register_common_arguments(common_collector)
    # Exclude interactive-only / forced flags from MCP schema
    _EXCLUDED_COMMON_DESTS = {"start_viewer", "progress", "json", "debug", "trace"}
    common_model_args = [a for a in common_collector.args if a.dest not in _EXCLUDED_COMMON_DESTS]
    common_discovery_args = [
        a for a in common_model_args if a.dest in ("scenes_dir", "config_dir", "config")
    ]

    tools: List[Dict[str, Any]] = []
    handlers: Dict[str, ToolHandler] = {}

    for cmd in unique_commands:
        cmd_collector = _CommandArgCollector()
        cmd.register_arguments(cmd_collector)

        base_args = common_model_args if getattr(cmd, "requires_model", True) else common_discovery_args
        combined_args: List[_CapturedArg] = []
        seen_dests: set[str] = set()
        for captured in (*cmd_collector.args, *base_args):
            if captured.dest not in seen_dests:
                seen_dests.add(captured.dest)
                combined_args.append(captured)

        properties = {captured.dest: _captured_arg_to_schema(captured) for captured in combined_args}
        tool_name = f"cad_save_{cmd.name.replace('-', '_')}"
        desc_parts = [
            f"[Headless Save / {cmd.category}] {cmd.help}"
            if cmd.help
            else f"[Headless Save / {cmd.category}] `cad-save {cmd.name}` command."
        ]
        if cmd.usage:
            desc_parts.append(f"Usage: {cmd.usage}.")
        if cmd.aliases:
            desc_parts.append(f"Aliases: {', '.join(cmd.aliases)}.")

        tools.append(
            {
                "name": tool_name,
                "description": " ".join(desc_parts),
                "inputSchema": {
                    "type": "object",
                    "properties": properties,
                    "additionalProperties": False,
                },
            }
        )

        def _make_handler(
            command_name: str,
            captured_args: Tuple[_CapturedArg, ...],
        ) -> ToolHandler:
            def _handler(arguments: Dict[str, Any]) -> Dict[str, Any]:
                argv = _build_argv_for_save_command(command_name, captured_args, arguments)
                return _execute_save_argv(
                    argv,
                    save_command_map=cmds,
                    save_run_commands_fn=save_run_commands_fn,
                )

            return _handler

        handlers[tool_name] = _make_handler(cmd.name, tuple(combined_args))

    return tools, handlers


def _tool_bridge_cli(
    arguments: Dict[str, Any],
    *,
    command_map: Optional[Dict[str, Any]] = None,
    run_commands_fn: Optional[Callable[..., List[Any]]] = None,
) -> Dict[str, Any]:
    raw_args = arguments.get("args")
    if not isinstance(raw_args, list) or not all(isinstance(a, str) for a in raw_args):
        raise ValueError("'args' must be a list of CLI argument strings.")
    return _execute_bridge_argv(
        raw_args,
        command_map=command_map,
        run_commands_fn=run_commands_fn,
    )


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


STATIC_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "cad_bridge_cli",
        "description": "Execute one or more `cad-bridge` CLI commands in sequence via `run_commands` (supports `--then` command chaining).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "CLI arguments as passed to `cad-bridge` (e.g. ['select', 'Box', '--then', 'translate', '10,0,0']).",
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
    ) -> None:
        self.name = name
        self.version = version
        self._command_map = command_map
        self._run_commands_fn = run_commands_fn
        self._save_command_map = save_command_map
        self._save_run_commands_fn = save_run_commands_fn
        self._tools: Optional[List[Dict[str, Any]]] = tools
        self._handlers: Optional[Dict[str, ToolHandler]] = handlers

    def _ensure_tools_loaded(self) -> Tuple[List[Dict[str, Any]], Dict[str, ToolHandler]]:
        if self._tools is not None and self._handlers is not None:
            return self._tools, self._handlers

        bridge_tools, bridge_handlers = _build_bridge_command_tools(
            command_map=self._command_map,
            run_commands_fn=self._run_commands_fn,
        )
        save_tools, save_handlers = _build_save_command_tools(
            save_command_map=self._save_command_map,
            save_run_commands_fn=self._save_run_commands_fn,
        )
        all_tools = [*bridge_tools, *save_tools, *STATIC_TOOLS]
        all_handlers: Dict[str, ToolHandler] = {
            **bridge_handlers,
            **save_handlers,
            "cad_bridge_cli": lambda args: _tool_bridge_cli(
                args,
                command_map=self._command_map,
                run_commands_fn=self._run_commands_fn,
            ),
            "cad_check_scene": _tool_check_scene,
            "cad_list_skills": _tool_list_skills,
        }
        self._tools = all_tools
        self._handlers = all_handlers
        return all_tools, all_handlers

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
