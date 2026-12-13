"""
Automatic MCP tool registration for CollabBridge commands (`cad.core.bridge.commands`).
"""

from __future__ import annotations

import contextlib
import io
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .schema import (
    CapturedArg,
    CommandArgCollector,
    ToolHandler,
    append_captured_flags_to_argv,
    captured_arg_to_schema,
)


def build_bridge_argv(
    cmd_name: str,
    captured_args: Sequence[CapturedArg],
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

    append_captured_flags_to_argv(argv, captured_args, arguments)
    return argv


def execute_bridge_argv(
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


def _build_cli_chain_tool(
    *,
    command_map: Optional[Dict[str, Any]] = None,
    run_commands_fn: Optional[Callable[..., List[Any]]] = None,
) -> Tuple[Dict[str, Any], ToolHandler]:
    tool = {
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
    }

    def _handler(arguments: Dict[str, Any]) -> Dict[str, Any]:
        raw_args = arguments.get("args")
        if not isinstance(raw_args, list) or not all(isinstance(a, str) for a in raw_args):
            raise ValueError("'args' must be a list of CLI argument strings.")
        return execute_bridge_argv(
            raw_args,
            command_map=command_map,
            run_commands_fn=run_commands_fn,
        )

    return tool, _handler


def build_bridge_tools(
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
        collector = CommandArgCollector()
        cmd.register_arguments(collector)

        properties: Dict[str, Any] = {
            "target": {
                "type": "string",
                "description": f"Primary positional argument for `{cmd.usage or cmd.name}`.",
            },
            "value": {
                "type": "string",
                "description": f"Secondary positional argument for `{cmd.usage or cmd.name}`.",
            },
        }
        for captured in collector.args:
            if captured.dest not in properties:
                properties[captured.dest] = captured_arg_to_schema(captured)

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
        desc_parts = [
            f"[{cmd.category}] {cmd.help}"
            if cmd.help
            else f"[{cmd.category}] CollabBridge `{cmd.name}` command."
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
            captured_args: Tuple[CapturedArg, ...],
        ) -> ToolHandler:
            def _handler(arguments: Dict[str, Any]) -> Dict[str, Any]:
                argv = build_bridge_argv(command_name, captured_args, arguments)
                return execute_bridge_argv(
                    argv,
                    command_map=cmds,
                    run_commands_fn=run_commands_fn,
                )

            return _handler

        handlers[tool_name] = _make_handler(cmd.name, tuple(collector.args))

    cli_tool, cli_handler = _build_cli_chain_tool(
        command_map=cmds,
        run_commands_fn=run_commands_fn,
    )
    tools.append(cli_tool)
    handlers[cli_tool["name"]] = cli_handler
    return tools, handlers
