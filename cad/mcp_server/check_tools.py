"""
Automatic MCP tool registration for headless CAD Check commands (`cad.check.commands`).
"""

from __future__ import annotations

import contextlib
import io
import json
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .schema import (
    CapturedArg,
    CommandArgCollector,
    ToolHandler,
    append_captured_flags_to_argv,
    captured_arg_to_schema,
)

# Flags forced or suppressed when running headless via MCP
_EXCLUDED_DESTS = frozenset({"json", "debug", "trace"})


def build_check_argv(
    cmd_name: str,
    captured_args: Sequence[CapturedArg],
    arguments: Mapping[str, Any],
) -> List[str]:
    """Convert MCP tool arguments into a ``cad-check`` CLI argv list."""
    argv: List[str] = [cmd_name]

    target = arguments.get("target")
    if target is not None:
        argv.append(str(target))

    argv.append("--json")
    append_captured_flags_to_argv(argv, captured_args, arguments)
    return argv


def execute_check_argv(
    argv: Sequence[str],
    *,
    check_command_map: Optional[Dict[str, Any]] = None,
    check_run_commands_fn: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Parse ``cad-check`` CLI argv and execute via ``cad.check.run_commands`` safely."""
    from cad.check.cli_parser import parse_check_args
    from cad.check.commands import get_command_map as get_check_command_map
    from cad.check.runner import run_commands as run_check_commands

    cmds = check_command_map if check_command_map is not None else get_check_command_map()
    runner = check_run_commands_fn if check_run_commands_fn is not None else run_check_commands

    captured_out = io.StringIO()
    captured_err = io.StringIO()
    with contextlib.redirect_stdout(captured_out), contextlib.redirect_stderr(captured_err):
        try:
            parsed = parse_check_args(list(argv), command_map=cmds)
            exit_code = runner(parsed, command_map=cmds)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
            if code != 0:
                err_msg = (captured_err.getvalue() or captured_out.getvalue()).strip()
                raise RuntimeError(
                    err_msg or f"Check command exited with status {code}."
                ) from exc
            exit_code = 0

    stdout_text = captured_out.getvalue().strip()
    if stdout_text:
        try:
            parsed_json = json.loads(stdout_text)
            if isinstance(parsed_json, dict):
                parsed_json.setdefault("exit_code", exit_code)
            return parsed_json
        except json.JSONDecodeError:
            pass

    return {"exit_code": exit_code, "stdout": stdout_text}


def build_check_tools(
    *,
    check_command_map: Optional[Dict[str, Any]] = None,
    check_run_commands_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, ToolHandler]]:
    """Dynamically construct MCP tools from ``cad.check.commands.get_command_map()``."""
    from cad.check.commands import get_command_map as get_check_command_map

    cmds = check_command_map if check_command_map is not None else get_check_command_map()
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
        cmd.register_all_arguments(collector)

        combined_args: List[CapturedArg] = []
        seen_dests: set[str] = set()
        for captured in collector.args:
            if captured.dest in _EXCLUDED_DESTS or captured.dest in seen_dests:
                continue
            seen_dests.add(captured.dest)
            combined_args.append(captured)

        properties: Dict[str, Any] = {}
        if cmd.name == "validate":
            properties["target"] = {
                "type": "string",
                "description": "Path to a scene file (.py), scene name, or directory to validate.",
            }
        for captured in combined_args:
            if captured.dest not in properties:
                properties[captured.dest] = captured_arg_to_schema(captured)

        tool_name = f"cad_check_{cmd.name.replace('-', '_')}"
        desc_parts = [
            f"[Headless Check / {cmd.category}] {cmd.help}"
            if cmd.help
            else f"[Headless Check / {cmd.category}] `cad-check {cmd.name}` command."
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
                argv = build_check_argv(command_name, captured_args, arguments)
                return execute_check_argv(
                    argv,
                    check_command_map=cmds,
                    check_run_commands_fn=check_run_commands_fn,
                )

            return _handler

        handlers[tool_name] = _make_handler(cmd.name, tuple(combined_args))

    return tools, handlers
