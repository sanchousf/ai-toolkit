"""
Automatic MCP tool registration for headless CAD Save commands (`cad.save.commands`).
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
_EXCLUDED_DESTS = frozenset({"start_viewer", "progress", "json", "debug", "trace"})


def build_save_argv(
    cmd_name: str,
    captured_args: Sequence[CapturedArg],
    arguments: Mapping[str, Any],
) -> List[str]:
    """Convert MCP tool arguments into a headless ``cad-save`` CLI argv list."""
    argv: List[str] = [cmd_name, "--json", "--no-view", "--no-progress"]
    append_captured_flags_to_argv(argv, captured_args, arguments)
    return argv


def execute_save_argv(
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
    if stdout_text:
        try:
            return json.loads(stdout_text)
        except json.JSONDecodeError:
            pass

    if isinstance(result, bytes):
        return {"size_bytes": len(result), "stdout": stdout_text}
    return {"result": result, "stdout": stdout_text}


def build_save_tools(
    *,
    save_command_map: Optional[Dict[str, Any]] = None,
    save_run_commands_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, ToolHandler]]:
    """Dynamically construct headless MCP tools from ``cad.save.commands.get_command_map()``."""
    from cad.save.commands import get_command_map as get_save_command_map

    cmds = save_command_map if save_command_map is not None else get_save_command_map()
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

        properties = {captured.dest: captured_arg_to_schema(captured) for captured in combined_args}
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
            captured_args: Tuple[CapturedArg, ...],
        ) -> ToolHandler:
            def _handler(arguments: Dict[str, Any]) -> Dict[str, Any]:
                argv = build_save_argv(command_name, captured_args, arguments)
                return execute_save_argv(
                    argv,
                    save_command_map=cmds,
                    save_run_commands_fn=save_run_commands_fn,
                )

            return _handler

        handlers[tool_name] = _make_handler(cmd.name, tuple(combined_args))

    return tools, handlers
