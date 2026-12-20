"""
Execution runner for headless CAD Check CLI commands (`cad-check`).
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, Mapping, Optional, Sequence

from .cli_parser import parse_check_args
from .commands import CheckCommand, CheckContext, get_command_map
from .validator import format_human_summary


def _parse_params_override(raw_params: Sequence[str]) -> Dict[str, Any]:
    params_override: Dict[str, Any] = {}
    for p_str in raw_params:
        if "=" in p_str:
            k, v = p_str.split("=", 1)
            try:
                params_override[k.strip()] = json.loads(v)
            except Exception:
                params_override[k.strip()] = v.strip()
        elif p_str.startswith("{"):
            try:
                params_override.update(json.loads(p_str))
            except Exception:
                pass
    return params_override


def _resolve_command(
    args: argparse.Namespace,
    command_map: Mapping[str, CheckCommand],
) -> CheckCommand:
    explicit = getattr(args, "command", None)
    if explicit:
        handler = command_map.get(explicit)
        if handler is None:
            raise ValueError(f"Unknown check command: '{explicit}'")
        return handler

    if getattr(args, "capabilities", False):
        return command_map["capabilities"]
    if getattr(args, "code", None) or getattr(args, "target", None) == "-":
        return command_map["validate"]
    if getattr(args, "all", False) or (not getattr(args, "target", None) and not getattr(args, "scenes_dir", None)):
        return command_map["all"]
    if getattr(args, "target", None):
        return command_map["validate"]
    return command_map["all"]


def run_commands(
    args: argparse.Namespace,
    command_map: Optional[Mapping[str, CheckCommand]] = None,
) -> int:
    """Execute the resolved `cad-check` command and format output/exit code."""
    commands = command_map if command_map is not None else get_command_map()
    cmd = _resolve_command(args, commands)

    ctx = CheckContext(
        is_debug=bool(getattr(args, "debug", False) or getattr(args, "trace", False)),
        params_override=_parse_params_override(getattr(args, "param", []) or []),
    )

    cmd.execute(args, ctx)

    # Non-validation commands (e.g. capabilities) print their own output and set exit_code
    if cmd.name == "capabilities":
        return ctx.exit_code

    results = ctx.results
    total = len(results)
    passed = sum(1 for r in results if r.success)
    failed = total - passed
    has_warnings = any(len(r.warnings) > 0 for r in results)

    if getattr(args, "json", False):
        output_data = {
            "total_checked": total,
            "passed": passed,
            "failed": failed,
            "has_warnings": has_warnings,
            "results": [r.to_dict() for r in results],
        }
        print(json.dumps(output_data, indent=2))
    else:
        print(f"=== CAD Scene Validator: Checked {total} scene(s) ===")
        for r in results:
            print(format_human_summary(r))
            print()
        print(f"Summary: {passed} passed, {failed} failed.")

    if failed > 0:
        return 1
    if getattr(args, "strict", False) and has_warnings:
        return 1
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for `cad-check`."""
    command_map = get_command_map()
    args = parse_check_args(argv, command_map=command_map)
    from cad.scene.loader import set_sandbox_mode, set_sandbox_strict
    set_sandbox_mode(not bool(getattr(args, "unsafe_no_sandbox", False)))
    set_sandbox_strict(bool(getattr(args, "sandbox_strict", False)))
    return run_commands(args, command_map=command_map)
