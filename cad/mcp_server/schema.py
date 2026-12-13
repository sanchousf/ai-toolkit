"""
Shared argparse-to-JSON-Schema capture and CLI argv builder utilities for CAD MCP tools.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

ToolHandler = Callable[[Dict[str, Any]], Any]


def json_text(data: Any) -> str:
    """Serialize a tool result to formatted JSON text (or pass strings through)."""
    if isinstance(data, str):
        return data
    return json.dumps(data, indent=2, default=str)


@dataclass
class CapturedArg:
    """Metadata captured from a single ``parser.add_argument(...)`` call."""

    flags: Tuple[str, ...]
    dest: str
    primary_flag: str
    action: str
    arg_type: Any
    nargs: Any
    choices: Optional[List[Any]]
    default: Any
    help_text: str


class CommandArgCollector:
    """Lightweight argparse parser stand-in passed to ``register_arguments``."""

    def __init__(self) -> None:
        self.args: List[CapturedArg] = []

    def add_argument_group(self, *_args: Any, **_kwargs: Any) -> "CommandArgCollector":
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
            CapturedArg(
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


def python_type_to_json_type(arg_type: Any) -> str:
    """Map a Python argparse ``type`` callable to a JSON Schema primitive type."""
    if arg_type is int:
        return "integer"
    if arg_type is float:
        return "number"
    if arg_type is bool:
        return "boolean"
    return "string"


def captured_arg_to_schema(arg: CapturedArg) -> Dict[str, Any]:
    """Convert a :class:`CapturedArg` into a JSON Schema property dictionary."""
    schema: Dict[str, Any] = {}
    if arg.action in ("store_true", "store_false"):
        schema["type"] = "boolean"
    elif (
        arg.action == "append"
        or arg.nargs in ("+", "*")
        or (isinstance(arg.nargs, int) and arg.nargs > 1)
    ):
        item_schema: Dict[str, Any] = {"type": python_type_to_json_type(arg.arg_type)}
        if arg.choices is not None:
            item_schema["enum"] = arg.choices
        schema["type"] = "array"
        schema["items"] = item_schema
    else:
        schema["type"] = python_type_to_json_type(arg.arg_type)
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


def append_captured_flags_to_argv(
    argv: List[str],
    captured_args: Sequence[CapturedArg],
    arguments: Mapping[str, Any],
) -> None:
    """Append CLI flags corresponding to ``arguments`` onto ``argv`` in-place."""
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
