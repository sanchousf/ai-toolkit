"""
Dynamic CLI argument parser for headless CAD Check (`cad-check`).

Mirrors :mod:`cad.save.cli_parser`: dynamically discovers command classes from
:mod:`cad.check.commands`, collects shared base-class and command-specific
arguments once per class via ``ArgumentRegistrar``, and supports both explicit
subcommands (``cad-check validate ...``, ``cad-check all ...``,
``cad-check capabilities ...``) and legacy positional/flag invocations
(``cad-check scenes/demo.py --json``, ``cad-check --all --strict``,
``cad-check --capabilities --json``).
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Mapping, Optional, Sequence, Set, Type

from cad.core.bridge.cli_parser import (
    ArgumentConflict,
    ArgumentConflictError,
    ArgumentRegistrar,
)
from cad.version import __version__

from .commands import CheckCommand, get_command_map

GLOBAL_RESERVED_FLAGS: tuple[str, ...] = (
    "-h",
    "--help",
    "-v",
    "-V",
    "--version",
)

CATEGORY_ORDER = ("Validation", "Environment", "General")

EXAMPLES_TEXT = """\
examples:
  # Explicit subcommands
  cad-check validate scenes/parametric_demo.py --json
  cad-check validate --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)" --json
  cad-check all --strict
  cad-check capabilities --json

  # Legacy positional / flag invocations
  cad-check scenes/parametric_demo.py --json
  cad-check --all --strict
  cad-check --capabilities --json
  cad-check scenes/housing.py --cavities --cavity-algorithm manifold --auto-cap --cavity-max-z 16.0
"""


def build_epilog(command_map: Mapping[str, CheckCommand]) -> str:
    """Build grouped CLI help epilog from registered check command metadata."""
    unique_commands: List[CheckCommand] = []
    seen_ids: set[int] = set()
    for cmd in command_map.values():
        if id(cmd) not in seen_ids:
            seen_ids.add(id(cmd))
            unique_commands.append(cmd)

    grouped: Dict[str, List[CheckCommand]] = {}
    for cmd in unique_commands:
        grouped.setdefault(cmd.category, []).append(cmd)

    ordered_categories = list(CATEGORY_ORDER) + [
        cat for cat in sorted(grouped.keys()) if cat not in CATEGORY_ORDER
    ]

    lines: List[str] = ["commands:"]
    for category in ordered_categories:
        cmds = grouped.get(category)
        if not cmds:
            continue
        lines.append(f"  # {category}")
        for cmd in sorted(cmds, key=lambda c: c.name):
            label = cmd.help_label()
            lines.append(f"  {label:<25} {cmd.help}")
        lines.append("")

    lines.append(EXAMPLES_TEXT)
    return "\n".join(lines)


def collect_command_arguments(
    command_map: Mapping[str, CheckCommand],
    reserved_flags: Optional[Sequence[str]] = GLOBAL_RESERVED_FLAGS,
    strict: bool = False,
) -> ArgumentRegistrar:
    """
    Iterate through unique commands in ``command_map`` and collect their CLI arguments.

    Walks each command's MRO so shared base classes (e.g. :class:`CheckCommand` and
    :class:`ValidationCheckCommand`) have their ``register_arguments`` called
    **once** for the whole group of inheriting commands.
    """
    registrar = ArgumentRegistrar(reserved_flags=reserved_flags, strict=strict)
    seen_ids: Set[int] = set()
    unique_cmds: List[CheckCommand] = []
    for cmd in command_map.values():
        if id(cmd) not in seen_ids:
            seen_ids.add(id(cmd))
            unique_cmds.append(cmd)
    unique_cmds.sort(key=lambda c: c.name)

    visited_classes: Set[Type[CheckCommand]] = set()
    for cmd in unique_cmds:
        for base in reversed(type(cmd).__mro__):
            if (
                isinstance(base, type)
                and issubclass(base, CheckCommand)
                and "register_arguments" in base.__dict__
                and base not in visited_classes
            ):
                visited_classes.add(base)
                owner = getattr(base, "name", None) or base.__name__
                registrar.set_owner(str(owner))
                base.register_arguments(registrar)
    return registrar


def build_arg_parser(
    command_map: Optional[Mapping[str, CheckCommand]] = None,
    *,
    strict: bool = False,
) -> argparse.ArgumentParser:
    """Construct the unified ArgumentParser for `cad-check`."""
    commands = command_map if command_map is not None else get_command_map()
    parser = argparse.ArgumentParser(
        prog="cad-check",
        description="Headless 3D CAD Scene Validator & Geometry Health Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=build_epilog(commands),
    )
    parser.add_argument(
        "-v",
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show program's version number and exit.",
    )
    parser.add_argument(
        "positionals",
        nargs="*",
        help="Optional subcommand ('validate', 'all', 'capabilities') and/or target scene path/name.",
    )

    registrar = collect_command_arguments(commands, reserved_flags=GLOBAL_RESERVED_FLAGS, strict=strict)
    registrar.apply_to(parser)
    return parser


def parse_check_args(
    argv: Optional[Sequence[str]] = None,
    command_map: Optional[Mapping[str, CheckCommand]] = None,
) -> argparse.Namespace:
    """Parse `cad-check` CLI arguments, resolving optional leading subcommand vs target path."""
    commands = command_map if command_map is not None else get_command_map()
    parser = build_arg_parser(command_map=commands)
    args = parser.parse_args(list(argv) if argv is not None else None)

    pos = list(getattr(args, "positionals", []) or [])
    args.command = None
    args.target = None

    if pos:
        if pos[0] in commands:
            args.command = pos[0]
            if len(pos) >= 2:
                args.target = pos[1]
        else:
            args.target = pos[0]
    return args
