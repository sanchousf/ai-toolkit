"""
Dynamic CLI argument parser for headless CAD Save (`cad-save`).

Mirrors :mod:`cad.core.bridge.cli_parser`: dynamically discovers command classes
from :mod:`cad.save.commands`, collects shared base-class and command-specific
arguments once per class via ``ArgumentRegistrar``, and supports both explicit
subcommands (``cad-save export ...``, ``cad-save preview ...``,
``cad-save analyze ...``, ``cad-save scenes ...``) and legacy flag-driven
invocations (``cad-save -s my_scene -o out.stl -i preview.png``).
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

from .commands import SaveCommand, get_command_map

GLOBAL_RESERVED_FLAGS: tuple[str, ...] = (
    "-h",
    "--help",
    "-v",
    "-V",
    "--version",
)

CATEGORY_ORDER = ("Discovery", "Export", "Rendering", "Analysis", "General")

EXAMPLES_TEXT = """\
examples:
  # Explicit subcommands
  cad-save scenes --json
  cad-save export -s assembly_demo -o output/model.stl --merge
  cad-save preview -s my_scene -i preview.png --views front,side,iso --xray-bones
  cad-save analyze -s my_scene --printer-bed bambu --json

  # Save to memory and return/stream bytes without writing to disk
  cad-save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" --memory --format stl
  cad-save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" -o - > model.stl
  cad-save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" --memory --json

  # Combined legacy flags (runs analyze + export + preview in one pass)
  cad-save -s my_scene -o output/model.stl -i preview.png --analyze-print
"""


def build_epilog(command_map: Mapping[str, SaveCommand]) -> str:
    """Build grouped CLI help epilog from registered save command metadata."""
    unique_commands: List[SaveCommand] = []
    seen_ids: set[int] = set()
    for cmd in command_map.values():
        if id(cmd) not in seen_ids:
            seen_ids.add(id(cmd))
            unique_commands.append(cmd)

    grouped: Dict[str, List[SaveCommand]] = {}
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
    command_map: Mapping[str, SaveCommand],
    reserved_flags: Optional[Sequence[str]] = GLOBAL_RESERVED_FLAGS,
    strict: bool = False,
) -> ArgumentRegistrar:
    """
    Iterate through unique commands in ``command_map`` and collect their CLI arguments.

    Walks each command's MRO so shared base classes (e.g. :class:`SaveCommand` and
    :class:`ModelSaveCommand`) have their ``register_arguments`` called **once**
    for the whole group of inheriting commands.
    """
    registrar = ArgumentRegistrar(reserved_flags=reserved_flags, strict=strict)
    seen_ids: Set[int] = set()
    unique_cmds: List[SaveCommand] = []
    for cmd in command_map.values():
        if id(cmd) not in seen_ids:
            seen_ids.add(id(cmd))
            unique_cmds.append(cmd)
    unique_cmds.sort(key=lambda c: c.name)

    visited_classes: Set[Type[SaveCommand]] = set()
    for cmd in unique_cmds:
        for base in reversed(type(cmd).__mro__):
            if (
                isinstance(base, type)
                and issubclass(base, SaveCommand)
                and "register_arguments" in base.__dict__
                and base not in visited_classes
            ):
                visited_classes.add(base)
                owner = getattr(base, "name", None) or base.__name__
                registrar.set_owner(str(owner))
                base.register_arguments(registrar)
    return registrar


def build_arg_parser(
    command_map: Optional[Mapping[str, SaveCommand]] = None,
    *,
    strict: bool = False,
) -> argparse.ArgumentParser:
    """Construct the unified ArgumentParser for `cad-save`."""
    commands = command_map if command_map is not None else get_command_map()
    parser = argparse.ArgumentParser(
        prog="cad-save",
        description="3D CAD Toolkit CLI: Headless Scene Exporter, Snapshot Generator & Analyzer",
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
        "command",
        nargs="?",
        default=None,
        choices=sorted(commands.keys()),
        help="Optional explicit subcommand (e.g. 'export', 'preview', 'analyze', 'scenes').",
    )

    # Dynamically collect base-class and command-specific arguments once per class
    registrar = collect_command_arguments(commands, reserved_flags=GLOBAL_RESERVED_FLAGS, strict=strict)
    registrar.apply_to(parser)

    return parser


def parse_save_args(
    argv: Optional[Sequence[str]] = None,
    command_map: Optional[Mapping[str, SaveCommand]] = None,
) -> argparse.Namespace:
    """Parse `cad-save` CLI arguments (supports optional leading subcommand or legacy flags)."""
    commands = command_map if command_map is not None else get_command_map()
    parser = build_arg_parser(command_map=commands)
    return parser.parse_args(list(argv) if argv is not None else None)
