"""
CLI argument parser for CollabBridge (`cad-bridge`).

Dynamically populates valid commands and grouped help text from the discovered
command classes in :mod:`cad.core.bridge.commands`. Supports running either a
single command or a sequence of commands separated by ``--then``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from cad.version import __version__

from .commands import BridgeCommand, get_command_map

logger = logging.getLogger(__name__)

GLOBAL_RESERVED_FLAGS: Tuple[str, ...] = (
    "-h",
    "--help",
    "-v",
    "-V",
    "--version",
    "--json",
    "-p",
    "--port",
    "--config-dir",
    "--config",
)


class ArgumentConflictError(ValueError):
    """Raised in strict mode when bridge commands register incompatible CLI definitions for the same flag."""


@dataclass(frozen=True)
class ArgumentConflict:
    """Structured record describing a skipped CLI argument collision."""

    command: str
    flags: Tuple[str, ...]
    existing_owners: Tuple[str, ...]
    reason: str
    message: str


@dataclass
class _RegisteredArg:
    flags: List[str]
    kwargs: Dict[str, Any]
    owners: List[str] = field(default_factory=list)
    helps: List[str] = field(default_factory=list)


def _infer_dest(flags: Sequence[str], kwargs: Mapping[str, Any]) -> str:
    if "dest" in kwargs and kwargs["dest"] is not None:
        return str(kwargs["dest"])
    long_flags = [f for f in flags if f.startswith("--")]
    chosen = long_flags[0] if long_flags else flags[0]
    return chosen.lstrip("-").replace("-", "_")


def _normalized_type(action: str, typ: Any) -> Any:
    if action == "store" and (typ is None or typ is str):
        return str
    return typ


class ArgumentRegistrar:
    """
    Collects optional CLI arguments from multiple ``BridgeCommand`` classes.

    - Compatible shared flags across commands are merged automatically.
    - Incompatible collisions are logged and recorded in :attr:`conflicts` while
      skipping only the conflicting registration so the rest of the CLI stays usable.
    """

    def __init__(
        self,
        reserved_flags: Optional[Sequence[str]] = None,
        strict: bool = False,
    ) -> None:
        self._specs: List[_RegisteredArg] = []
        self._flag_to_spec: Dict[str, _RegisteredArg] = {}
        self._reserved_flags: Set[str] = set(reserved_flags or ())
        self._conflicts: List[ArgumentConflict] = []
        self._strict: bool = bool(strict)
        self._current_owner: str = "<unknown>"

    @property
    def conflicts(self) -> List[ArgumentConflict]:
        """Return a copy of all argument conflicts recorded during collection."""
        return list(self._conflicts)

    @property
    def has_conflicts(self) -> bool:
        """Return True if any argument conflicts were recorded."""
        return len(self._conflicts) > 0

    def raise_for_conflicts(self) -> None:
        """Raise ArgumentConflictError if any conflicts were recorded."""
        if self._conflicts:
            joined = "\n  - ".join(c.message for c in self._conflicts)
            raise ArgumentConflictError(f"Bridge CLI argument conflicts detected:\n  - {joined}")

    def _record_conflict(
        self,
        flags: Sequence[str],
        existing_owners: Sequence[str],
        reason: str,
        message: str,
    ) -> None:
        conflict = ArgumentConflict(
            command=self._current_owner,
            flags=tuple(str(f) for f in flags),
            existing_owners=tuple(str(o) for o in existing_owners),
            reason=reason,
            message=message,
        )
        self._conflicts.append(conflict)
        logger.error("[CollabBridge CLI] %s", message)
        if self._strict:
            raise ArgumentConflictError(message)

    def set_owner(self, command_name: str) -> None:
        self._current_owner = command_name

    def add_argument_group(self, *_args: Any, **_kwargs: Any) -> "ArgumentRegistrar":
        """Accept argparse argument-group calls transparently during collection."""
        return self

    def add_argument(self, *flags: str, **kwargs: Any) -> None:
        if not flags or not all(isinstance(f, str) and f.startswith("-") for f in flags):
            self._record_conflict(
                flags=flags,
                existing_owners=(),
                reason="invalid_flag",
                message=(
                    f"Skipping invalid argument {flags!r} for command '{self._current_owner}': "
                    "optional flags must start with '-'."
                ),
            )
            return

        for flag in flags:
            if flag in self._reserved_flags:
                self._record_conflict(
                    flags=flags,
                    existing_owners=("<global>",),
                    reason="reserved_global_flag",
                    message=(
                        f"Skipping argument {flags!r} for command '{self._current_owner}': "
                        f"collides with reserved global flag '{flag}'."
                    ),
                )
                return

        matched_specs: List[_RegisteredArg] = []
        for flag in flags:
            spec = self._flag_to_spec.get(flag)
            if spec is not None and spec not in matched_specs:
                matched_specs.append(spec)

        if len(matched_specs) > 1:
            owners = sorted({o for s in matched_specs for o in s.owners})
            self._record_conflict(
                flags=flags,
                existing_owners=owners,
                reason="cross_spec_alias_collision",
                message=(
                    f"Skipping argument {flags!r} for command '{self._current_owner}': "
                    f"aliases collide across multiple distinct argument definitions owned by {owners}."
                ),
            )
            return

        if not matched_specs:
            help_text = kwargs.pop("help", None)
            spec = _RegisteredArg(
                flags=list(flags),
                kwargs=dict(kwargs),
                owners=[self._current_owner],
                helps=[str(help_text)] if help_text else [],
            )
            self._specs.append(spec)
            for flag in flags:
                self._flag_to_spec[flag] = spec
            return

        # Merge with existing spec after verifying compatibility
        existing = matched_specs[0]
        new_kwargs = dict(kwargs)
        new_help = new_kwargs.pop("help", None)

        ex_action = existing.kwargs.get("action", "store")
        nw_action = new_kwargs.get("action", "store")
        ex_dest = _infer_dest(existing.flags, existing.kwargs)
        nw_dest = _infer_dest(flags, new_kwargs)
        ex_type = _normalized_type(ex_action, existing.kwargs.get("type"))
        nw_type = _normalized_type(nw_action, new_kwargs.get("type"))
        ex_nargs = existing.kwargs.get("nargs")
        nw_nargs = new_kwargs.get("nargs")
        ex_default = existing.kwargs.get("default", argparse.SUPPRESS if ex_action in ("store_true", "store_false") else None)
        nw_default = new_kwargs.get("default", argparse.SUPPRESS if nw_action in ("store_true", "store_false") else None)

        conflicts: List[str] = []
        if ex_dest != nw_dest:
            conflicts.append(f"dest ({ex_dest!r} vs {nw_dest!r})")
        if ex_action != nw_action:
            conflicts.append(f"action ({ex_action!r} vs {nw_action!r})")
        if ex_type != nw_type:
            conflicts.append(f"type ({ex_type!r} vs {nw_type!r})")
        if ex_nargs != nw_nargs:
            conflicts.append(f"nargs ({ex_nargs!r} vs {nw_nargs!r})")
        if ex_default != nw_default:
            conflicts.append(f"default ({ex_default!r} vs {nw_default!r})")

        if conflicts:
            reason = ", ".join(conflicts)
            self._record_conflict(
                flags=flags,
                existing_owners=existing.owners,
                reason=reason,
                message=(
                    f"Skipping conflicting argument {flags!r} for command '{self._current_owner}' "
                    f"(conflicts with {existing.owners}: {reason})."
                ),
            )
            return

        # Merge compatible choices (union if both constrained, unconstrained if either is None)
        ex_choices = existing.kwargs.get("choices")
        nw_choices = new_kwargs.get("choices")
        if ex_choices is not None and nw_choices is not None:
            merged_choices = list(ex_choices)
            for c in nw_choices:
                if c not in merged_choices:
                    merged_choices.append(c)
            existing.kwargs["choices"] = merged_choices
        elif ex_choices is not None and nw_choices is None:
            existing.kwargs.pop("choices", None)

        # Merge any newly introduced flag aliases
        for flag in flags:
            if flag not in existing.flags:
                existing.flags.append(flag)
            self._flag_to_spec[flag] = existing

        if self._current_owner not in existing.owners:
            existing.owners.append(self._current_owner)
        if new_help and str(new_help) not in existing.helps:
            existing.helps.append(str(new_help))

    def apply_to(self, parser: argparse.ArgumentParser) -> None:
        """Apply all collected and merged arguments to the target ArgumentParser."""
        for spec in self._specs:
            call_kwargs = dict(spec.kwargs)
            if spec.helps:
                if len(spec.helps) == 1:
                    help_str = spec.helps[0]
                else:
                    help_str = " / ".join(spec.helps)
                if len(spec.owners) > 1:
                    help_str = f"{help_str} [{', '.join(spec.owners)}]"
                call_kwargs["help"] = help_str
            parser.add_argument(*spec.flags, **call_kwargs)


def collect_command_arguments(
    command_map: Mapping[str, BridgeCommand],
    reserved_flags: Optional[Sequence[str]] = GLOBAL_RESERVED_FLAGS,
    strict: bool = False,
) -> ArgumentRegistrar:
    """Iterate through unique commands in ``command_map`` and collect their CLI arguments."""
    registrar = ArgumentRegistrar(reserved_flags=reserved_flags, strict=strict)
    seen_ids: Set[int] = set()
    # Deterministic ordering by primary command name
    unique_cmds: List[BridgeCommand] = []
    for cmd in command_map.values():
        if id(cmd) not in seen_ids:
            seen_ids.add(id(cmd))
            unique_cmds.append(cmd)
    unique_cmds.sort(key=lambda c: c.name)

    for cmd in unique_cmds:
        registrar.set_owner(cmd.name)
        cmd.register_arguments(registrar)
    return registrar

BATCH_SEPARATOR = "--then"
DEFAULT_BRIDGE_PORT = 8765

CATEGORY_ORDER: Sequence[str] = (
    "Scene & In-Memory Code Management",
    "Status & Diagnostics",
    "Interaction & Transform",
    "3D Scratchpad & Annotations",
    "Analysis & Operations",
)

EXAMPLES_TEXT = """\
examples:
  # Create a new in-memory scene tab
  cad-bridge new-scene "My Animated Part"

  # Push in-memory Python code into the active viewer (zero files created)
  cad-bridge push-code "from cad.scene import CylinderModel; model = CylinderModel(10, 30)" my_part

  # Push code from stdin
  cat scene.py | cad-bridge push-code - my_part

  # Read active scene's source code
  cad-bridge code

  # Toggle cross-section clipping plane
  cad-bridge section Z 5.0
  cad-bridge section X 0.0 --flip
  cad-bridge section clear

  # Solidify cavity / plug hollow space
  cad-bridge solidify
  cad-bridge plug "Housing_Assembly" --plug-only

  # Switch between scenes (both on-disk and in-memory)
  cad-bridge scene "in_memory_scene"
  cad-bridge scene "parametric_demo"

  # Chain multiple commands in a single invocation
  cad-bridge select Box --then translate 10,0,0 --then camera reset
"""


def build_epilog(command_map: Mapping[str, BridgeCommand]) -> str:
    """Build grouped CLI help epilog from registered command metadata."""
    unique_commands: List[BridgeCommand] = []
    seen_ids: set[int] = set()
    for cmd in command_map.values():
        if id(cmd) not in seen_ids:
            seen_ids.add(id(cmd))
            unique_commands.append(cmd)

    grouped: Dict[str, List[BridgeCommand]] = {}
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


def build_parser(
    command_map: Optional[Mapping[str, BridgeCommand]] = None,
    default_port: int = DEFAULT_BRIDGE_PORT,
) -> argparse.ArgumentParser:
    """Construct the ArgumentParser for CollabBridge CLI commands."""
    commands = command_map if command_map is not None else get_command_map()
    parser = argparse.ArgumentParser(
        prog="cad-bridge",
        description="CollabBridge CLI: Query & Control Running 3D CAD Viewer",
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
        choices=sorted(commands.keys()),
        help="Action to perform (chain multiple commands with '--then')",
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Target scene name, object name, tool mode, or command parameter",
    )
    parser.add_argument(
        "value",
        nargs="?",
        default=None,
        help="Secondary parameter (e.g. delta [x,y,z], factor, or radius)",
    )
    parser.add_argument("--json", action="store_true", help="Output raw JSON response")

    # Dynamically collect command-specific arguments (merging compatible shared flags;
    # incompatible collisions are logged and skipped without breaking the rest of the CLI)
    registrar = collect_command_arguments(commands, reserved_flags=GLOBAL_RESERVED_FLAGS)
    registrar.apply_to(parser)

    parser.add_argument(
        "-p",
        "--port",
        type=int,
        default=None,
        help=f"Bridge HTTP port (default: from config or {default_port})",
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default=None,
        help="Directory containing CAD workspace configuration",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to CAD configuration file (.cadrc, .json, .toml)",
    )
    return parser


def _split_command_batches(raw_args: Sequence[str], separator: str = BATCH_SEPARATOR) -> List[List[str]]:
    """Split raw argv tokens into command segments delimited by ``separator``."""
    batches: List[List[str]] = []
    current: List[str] = []
    for token in raw_args:
        if token == separator:
            batches.append(current)
            current = []
        else:
            current.append(token)
    batches.append(current)
    return batches


def parse_bridge_args(
    argv: Optional[Sequence[str]] = None,
    command_map: Optional[Mapping[str, BridgeCommand]] = None,
    default_port: int = DEFAULT_BRIDGE_PORT,
) -> List[argparse.Namespace]:
    """
    Parse CLI arguments into a list of parsed command namespaces.

    Single-command invocations return a 1-element list. Multi-command batches
    separated by ``--then`` return one Namespace per command, inheriting
    connection/config options (``--port``, ``--config-dir``, ``--config``)
    from the first command unless explicitly overridden.
    """
    parser = build_parser(command_map=command_map, default_port=default_port)
    raw_args = list(sys.argv[1:] if argv is None else argv)

    if BATCH_SEPARATOR not in raw_args:
        return [parser.parse_args(raw_args)]

    segments = _split_command_batches(raw_args, separator=BATCH_SEPARATOR)
    if any(len(seg) == 0 for seg in segments):
        parser.error(f"Empty command segment around '{BATCH_SEPARATOR}'")

    parsed_list = [parser.parse_args(seg) for seg in segments]

    first = parsed_list[0]
    for ns in parsed_list[1:]:
        if ns.port is None:
            ns.port = first.port
        if ns.config_dir is None:
            ns.config_dir = first.config_dir
        if ns.config is None:
            ns.config = first.config

    return parsed_list


__all__ = [
    "ArgumentConflict",
    "ArgumentConflictError",
    "ArgumentRegistrar",
    "BATCH_SEPARATOR",
    "CATEGORY_ORDER",
    "GLOBAL_RESERVED_FLAGS",
    "build_epilog",
    "build_parser",
    "collect_command_arguments",
    "parse_bridge_args",
]
