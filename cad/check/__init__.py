"""
Headless CAD Check package (`cad.check`).

Provides the Python validation API (:func:`validate_scene`, :func:`validate_all_scenes`,
:class:`GeometryHealth`, :class:`SceneValidationResult`, :func:`format_human_summary`),
runtime command discovery (:func:`get_command_map`), CLI parsing
(:func:`build_arg_parser`, :func:`parse_check_args`), and execution runner
(:func:`run_commands`, :func:`main`).
"""

from __future__ import annotations

from .cli_parser import (
    GLOBAL_RESERVED_FLAGS,
    ArgumentConflict,
    ArgumentConflictError,
    ArgumentRegistrar,
    build_arg_parser,
    collect_command_arguments,
    parse_check_args,
)
from .commands import (
    CheckCommand,
    CheckContext,
    ValidationCheckCommand,
    build_command_map,
    discover_command_classes,
    get_command_map,
)
from .runner import main, run_commands
from .validator import (
    WORKSPACE_ROOT,
    GeometryHealth,
    SceneValidationResult,
    format_human_summary,
    validate_all_scenes,
    validate_scene,
)

__all__ = [
    "WORKSPACE_ROOT",
    "GeometryHealth",
    "SceneValidationResult",
    "validate_scene",
    "validate_all_scenes",
    "format_human_summary",
    "CheckCommand",
    "ValidationCheckCommand",
    "CheckContext",
    "discover_command_classes",
    "build_command_map",
    "get_command_map",
    "GLOBAL_RESERVED_FLAGS",
    "ArgumentConflict",
    "ArgumentConflictError",
    "ArgumentRegistrar",
    "collect_command_arguments",
    "build_arg_parser",
    "parse_check_args",
    "run_commands",
    "main",
]
