"""
Headless CAD Save package (`cad.save`).

Provides the Python API (:func:`save_scene`, :func:`save_to_memory`), runtime
command discovery (:func:`get_command_map`), CLI argument parsing
(:func:`build_arg_parser`, :func:`parse_save_args`), and execution runner
(:func:`run_commands`, :func:`main`).
"""

from __future__ import annotations

from .api import (
    WORKSPACE_ROOT,
    parse_color,
    parse_floats,
    parse_resolution,
    save_scene,
    save_to_memory,
)
from .cli_parser import build_arg_parser, parse_save_args
from .commands import SaveCommand, SaveContext, build_command_map, discover_command_classes, get_command_map
from .runner import main, run_commands

__all__ = [
    "WORKSPACE_ROOT",
    "SaveCommand",
    "SaveContext",
    "discover_command_classes",
    "build_command_map",
    "get_command_map",
    "build_arg_parser",
    "parse_save_args",
    "run_commands",
    "main",
    "save_scene",
    "save_to_memory",
    "parse_resolution",
    "parse_floats",
    "parse_color",
]
