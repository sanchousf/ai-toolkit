"""Modular 3D CAD Viewer package (window, properties panels, scene lifecycle, CLI)."""

from __future__ import annotations

from .app import SceneViewerApp
from .cli import (
    build_arg_parser,
    dispatch_subcommand,
    handle_skill_commands,
    resolve_cli_launch_options,
)
from .icons import get_object_icon

__all__ = [
    "SceneViewerApp",
    "get_object_icon",
    "build_arg_parser",
    "dispatch_subcommand",
    "handle_skill_commands",
    "resolve_cli_launch_options",
]
