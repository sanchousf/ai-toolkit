"""
Core Collaborative AI Bridge Subpackage.
Provides embedded HTTP REST server and CLI tools for AI pair-programming and real-time CAD inspection.
"""

from .bridge import (
    CollabBridge,
    DEFAULT_PORT,
    DEFAULT_HOST,
    query_status,
    query_object,
    send_command,
    run_commands,
)
from .cli_parser import build_parser, parse_bridge_args
from .commands import BridgeCommand, CommandContext, get_command_map

__all__ = [
    "CollabBridge",
    "DEFAULT_PORT",
    "DEFAULT_HOST",
    "query_status",
    "query_object",
    "send_command",
    "run_commands",
    "build_parser",
    "parse_bridge_args",
    "BridgeCommand",
    "CommandContext",
    "get_command_map",
]

