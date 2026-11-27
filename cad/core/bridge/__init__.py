"""
Core Collaborative AI Bridge Subpackage.
Provides embedded HTTP REST server and CLI tools for AI pair-programming and real-time CAD inspection.
"""

from .actions import BridgeAction, get_action_map
from .bridge import (
    query_status,
    query_object,
    send_command,
    run_commands,
)
from .cli_parser import build_parser, parse_bridge_args
from .collab_bridge import CollabBridge, DEFAULT_HOST, DEFAULT_PORT
from .commands import BridgeCommand, CommandContext, get_command_map
from .request_handler import BridgeRequestHandler
from .requests import BridgeRequest, RequestContext, RequestRouter, get_request_router

__all__ = [
    "CollabBridge",
    "BridgeRequestHandler",
    "DEFAULT_PORT",
    "DEFAULT_HOST",
    "query_status",
    "query_object",
    "send_command",
    "run_commands",
    "build_parser",
    "parse_bridge_args",
    "BridgeAction",
    "get_action_map",
    "BridgeCommand",
    "CommandContext",
    "get_command_map",
    "BridgeRequest",
    "RequestContext",
    "RequestRouter",
    "get_request_router",
]

