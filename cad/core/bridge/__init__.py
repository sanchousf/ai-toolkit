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
)

__all__ = [
    "CollabBridge",
    "DEFAULT_PORT",
    "DEFAULT_HOST",
    "query_status",
    "query_object",
    "send_command",
]

