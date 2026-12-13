"""
AI-Toolkit 3D CAD Model Context Protocol (MCP) stdio server package (`cad.mcp_server`).

Entrypoints:
    - ``sanchousf-ai-toolkit-cad`` (for ``uvx sanchousf-ai-toolkit-cad``)
    - ``cad-mcp``
    - ``python -m cad.mcp_server``
"""

from __future__ import annotations

from .bridge_tools import build_bridge_tools
from .check_tools import build_check_tools
from .save_tools import build_save_tools
from .schema import CapturedArg, CommandArgCollector, ToolHandler
from .server import (
    DEFAULT_PROTOCOL_VERSION,
    SERVER_NAME,
    SUPPORTED_PROTOCOL_VERSIONS,
    CadMCPServer,
    main,
)
from .skill_tools import build_skill_tools, list_skill_resources, read_skill_resource
from .viewer_tools import build_viewer_tools

__all__ = [
    "SERVER_NAME",
    "DEFAULT_PROTOCOL_VERSION",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "CadMCPServer",
    "main",
    "CapturedArg",
    "CommandArgCollector",
    "ToolHandler",
    "build_bridge_tools",
    "build_save_tools",
    "build_check_tools",
    "build_viewer_tools",
    "build_skill_tools",
    "list_skill_resources",
    "read_skill_resource",
]
