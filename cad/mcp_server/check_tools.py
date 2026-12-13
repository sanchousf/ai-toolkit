"""
MCP tool registration for headless CAD scene validation (`cad.check`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .schema import ToolHandler


def _tool_check_scene(arguments: Dict[str, Any]) -> Dict[str, Any]:
    from cad.check import validate_scene
    from cad.scene import load_scene_from_code

    scene = arguments.get("scene")
    code = arguments.get("code")
    if not scene and not code:
        raise ValueError(
            "Provide either 'scene' (file path or scene name) or 'code' (inline Python scene source)."
        )

    bed_spec = arguments.get("bed_spec")
    params_override = arguments.get("params_override")
    check_cavities = bool(arguments.get("check_cavities", False))
    details = bool(arguments.get("details", False))

    source: Any = load_scene_from_code(str(code)) if code else str(scene)
    result = validate_scene(
        source,
        bed_spec=str(bed_spec) if bed_spec else None,
        params_override=params_override if isinstance(params_override, dict) else None,
        check_cavities=check_cavities,
        details=details,
    )
    return result.to_dict()


def build_check_tools() -> Tuple[List[Dict[str, Any]], Dict[str, ToolHandler]]:
    """Build MCP tool definitions and handlers for headless scene validation."""
    tools = [
        {
            "name": "cad_check_scene",
            "description": "Headlessly validate a CAD scene file or inline Python code for watertightness, manifold integrity, bounding box, cavities, and 3D printer bed fit.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scene": {
                        "type": "string",
                        "description": "Path to a .py CAD scene file or registered scene name.",
                    },
                    "code": {
                        "type": "string",
                        "description": "Inline Python source defining a BaseScene subclass (evaluated in memory).",
                    },
                    "bed_spec": {
                        "type": "string",
                        "description": "Optional printer bed preset or dimensions (e.g. 'bambu', 'prusa', '250x210x220').",
                    },
                    "params_override": {
                        "type": "object",
                        "description": "Optional scene parameter overrides.",
                    },
                    "check_cavities": {
                        "type": "boolean",
                        "description": "Whether to run trapped interior cavity analysis.",
                        "default": False,
                    },
                    "details": {
                        "type": "boolean",
                        "description": "Whether to include detailed defect and component topology diagnostics.",
                        "default": False,
                    },
                },
                "additionalProperties": False,
            },
        }
    ]
    handlers: Dict[str, ToolHandler] = {"cad_check_scene": _tool_check_scene}
    return tools, handlers
