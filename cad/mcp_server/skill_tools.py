"""
MCP tools and resources for bundled CAD AI agent skills (`cad/skills/*/SKILL.md`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from cad.skills.install import get_skill_dir, list_bundled_skills

from .schema import ToolHandler


def list_skill_resources() -> List[Dict[str, Any]]:
    """Return MCP resource descriptors for all bundled CAD skills."""
    return [
        {
            "uri": f"skill://{skill_name}",
            "name": skill_name,
            "description": f"Bundled AI-Toolkit CAD skill guide ({skill_name}/SKILL.md)",
            "mimeType": "text/markdown",
        }
        for skill_name in list_bundled_skills()
    ]


def read_skill_resource(uri: str) -> Dict[str, Any]:
    """Read a bundled ``skill://<name>`` Markdown resource."""
    if not uri.startswith("skill://"):
        raise ValueError(f"Unsupported resource URI: {uri}")
    skill_name = uri[len("skill://") :].strip("/")
    if skill_name not in list_bundled_skills():
        raise FileNotFoundError(f"Unknown bundled CAD skill: {skill_name}")
    skill_md = get_skill_dir(skill_name) / "SKILL.md"
    text = skill_md.read_text(encoding="utf-8")
    return {
        "contents": [
            {
                "uri": uri,
                "mimeType": "text/markdown",
                "text": text,
            }
        ]
    }


def _tool_list_skills(_arguments: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "skills": [
            {
                "name": name,
                "uri": f"skill://{name}",
                "path": str(get_skill_dir(name) / "SKILL.md"),
            }
            for name in list_bundled_skills()
        ]
    }


def build_skill_tools() -> Tuple[List[Dict[str, Any]], Dict[str, ToolHandler]]:
    """Build MCP tool definitions and handlers for bundled skill discovery."""
    tools = [
        {
            "name": "cad_list_skills",
            "description": "List all bundled CAD AI agent skills and their `skill://` MCP resource URIs.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        }
    ]
    handlers: Dict[str, ToolHandler] = {"cad_list_skills": _tool_list_skills}
    return tools, handlers
