"""
Agent Skills for CAD.
Provides access to bundled agent skills for AI assistants (Antigravity, Cursor, Claude Code, Gemini CLI).
"""

from .install import (
    install_skill,
    install_all_skills,
    get_skill_dir,
    list_agents,
    list_bundled_skills,
)

__all__ = [
    "install_skill",
    "install_all_skills",
    "get_skill_dir",
    "list_agents",
    "list_bundled_skills",
]

