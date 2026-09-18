"""
Agent Skills for CAD.
Provides access to bundled agent skills for AI assistants (Antigravity, Cursor, Claude Code, Gemini CLI).
"""

from .install import install_skill, get_skill_dir

__all__ = [
    "install_skill",
    "get_skill_dir",
]

