"""Bundled AI agent skills and installer for the Video toolkit."""

from video.skills.install import (
    find_workspace_root,
    get_skill_dir,
    install_all_skills,
    install_skill,
    list_agents,
    list_bundled_skills,
)

__all__ = [
    "find_workspace_root",
    "get_skill_dir",
    "install_all_skills",
    "install_skill",
    "list_agents",
    "list_bundled_skills",
]
