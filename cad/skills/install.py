"""
Agent Skill Installer for CAD Tool.
Installs the premade `cad-tool` agent skill into workspace or global agent configurations.
"""

from __future__ import annotations
import os
import shutil
import sys
from pathlib import Path
from typing import Optional, Union


def get_skill_dir() -> Path:
    """Return the directory containing the bundled cad-tool skill."""
    return Path(__file__).resolve().parent / "cad-tool"


def find_workspace_root(start_dir: Optional[Union[str, Path]] = None) -> Path:
    """Find the root of the active workspace by locating .git or .agents directories."""
    cur = Path(start_dir or Path.cwd()).resolve()
    for parent in [cur] + list(cur.parents):
        if (parent / ".git").exists() or (parent / ".agents").exists():
            return parent
    return cur


def install_skill(
    destination: str = "workspace",
    target_path: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Install the bundled cad-tool skill into an agent skills directory.

    Args:
        destination: Target type:
            - 'workspace': Installs to `<workspace_root>/.agents/skills/cad-tool`
            - 'global': Installs to `~/.gemini/config/skills/cad-tool`
            - 'print': Prints the bundled skill path without modifying files
            - custom path string: Installs directly to the specified folder
        target_path: Optional explicit directory path override.

    Returns:
        Path to the installed skill directory.
    """
    source_dir = get_skill_dir()
    if not source_dir.exists():
        raise FileNotFoundError(f"Bundled CAD skill directory not found at: {source_dir}")

    if destination == "print":
        print(str(source_dir))
        return source_dir

    if target_path is not None:
        target = Path(target_path).expanduser().resolve()
    elif destination == "workspace":
        ws_root = find_workspace_root()
        target = ws_root / ".agents" / "skills" / "cad-tool"
    elif destination == "global":
        target = Path.home() / ".gemini" / "config" / "skills" / "cad-tool"
    else:
        # Treat destination as custom directory path
        target = Path(destination).expanduser().resolve()
        if target.name != "cad-tool":
            target = target / "cad-tool"

    # Avoid copying onto itself
    if target.resolve() == source_dir.resolve():
        print(f"[CAD Skill] Skill already present at source: {target}")
        return target

    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_dir, target, dirs_exist_ok=True)
    print(f"[CAD Skill] Successfully installed cad-tool skill to: {target}")
    return target


def main() -> None:
    dest = sys.argv[1] if len(sys.argv) > 1 else "workspace"
    install_skill(destination=dest)


if __name__ == "__main__":
    main()

