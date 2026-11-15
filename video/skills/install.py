"""Agent Skill Installer for Video Toolkit.

Installs bundled `video-*` agent skills (e.g. `video-tool`) into workspace or
global agent configurations.

Supported agent presets
-----------------------
Workspace (project-scoped, tracked in VCS):
  antigravity  ->  <root>/.agents/skills/<folder_name>/
  claude       ->  <root>/.claude/skills/<folder_name>/
  cursor       ->  <root>/.cursor/rules/<folder_name>/
  windsurf     ->  <root>/.windsurf/skills/<folder_name>/
  copilot      ->  <root>/.github/instructions/<folder_name>/

Global (machine-wide, not tracked):
  antigravity  ->  ~/.gemini/config/skills/<folder_name>/
  claude       ->  ~/.claude/skills/<folder_name>/
  cursor       ->  (no file-based global path)
  windsurf     ->  (no file-based global path)
  copilot      ->  (no file-based global path)
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Optional, Union

_AGENT_PATHS: dict[str, tuple[str, Optional[str]]] = {
    "antigravity": (".agents/skills", ".gemini/config/skills"),
    "agy": (".agents/skills", ".gemini/config/skills"),
    "claude": (".claude/skills", ".claude/skills"),
    "cursor": (".cursor/rules", None),
    "windsurf": (".windsurf/skills", None),
    "copilot": (".github/instructions", None),
}

DEFAULT_AGENT = "antigravity"
DEFAULT_FOLDER_NAME = "video-tool"


def list_bundled_skills() -> list[str]:
    """Return all bundled skill names that contain a SKILL.md."""
    skills_root = Path(__file__).resolve().parent
    return sorted(
        d.name for d in skills_root.iterdir() if d.is_dir() and (d / "SKILL.md").exists()
    )


def get_skill_dir(skill_name: str = DEFAULT_FOLDER_NAME) -> Path:
    """Return the directory containing the requested bundled skill."""
    return Path(__file__).resolve().parent / skill_name


def find_workspace_root(start_dir: Optional[Union[str, Path]] = None) -> Path:
    """Find the root of the active workspace by locating .git or .agents directories."""
    cur = Path(start_dir or Path.cwd()).resolve()
    for parent in [cur] + list(cur.parents):
        if (parent / ".git").exists() or (parent / ".agents").exists():
            return parent
    return cur


def list_agents() -> list[str]:
    """Return the canonical agent names (excluding aliases)."""
    return [k for k in _AGENT_PATHS if k != "agy"]


def install_skill(
    destination: str = "workspace",
    target_path: Optional[Union[str, Path]] = None,
    agent: str = DEFAULT_AGENT,
    folder_name: Optional[str] = None,
    skill_name: str = DEFAULT_FOLDER_NAME,
    workspace_root: Optional[Union[str, Path]] = None,
) -> Path:
    """Install a bundled `video-*` skill into an agent skills directory."""
    effective_folder = folder_name or skill_name
    source_dir = get_skill_dir(skill_name)
    if not source_dir.exists():
        raise FileNotFoundError(
            f"Bundled Video skill '{skill_name}' directory not found at: {source_dir}"
        )

    if destination == "print":
        print(str(source_dir))
        return source_dir

    if target_path is not None:
        target = Path(target_path).expanduser().resolve()
    elif destination in ("workspace", "global"):
        agent_key = agent.lower()
        if agent_key not in _AGENT_PATHS:
            known = ", ".join(list_agents())
            raise ValueError(
                f"Unknown agent '{agent}'. Known agents: {known}. "
                "Use target_path= to specify a fully custom directory."
            )

        ws_subdir, global_subdir = _AGENT_PATHS[agent_key]
        if destination == "workspace":
            ws_root = Path(workspace_root).resolve() if workspace_root else find_workspace_root()
            target = ws_root / ws_subdir / effective_folder
        else:
            if global_subdir is None:
                raise ValueError(
                    f"Agent '{agent}' does not support a file-based global install path. "
                    "Use target_path= to specify a custom directory."
                )
            target = Path.home() / global_subdir / effective_folder
    else:
        target = Path(destination).expanduser().resolve()
        if target.name != effective_folder:
            target = target / effective_folder

    if target.resolve() == source_dir.resolve():
        print(f"[Video Skill] Skill already present at source: {target}")
        return target

    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_dir, target, dirs_exist_ok=True)
    print(f"[Video Skill] Successfully installed {skill_name} skill to: {target}")
    return target


def install_all_skills(
    destination: str = "workspace",
    agent: str = DEFAULT_AGENT,
    workspace_root: Optional[Union[str, Path]] = None,
) -> list[Path]:
    """Install all bundled Video skills into the target agent environment."""
    return [
        install_skill(
            destination=destination,
            agent=agent,
            skill_name=sk,
            workspace_root=workspace_root,
        )
        for sk in list_bundled_skills()
    ]


def build_parser(prog: str = "python -m video.skills.install") -> argparse.ArgumentParser:
    """Build the argument parser for the skill installer."""
    from video import __version__

    parser = argparse.ArgumentParser(
        prog=prog,
        description="Install bundled Video agent skills.",
    )
    parser.add_argument(
        "-v",
        "-V",
        "--version",
        action="version",
        version=f"video-skill-installer {__version__}",
    )
    parser.add_argument(
        "destination",
        nargs="?",
        default="workspace",
        help="Where to install: 'workspace' (default), 'global', 'print', or a custom directory path.",
    )
    parser.add_argument(
        "--agent",
        "-a",
        default=DEFAULT_AGENT,
        choices=list_agents(),
        help=f"Target AI agent convention (default: {DEFAULT_AGENT}).",
    )
    parser.add_argument(
        "--skill",
        "-s",
        default=DEFAULT_FOLDER_NAME,
        choices=list_bundled_skills(),
        help=f"Specific bundled skill to install (default: {DEFAULT_FOLDER_NAME}).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Install all bundled Video skills simultaneously.",
    )
    parser.add_argument(
        "--folder-name",
        "-n",
        default=None,
        dest="folder_name",
        help="Skill sub-folder override name.",
    )
    parser.add_argument(
        "--target-path",
        "-t",
        default=None,
        dest="target_path",
        help="Fully custom install path (overrides --agent and destination logic).",
    )
    parser.add_argument(
        "--list-agents",
        action="store_true",
        help="Print the list of supported agent names and exit.",
    )
    parser.add_argument(
        "--list-skills",
        action="store_true",
        help="Print the list of bundled Video skills and exit.",
    )
    return parser


def main(args_list: Optional[list[str]] = None) -> int:
    """CLI entry point for installing bundled Video skills."""
    parser = build_parser()
    args = parser.parse_args(args_list)

    if args.list_skills:
        for sk in list_bundled_skills():
            print(f"  * {sk}")
        return 0

    if args.list_agents:
        for name in list_agents():
            ws, gl = _AGENT_PATHS[name]
            gl_str = f"~/{gl}/<folder>" if gl else "(no file-based global)"
            print(f"  {name:<14} workspace: <root>/{ws}/<folder>  |  global: {gl_str}")
        return 0

    if args.all:
        install_all_skills(destination=args.destination, agent=args.agent)
    else:
        install_skill(
            destination=args.destination,
            target_path=args.target_path,
            agent=args.agent,
            folder_name=args.folder_name,
            skill_name=args.skill,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
