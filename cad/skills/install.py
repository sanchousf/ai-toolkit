"""
Agent Skill Installer for CAD Tool.
Installs the premade `cad-tool` agent skill into workspace or global agent configurations.

Supported agent presets
-----------------------
Workspace (project-scoped, tracked in VCS):
  antigravity  ->  <root>/.agents/skills/<folder_name>/
  claude       ->  <root>/.claude/skills/<folder_name>/
  cursor       ->  <root>/.cursor/rules/<folder_name>/      (Cursor uses .mdc rules)
  windsurf     ->  <root>/.windsurf/skills/<folder_name>/   (also accepts .agents/ as primary)
  copilot      ->  <root>/.github/instructions/<folder_name>/

Global (machine-wide, not tracked):
  antigravity  ->  ~/.gemini/config/skills/<folder_name>/
  claude       ->  ~/.claude/skills/<folder_name>/
  cursor       ->  (no file-based global path; stored in Cursor account settings — raises error)
  windsurf     ->  (no file-based global path; stored in Windsurf settings — raises error)
  copilot      ->  (no file-based global path; stored in GitHub settings — raises error)
"""

from __future__ import annotations
import os
import shutil
import sys
from pathlib import Path
from typing import Optional, Union


# ---------------------------------------------------------------------------
# Known agent configurations
# ---------------------------------------------------------------------------

# (workspace_subfolder, global_home_subfolder | None)
# None means the agent has no local file-based global path.
_AGENT_PATHS: dict[str, tuple[str, Optional[str]]] = {
    "antigravity": (".agents/skills",      ".gemini/config/skills"),
    "agy":         (".agents/skills",      ".gemini/config/skills"),  # alias
    "claude":      (".claude/skills",      ".claude/skills"),
    "cursor":      (".cursor/rules",       None),
    "windsurf":    (".windsurf/skills",    None),
    "copilot":     (".github/instructions", None),
}

DEFAULT_AGENT = "antigravity"
DEFAULT_FOLDER_NAME = "cad-tool"


def list_bundled_skills() -> list[str]:
    """Return all bundled skill names that contain a SKILL.md."""
    skills_root = Path(__file__).resolve().parent
    return sorted([
        d.name for d in skills_root.iterdir()
        if d.is_dir() and (d / "SKILL.md").exists()
    ])


def get_skill_dir(skill_name: str = "cad-tool") -> Path:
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
) -> Path:
    """
    Install the bundled cad-tool skill into an agent skills directory.

    Args:
        destination:
            - ``'workspace'``:  Install to the workspace-scoped path for *agent*.
            - ``'global'``:     Install to the machine-global path for *agent*.
            - ``'print'``:      Print the bundled skill path without modifying files.
            - Any other string: Treated as a custom directory path (agent is ignored).

        target_path:
            Optional explicit directory path override.  When provided, *destination*
            and *agent* workspace/global resolution are skipped entirely.

        agent:
            Which AI agent's convention to use.  Recognised values::

                antigravity  (default)  .agents/skills/   |  ~/.gemini/config/skills/
                claude                  .claude/skills/   |  ~/.claude/skills/
                cursor                  .cursor/rules/    |  (no file-based global)
                windsurf                .windsurf/skills/ |  (no file-based global)
                copilot                 .github/instructions/ | (no file-based global)

        folder_name:
            Name of the skill sub-folder that is created inside the agent's skills
            directory.  Defaults to ``'cad-tool'``.  Useful when an organisation
            wants a different name (e.g. ``'my-company-cad'``).

    Returns:
        :class:`~pathlib.Path` to the installed skill directory.

    Examples::

        # Install for Antigravity into current workspace (default)
        install_skill()

        # Install for Claude Code into current workspace
        install_skill(agent="claude")

        # Install machine-globally for Antigravity
        install_skill(destination="global")

        # Install for Claude globally under a custom folder name
        install_skill(destination="global", agent="claude", folder_name="my-cad-skill")

        # Install to a completely custom path
        install_skill(target_path="/some/custom/dir/cad-tool")
    """
    effective_folder = folder_name or skill_name
    source_dir = get_skill_dir(skill_name)
    if not source_dir.exists():
        raise FileNotFoundError(f"Bundled CAD skill '{skill_name}' directory not found at: {source_dir}")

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
            ws_root = find_workspace_root()
            target = ws_root / ws_subdir / effective_folder
        else:  # global
            if global_subdir is None:
                raise ValueError(
                    f"Agent '{agent}' does not support a file-based global install path. "
                    "Configure it in the agent's settings UI, or use target_path= to "
                    "specify a custom directory."
                )
            target = Path.home() / global_subdir / effective_folder
    else:
        # Treat destination as a custom directory path
        target = Path(destination).expanduser().resolve()
        if target.name != effective_folder:
            target = target / effective_folder

    # Avoid copying onto itself
    if target.resolve() == source_dir.resolve():
        print(f"[CAD Skill] Skill already present at source: {target}")
        return target

    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_dir, target, dirs_exist_ok=True)
    print(f"[CAD Skill] Successfully installed {skill_name} skill to: {target}")
    return target


def install_all_skills(
    destination: str = "workspace",
    agent: str = DEFAULT_AGENT,
) -> list[Path]:
    """Install all bundled CAD skills into the target agent environment."""
    installed = []
    for sk in list_bundled_skills():
        p = install_skill(destination=destination, agent=agent, skill_name=sk)
        installed.append(p)
    return installed


def main(args_list: Optional[list[str]] = None) -> None:
    import argparse

    try:
        from cad.version import __version__
    except (ImportError, ModuleNotFoundError):
        try:
            from ..version import __version__
        except (ImportError, ModuleNotFoundError, ValueError):
            try:
                from version import __version__
            except (ImportError, ModuleNotFoundError):
                __version__ = "invalid"

    parser = argparse.ArgumentParser(
        prog="python -m cad.skills.install",
        description="Install bundled CAD agent skills.",
    )
    parser.add_argument(
        "-v", "-V", "--version",
        action="version",
        version=f"cad-skill-installer {__version__}",
    )
    parser.add_argument(
        "destination",
        nargs="?",
        default="workspace",
        help=(
            "Where to install: 'workspace' (default), 'global', 'print', "
            "or a custom directory path."
        ),
    )
    parser.add_argument(
        "--agent", "-a",
        default=DEFAULT_AGENT,
        choices=list_agents(),
        help=f"Target AI agent convention (default: {DEFAULT_AGENT}).",
    )
    parser.add_argument(
        "--skill", "-s",
        default=DEFAULT_FOLDER_NAME,
        choices=list_bundled_skills(),
        help=f"Specific bundled skill to install (default: {DEFAULT_FOLDER_NAME}).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Install all bundled CAD skills simultaneously.",
    )
    parser.add_argument(
        "--folder-name", "-n",
        default=None,
        dest="folder_name",
        help="Skill sub-folder override name.",
    )
    parser.add_argument(
        "--target-path", "-t",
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
        help="Print the list of bundled CAD skills and exit.",
    )

    args = parser.parse_args(args_list)

    if args.list_skills:
        for sk in list_bundled_skills():
            print(f"  * {sk}")
        return

    if args.list_agents:
        for name in list_agents():
            ws, gl = _AGENT_PATHS[name]
            gl_str = f"~/{gl}/<folder>" if gl else "(no file-based global)"
            print(f"  {name:<14} workspace: <root>/{ws}/<folder>  |  global: {gl_str}")
        return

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


if __name__ == "__main__":
    main()
