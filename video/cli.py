"""Unified CLI entrypoint for the Video toolkit (`video`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

# Allow running directly as `python video/cli.py` without `pip install -e .`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from video import __version__
from video.skills.install import (
    DEFAULT_AGENT,
    DEFAULT_FOLDER_NAME,
    _AGENT_PATHS,
    install_all_skills,
    install_skill,
    list_agents,
    list_bundled_skills,
)
from video.tracks import main as tracks_main


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video",
        description="AI-Toolkit lossless (zero-reencode) video container & track CLI.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
subcommands:
  tracks            Inspect, add, extract, remove, or edit audio/subtitle tracks
  install-skills    Install bundled video-* agent skills

examples:
  video tracks info movie.mkv
  video tracks add ./movies --auto-sidecars --in-place
  video --install-skills
  video --install-skills global --agent claude
  video install-skills --list-skills
""",
    )
    parser.add_argument(
        "-v",
        "-V",
        "--version",
        action="version",
        version=f"video {__version__}",
    )
    parser.add_argument(
        "--install-skills",
        "--install-skill",
        nargs="?",
        const="workspace",
        default=None,
        dest="install_skills",
        metavar="DEST",
        help="Install bundled video-* agent skills ('workspace', 'global', 'print', or custom path).",
    )
    parser.add_argument(
        "--agent",
        "-a",
        default=DEFAULT_AGENT,
        choices=list_agents(),
        help=f"Target AI agent convention for --install-skills (default: {DEFAULT_AGENT}).",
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
        dest="install_all",
        help="Install all bundled video-* skills when using --install-skills.",
    )
    parser.add_argument(
        "--folder-name",
        "-n",
        default=None,
        dest="folder_name",
        help="Skill sub-folder override name for --install-skills.",
    )
    parser.add_argument(
        "--target-path",
        "-t",
        default=None,
        dest="target_path",
        help="Fully custom install path for --install-skills.",
    )
    parser.add_argument(
        "--list-agents",
        action="store_true",
        help="Print supported agent names for --install-skills and exit.",
    )
    parser.add_argument(
        "--list-skills",
        action="store_true",
        help="Print bundled video-* skills and exit.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """Unified `video` CLI entrypoint."""
    args_list = list(sys.argv[1:] if argv is None else argv)

    if args_list:
        subcmd = args_list[0]
        if subcmd == "tracks":
            return tracks_main(args_list[1:])
        if subcmd in ("install-skills", "install-skill"):
            from video.skills.install import main as install_main

            return install_main(args_list[1:])

    parser = _build_parser()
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

    if args.install_skills is not None:
        if args.install_all:
            install_all_skills(destination=args.install_skills, agent=args.agent)
        else:
            install_skill(
                destination=args.install_skills,
                target_path=args.target_path,
                agent=args.agent,
                folder_name=args.folder_name,
                skill_name=args.skill,
            )
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
