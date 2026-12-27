"""CLI command parser, subcommand dispatcher, and launch option resolution for ``cad`` / ``cad-view``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def dispatch_subcommand(args_list: Sequence[str]) -> bool:
    """Dispatch top-level ``cad <subcommand>`` invocations (exits on match).

    Returns ``False`` if ``args_list`` should be parsed by the viewer CLI.
    """
    if not args_list:
        return False

    cmd = args_list[0]
    rest = list(args_list[1:])

    if cmd in ("check", "validate"):
        from cad.check import main as check_main
        sys.exit(check_main(rest))

    if cmd in ("save", "export"):
        from cad.save import main as save_main
        res = save_main(rest)
        sys.exit(0 if not isinstance(res, int) else res)

    if cmd in ("bridge", "collab-bridge"):
        from cad.core.bridge.bridge import main as bridge_main
        sys.exit(bridge_main(rest))

    if cmd == "mcp":
        from cad.mcp_server import main as mcp_main
        sys.exit(mcp_main(rest))

    if cmd in ("init", "new-project", "init-project"):
        from cad.core.init import run_init_cli
        sys.exit(run_init_cli(rest))

    if cmd == "project":
        from cad.scene.project_cli import run_project_cli
        sys.exit(run_project_cli(rest))

    if cmd == "trust":
        from cad.scene.project_cli import run_trust_cli
        sys.exit(run_trust_cli(rest))

    if cmd in ("config", "configure"):
        from cad.core.init import run_config_cli
        sys.exit(run_config_cli(rest))

    if cmd in ("-v", "-V", "--version", "version"):
        from cad.version import __version__
        print(f"cad {__version__}")
        sys.exit(0)

    if cmd in ("info", "schema", "new-scene", "init-scene"):
        from cad.core.introspection import run_introspection_cli
        sys.exit(run_introspection_cli(list(args_list)))

    return False


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the interactive CAD viewer CLI."""
    from cad.version import __version__

    parser = argparse.ArgumentParser(
        prog="cad",
        description="3D CAD & Scene Viewer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
subcommands:
  check, validate     Run headless scene validator and geometry health analyzer
  save, export        Export scene models to 3D files (STL, OBJ, GLB, etc.) or images
  bridge              Query and control running CAD viewer via CollabBridge IPC
  mcp                 Start the Model Context Protocol (MCP) stdio server
  init                Initialize a new CAD project with structure and config
  project             Create, pack (.cadpkg), or unpack isolated CAD projects
  trust               Manage Trusted Project Folders (add, remove, list)
  config              Inspect and validate workspace configuration
  info, schema        Inspect primitive and operation schemas
  new-scene           Scaffold starter scene template

examples:
  # Launch viewer scanning workspace for scene files
  cad

  # Launch viewer with an in-memory scene script (zero files created on disk)
  cad --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 20)"

  # Read in-memory scene script from standard input
  cat my_script.py | cad --code -

  # Launch viewer for a specific scene file or directory
  cad -f scenes/my_scene.py
  cad -d scenes/ -s MyScene

  # Launch viewer with live cross-section slicing enabled along X axis at 0.0 mm
  cad -s assembly_demo --slice --slice-axis X --slice-offset 0.0

  # Launch viewer and solidify cavities in model on startup
  cad -s hornet_base --solidify

  # Force rendering backend (use --cpu for environments without hardware GPU)
  cad --opengl
  cad --cpu
""",
    )
    parser.add_argument(
        "-v", "-V", "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show program's version number and exit.",
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Optional path to a scene file (.py), scenes directory, or scene name",
    )
    parser.add_argument(
        "scene_name",
        nargs="?",
        default=None,
        help="Optional scene name or stem if target is a scenes directory",
    )
    parser.add_argument(
        "-s", "--scene",
        type=str,
        default=None,
        help="Initial scene name, stem, or direct file path (.py)",
    )
    parser.add_argument(
        "-d", "--scenes-dir",
        type=str,
        default=None,
        help="Directory to scan for scene files (default: cad/scenes)",
    )
    parser.add_argument(
        "-f", "--scene-file",
        type=str,
        default=None,
        help="Direct path to a standalone scene file anywhere on disk",
    )
    parser.add_argument(
        "--opengl",
        action="store_true",
        default=None,
        help="Force hardware OpenGL Z-buffer offscreen rendering",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        default=None,
        help="Force CPU Painter's algorithm rendering (recommended for Termux/PRoot)",
    )
    parser.add_argument(
        "--no-bridge",
        action="store_true",
        help="Disable automatic CollabBridge HTTP server startup",
    )
    parser.add_argument(
        "--bridge-port",
        type=int,
        default=None,
        help="Port for CollabBridge HTTP/REST server (default: 8765 for GUI, auto-picked free port for --headless; 0 = auto-pick)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="Run without a GUI window, serving the CollabBridge HTTP API for scripted/AI inspection, screenshots, and export.",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=None,
        help="Idle auto-exit timeout in seconds for --headless mode (default: 900; 0 disables).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable detailed diagnostic pipeline logs and print full call stacks on errors.",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Alias for --debug.",
    )
    parser.add_argument(
        "-y", "--yes",
        action="store_true",
        default=False,
        help="Automatically confirm pre-flight security prompts when opening risky scenes or packages.",
    )
    parser.add_argument(
        "--code",
        type=str,
        default=None,
        help="In-memory Python scene code string, or '-' to read from standard input",
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default=None,
        help="Directory containing CAD configuration file (.cadrc, cad.config.json, or pyproject.toml)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Direct path to configuration file (.cadrc, .json, .toml)",
    )
    parser.add_argument(
        "--install-skill",
        "--install-skills",
        dest="install_skill",
        nargs="?",
        const="workspace",
        default=None,
        help=(
            "Install bundled CAD agent skills (all bundled skills by default, or one via --skill). "
            "Destination: 'workspace' (default), 'global', 'print' (path only), or a custom directory path. "
            "Combine with --agent, --skill, --all, and --folder-name for custom installs."
        ),
    )
    parser.add_argument(
        "--agent",
        default="antigravity",
        help=(
            "AI agent convention for --install-skill. "
            "Choices: antigravity (default), claude, cursor, windsurf, copilot."
        ),
    )
    parser.add_argument(
        "--skill",
        default=None,
        dest="skill_name",
        help="Specific bundled CAD skill to install (e.g. 'cad-tool', 'cad-rigging').",
    )
    parser.add_argument(
        "--all",
        "--all-skills",
        action="store_true",
        default=False,
        dest="install_all_skills",
        help="Install all bundled CAD skills simultaneously.",
    )
    parser.add_argument(
        "--list-skills",
        action="store_true",
        default=False,
        dest="list_skills",
        help="List all bundled CAD agent skills and exit.",
    )
    parser.add_argument(
        "--folder-name",
        default=None,
        dest="folder_name",
        help="Skill sub-folder override name for single-skill --install-skill.",
    )

    # Live Slicing & Cavity Solidify Inspector
    slicing_group = parser.add_argument_group("Live Slicing & Cavity Solidify Inspector")
    slicing_group.add_argument(
        "--slice", "--enable-slice",
        dest="slice_enabled",
        action="store_true",
        default=False,
        help="Enable live cross-section clipping plane on launch.",
    )
    slicing_group.add_argument(
        "--slice-axis",
        dest="slice_axis",
        type=str,
        default="Z",
        choices=[
            "X", "Y", "Z", "x", "y", "z",
            "camera", "camera_live", "camera_fixed",
            "CAMERA", "CAMERA_LIVE", "CAMERA_FIXED",
        ],
        help="Slicing normal axis (Z: Layers/Horizontal, X: Side, Y: Front, camera_live, camera_fixed). Default: 'Z'.",
    )
    slicing_group.add_argument(
        "--slice-offset", "--slice-pos",
        dest="slice_offset",
        type=float,
        default=0.0,
        help="Cross-section plane offset in millimeters relative to selected object's center (default: 0.0 mm).",
    )
    slicing_group.add_argument(
        "--slice-flip",
        dest="slice_flip",
        action="store_true",
        default=False,
        help="Flip direction of cross-section clipping plane normal.",
    )
    slicing_group.add_argument(
        "--solidify",
        dest="solidify",
        action="store_true",
        default=False,
        help="Automatically detect and plug internal cavities/hollow spaces on launch.",
    )
    from cad.core.common.sandbox_config import add_sandbox_cli_args
    add_sandbox_cli_args(parser)
    return parser


def handle_skill_commands(args: argparse.Namespace) -> bool:
    """Handle ``--list-skills`` / ``--install-skill`` CLI flags. Returns ``True`` if handled."""
    if args.list_skills:
        from cad.skills import list_bundled_skills
        for sk in list_bundled_skills():
            print(f"  * {sk}")
        return True

    if args.install_skill is not None:
        from cad.skills import install_all_skills, install_skill
        if args.install_all_skills or (args.skill_name is None and args.folder_name is None):
            install_all_skills(
                destination=args.install_skill,
                agent=args.agent,
            )
        else:
            install_skill(
                destination=args.install_skill,
                agent=args.agent,
                folder_name=args.folder_name,
                skill_name=args.skill_name or "cad-tool",
            )
        return True

    return False


def resolve_cli_launch_options(args: argparse.Namespace) -> Dict[str, Any]:
    """Resolve parsed viewer CLI arguments into ``SceneViewerApp(...)`` keyword arguments."""
    from cad.core.common.sandbox_config import apply_sandbox_cli_args
    from cad.core.io.formats import get_supported_extensions
    apply_sandbox_cli_args(args)

    target_str = str(args.target).strip() if args.target else None
    if target_str:
        target_path = Path(target_str).expanduser().resolve()
        import_exts = tuple(get_supported_extensions(available_only=False, can_import=True))
        if target_path.is_file() or target_str.lower().endswith(import_exts):
            if not args.scene_file and not args.scene:
                args.scene_file = str(target_path)
        elif target_path.is_dir():
            if not args.scenes_dir:
                args.scenes_dir = str(target_path)
            if args.scene_name and not args.scene:
                args.scene = args.scene_name
        else:
            if not args.scene:
                args.scene = target_str
    elif not args.scenes_dir and not args.scene_file and not args.scene:
        from cad.core.config import resolve_scene_and_dirs
        resolved_dirs, resolved_scene = resolve_scene_and_dirs(
            scenes_dir=args.scenes_dir,
            scene=args.scene,
            config_dir=args.config_dir,
            config_file=args.config,
            default_dir=Path.cwd().resolve(),
        )
        args.scenes_dir = (
            [str(d) for d in resolved_dirs]
            if len(resolved_dirs) > 1
            else str(resolved_dirs[0])
        )
        if not args.scene:
            args.scene = resolved_scene

    if args.scenes_dir:
        if isinstance(args.scenes_dir, (list, tuple)):
            args.scenes_dir = [str(Path(d).expanduser().resolve()) for d in args.scenes_dir]
        else:
            args.scenes_dir = str(Path(args.scenes_dir).expanduser().resolve())
    if args.scene_file:
        args.scene_file = str(Path(args.scene_file).expanduser().resolve())

    in_memory_code: Optional[str] = None
    if getattr(args, "code", None):
        if args.code == "-":
            in_memory_code = sys.stdin.read()
        else:
            in_memory_code = args.code

    use_gl = True if args.opengl else (False if args.cpu else None)
    is_headless = bool(getattr(args, "headless", False))
    return {
        "initial_scene": args.scene,
        "scenes_dir": args.scenes_dir,
        "scene_file": args.scene_file,
        "use_opengl": use_gl,
        "start_bridge": (not args.no_bridge),
        "bridge_port": args.bridge_port,
        "config_dir": args.config_dir,
        "config_file": args.config,
        "debug": (args.debug or args.trace),
        "in_memory_code": in_memory_code,
        "slice_enabled": args.slice_enabled,
        "slice_axis": args.slice_axis,
        "slice_offset": args.slice_offset,
        "slice_flip": args.slice_flip,
        "solidify": args.solidify,
        "defer_initial_load": (not is_headless),
        "headless": is_headless,
        "idle_timeout_s": getattr(args, "idle_timeout", None),
    }


__all__ = [
    "dispatch_subcommand",
    "build_arg_parser",
    "handle_skill_commands",
    "resolve_cli_launch_options",
]
