"""
3D CAD & Scene Viewer — High-Level Entrypoint.

The viewer implementation is organized under :mod:`cad.viewer`:
- :mod:`cad.viewer.app` — :class:`SceneViewerApp` composition and main loop
- :mod:`cad.viewer.cli` — CLI argument parser and subcommand dispatcher
- :mod:`cad.viewer.window` — Main window, viewport, fonts, splitter, bridge popup, input handlers, Win32 helpers
- :mod:`cad.viewer.panels` — Modular left properties panel (one module per section)
- :mod:`cad.viewer.scene` — Scene loading, async progress, hot-reload watcher, parameter tweaks
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Sequence

# Bootstrap Windows AppUserModelID, DearPyGui context guard, and WORKSPACE_ROOT first
from cad.viewer._compat import WORKSPACE_ROOT, _real_dpg as dpg
from cad.core.analysis import analyze_printability
from cad.scene import (
    BaseScene,
    EmptyScene,
    ErrorScene,
    ModelWrapperScene,
    SceneEntry,
    load_scene_from_file,
)
from cad.viewer import (
    SceneViewerApp,
    build_arg_parser,
    dispatch_subcommand,
    get_object_icon,
    handle_skill_commands,
    resolve_cli_launch_options,
)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """High-level CLI entrypoint for ``cad`` and ``cad-view``."""
    args_list = list(sys.argv[1:] if argv is None else argv)

    # 1. Dispatch top-level subcommands (check, save, bridge, init, config, version, info/schema)
    dispatch_subcommand(args_list)

    # 2. Parse viewer CLI arguments
    parser = build_arg_parser()
    args = parser.parse_args(args_list)

    # 3. Handle bundled agent skill inspection / installation flags
    if handle_skill_commands(args):
        return

    # 4. Resolve launch target, workspace config, and in-memory code
    launch_kwargs = resolve_cli_launch_options(args)

    # 4b. Pre-flight zero-execution security check (only prompts if medium/high risk findings exist)
    from cad.scene.inspect import confirm_risky_target_cli
    check_target = launch_kwargs.get("scene_file")
    if not check_target:
        sdir = launch_kwargs.get("scenes_dir")
        if isinstance(sdir, str) and Path(sdir).resolve() != (WORKSPACE_ROOT / "scenes").resolve():
            check_target = sdir
    if check_target and not confirm_risky_target_cli(check_target, assume_yes=bool(getattr(args, "yes", False))):
        print("Cancelled.")
        sys.exit(1)

    # 5. Launch interactive CAD viewer
    app = SceneViewerApp(**launch_kwargs)
    app.run()


__all__ = [
    "WORKSPACE_ROOT",
    "dpg",
    "analyze_printability",
    "load_scene_from_file",
    "BaseScene",
    "EmptyScene",
    "ErrorScene",
    "ModelWrapperScene",
    "SceneEntry",
    "SceneViewerApp",
    "get_object_icon",
    "build_arg_parser",
    "main",
]


if __name__ == "__main__":
    main()
