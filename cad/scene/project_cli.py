"""
CLI handlers for ``cad project`` (init, pack, unpack) and ``cad trust`` (add, remove, list).
Designed to be ergonomic for both human users and AI agents while enforcing safety guardrails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from cad.core.common.paths import CADPaths
from cad.scene.package import pack_project, unpack_package
from cad.scene.trust import (
    add_trusted_project,
    list_trusted_projects,
    remove_trusted_project,
    validate_trustable_directory,
)


_STARTER_SCENE_CODE = '''"""Starter declarative CAD scene."""

from __future__ import annotations
from cad.scene import BaseScene, BoxModel, ObjectGroup, OriginMode, SceneUI


class MainScene(BaseScene):
    name = "{name}"

    def __init__(self) -> None:
        super().__init__()
        self.width: float = 40.0
        self.depth: float = 30.0
        self.height: float = 15.0
        self.model = self.construct_model()

    def construct_model(self) -> ObjectGroup:
        box = BoxModel(
            length=self.width,
            width=self.depth,
            height=self.height,
            origin_mode=OriginMode.GROUND,
            color=(70, 140, 220, 255),
        )
        return ObjectGroup(self.name, [box])

    def setup_ui(self, ui: SceneUI) -> None:
        with ui.section("Dimensions", default_open=True):
            ui.slider_float("width", label="Width (mm)", min=10.0, max=200.0)
            ui.slider_float("depth", label="Depth (mm)", min=10.0, max=200.0)
            ui.slider_float("height", label="Height (mm)", min=5.0, max=100.0)

    def get_model(self):
        return self.model


def create_scene() -> BaseScene:
    return MainScene()
'''


def init_trusted_project(
    target_dir: Path,
    *,
    name: Optional[str] = None,
    trust: bool = True,
    registry_path: Optional[Path] = None,
) -> Path:
    """
    Create a brand-new CAD project skeleton in ``target_dir`` (must not exist or must be empty)
    and optionally register it in the central Trusted Project Folder registry.
    """
    dest = Path(target_dir).resolve()
    if dest.exists():
        if not dest.is_dir():
            raise ValueError(f"Target path exists and is not a directory: {dest}")
        if any(dest.iterdir()):
            raise ValueError(
                f"Target directory is not empty: {dest}. "
                "Use `cad trust add <dir>` with confirmation to trust an existing folder."
            )
    dest.mkdir(parents=True, exist_ok=True)
    validate_trustable_directory(dest)

    proj_name = name or dest.name
    scenes_dir = CADPaths.scenes_dir(dest)
    assets_dir = CADPaths.assets_dir(dest)
    scenes_dir.mkdir(exist_ok=True)
    assets_dir.mkdir(exist_ok=True)
    CADPaths.project_file_path(dest).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": proj_name,
                "entry_scene": CADPaths.default_entry_scene_relpath(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (scenes_dir / CADPaths.DEFAULT_ENTRY_SCENE_FILE).write_text(
        _STARTER_SCENE_CODE.format(name=proj_name),
        encoding="utf-8",
    )

    if trust:
        add_trusted_project(dest, registry_path=registry_path)
    return dest


def run_project_cli(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="cad project", description="Manage CAD projects and .cadpkg packages")
    sub = parser.add_subparsers(dest="action", required=True)

    p_init = sub.add_parser("init", help="Create a new empty CAD project and register it as trusted")
    p_init.add_argument("directory", help="Path to new project directory")
    p_init.add_argument("--name", default=None, help="Project display name")
    p_init.add_argument("--no-trust", action="store_true", help="Do not auto-register as a Trusted Project Folder")

    p_pack = sub.add_parser("pack", help="Pack a project directory into a shareable .cadpkg archive")
    p_pack.add_argument("directory", help="Source project directory")
    p_pack.add_argument("-o", "--output", default=None, help="Output .cadpkg file path")
    p_pack.add_argument(
        "--include-cache",
        action="store_true",
        help=f"Bundle {CADPaths.cache_relpath().as_posix()}/{CADPaths.CACHE_GLOB} for instant loading",
    )
    p_pack.add_argument("--entry", default=None, help="Relative path to entry scene .py inside project")
    p_pack.add_argument("--name", default=None, help="Package display name")

    p_unpack = sub.add_parser("unpack", help="Unpack a .cadpkg archive into a clean local directory")
    p_unpack.add_argument("package", help="Path to .cadpkg file")
    p_unpack.add_argument("directory", help="Destination empty directory")
    p_unpack.add_argument("--trust", action="store_true", help="Register unpacked directory as a Trusted Project Folder")

    args = parser.parse_args(list(argv))
    try:
        if args.action == "init":
            proj = init_trusted_project(Path(args.directory), name=args.name, trust=not args.no_trust)
            status = "and registered as Trusted Project Folder" if not args.no_trust else "(not registered as trusted)"
            print(f"[OK] Initialized CAD project at {proj} {status}")
            return 0
        if args.action == "pack":
            out = pack_project(
                Path(args.directory),
                Path(args.output) if args.output else None,
                include_cache=bool(args.include_cache),
                entry_scene=args.entry,
                name=args.name,
            )
            print(f"[OK] Packed project into {out}")
            return 0
        if args.action == "unpack":
            dest = unpack_package(Path(args.package), Path(args.directory))
            if args.trust:
                add_trusted_project(dest)
                print(f"[OK] Unpacked package to {dest} and registered as Trusted Project Folder")
            else:
                print(f"[OK] Unpacked package to {dest}")
            return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


def run_trust_cli(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="cad trust", description="Manage Trusted Project Folders")
    sub = parser.add_subparsers(dest="action", required=True)

    p_add = sub.add_parser("add", help="Trust an existing project directory (scoped sandbox)")
    p_add.add_argument("directory", help="Project directory path")
    p_add.add_argument("-y", "--yes", action="store_true", help="Confirm trusting an existing non-empty directory")

    p_rm = sub.add_parser("remove", help="Remove a directory from the Trusted Project Folder registry")
    p_rm.add_argument("directory", help="Project directory path")

    sub.add_parser("list", help="List all registered Trusted Project Folders")

    args = parser.parse_args(list(argv))
    try:
        if args.action == "list":
            projects = list_trusted_projects()
            if not projects:
                print("No Trusted Project Folders registered.")
            else:
                for p in projects:
                    print(p)
            return 0
        if args.action == "add":
            target = validate_trustable_directory(Path(args.directory))
            is_non_empty = any(target.iterdir())
            if is_non_empty and not args.yes:
                if sys.stdin.isatty():
                    resp = input(f"Trust existing folder '{target}' (sandboxed to this folder only)? [y/N]: ").strip().lower()
                    if resp not in ("y", "yes"):
                        print("Cancelled.")
                        return 1
                else:
                    print(
                        f"[ERROR] Refusing to non-interactively trust existing non-empty directory '{target}'. "
                        "Pass --yes after user confirmation, or use `cad project init <new_dir>`.",
                        file=sys.stderr,
                    )
                    return 1
            add_trusted_project(target)
            print(f"[OK] Registered Trusted Project Folder: {target}")
            return 0
        if args.action == "remove":
            removed = remove_trusted_project(Path(args.directory))
            if removed:
                print(f"[OK] Removed Trusted Project Folder: {Path(args.directory).resolve()}")
                return 0
            print(f"[INFO] Directory was not in Trusted Project registry: {Path(args.directory).resolve()}")
            return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


__all__ = ["init_trusted_project", "run_project_cli", "run_trust_cli"]
