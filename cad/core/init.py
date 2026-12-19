"""
Project Scaffolding and Workspace Initialization for CAD Engine.
Supports atomic project creation, zero-config directory discovery,
convenience launcher wrappers generation, and workspace config validation.
"""

from __future__ import annotations
import os
import sys
import json
import argparse
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Union, Sequence, Tuple

from .config import (
    WORKSPACE_CONFIG_SCHEMA,
    load_workspace_config,
    find_workspace_config_file,
    get_printer_bed,
    resolve_scenes_dir,
    get_default_scene,
    CONFIG_FILENAMES,
)
from .introspection import generate_scene_template


@dataclass
class ProjectInitResult:
    """Detailed result of a project initialization execution."""
    project_name: str
    project_dir: str
    scenes_dir: str
    export_dir: str
    default_scene: Optional[str]
    printer_bed: Any
    config_file: str
    created_files: List[str] = field(default_factory=list)
    skipped_files: List[str] = field(default_factory=list)
    scenes_discovered: List[str] = field(default_factory=list)
    skill_installed: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "project_name": self.project_name,
            "project_dir": self.project_dir,
            "scenes_dir": self.scenes_dir,
            "export_dir": self.export_dir,
            "default_scene": self.default_scene,
            "printer_bed": self.printer_bed,
            "config_file": self.config_file,
            "created_files": self.created_files,
            "skipped_files": self.skipped_files,
            "scenes_discovered": self.scenes_discovered,
            "skill_installed": self.skill_installed,
        }


def _write_script_if_needed(path: Path, content: str, force: bool, created: List[str], skipped: List[str]):
    if path.exists() and not force:
        skipped.append(str(path))
    else:
        path.write_text(content, encoding="utf-8")
        created.append(str(path))


def generate_launcher_scripts(
    target_dir: Path,
    scenes_dir_name: str = "scenes",
    export_dir_name: str = "output",
    default_scene_stem: str = "example_part",
    force: bool = False,
) -> Tuple[List[str], List[str]]:
    """
    Generate portable, cross-platform launcher scripts (.bat and .sh) in target_dir.
    """
    created: List[str] = []
    skipped: List[str] = []

    # 1. view.bat / run.bat
    view_bat = (
        "@echo off\n"
        "setlocal EnableExtensions\n"
        "cad-view %*\n"
        "exit /b %errorlevel%\n"
    )
    _write_script_if_needed(target_dir / "view.bat", view_bat, force, created, skipped)

    run_bat = (
        "@echo off\n"
        "setlocal EnableExtensions\n"
        "cad %*\n"
        "exit /b %errorlevel%\n"
    )
    _write_script_if_needed(target_dir / "run.bat", run_bat, force, created, skipped)

    # 2. check.bat
    check_bat = (
        "@echo off\n"
        "setlocal EnableExtensions\n"
        "if \"%~1\"==\"\" (\n"
        "    cad check --all\n"
        ") else (\n"
        "    cad check %*\n"
        ")\n"
        "exit /b %errorlevel%\n"
    )
    _write_script_if_needed(target_dir / "check.bat", check_bat, force, created, skipped)

    # 3. export.bat
    export_bat = (
        "@echo off\n"
        "setlocal EnableExtensions\n"
        "set \"TARGET_FILE=%~1\"\n"
        "set \"TARGET_FMT=%~2\"\n\n"
        f"if \"%TARGET_FILE%\"==\"\" (\n"
        f"    echo [INFO] Exporting default scene: {scenes_dir_name}\\{default_scene_stem}.py to {export_dir_name}\\{default_scene_stem}.stl...\n"
        f"    cad-save -f \"{scenes_dir_name}\\{default_scene_stem}.py\" -o \"{export_dir_name}\\{default_scene_stem}.stl\" --analyze-print\n"
        "    exit /b %errorlevel%\n"
        ")\n\n"
        "echo %TARGET_FILE% | findstr /b /c:\"-\" >nul\n"
        "if %errorlevel%==0 (\n"
        "    cad-save %*\n"
        "    exit /b %errorlevel%\n"
        ")\n\n"
        "if \"%TARGET_FMT%\"==\"\" set \"TARGET_FMT=stl\"\n"
        f"set \"OUT_FILE={export_dir_name}\\%~n1.%TARGET_FMT%\"\n"
        "echo [INFO] Exporting %TARGET_FILE% to %OUT_FILE%...\n"
        "cad-save -f \"%TARGET_FILE%\" -o \"%OUT_FILE%\" --analyze-print\n"
        "exit /b %errorlevel%\n"
    )
    _write_script_if_needed(target_dir / "export.bat", export_bat, force, created, skipped)

    # 4. new_scene.bat
    new_scene_bat = (
        "@echo off\n"
        "setlocal EnableExtensions\n\n"
        "if \"%~1\"==\"\" (\n"
        "    echo Usage: new_scene.bat ^<filename.py^> [display_name] [type]\n"
        "    echo Types: parametric (default), basic, assembly, sdf, sketch\n"
        "    exit /b 1\n"
        ")\n\n"
        "set \"SCENE_FILE=%~1\"\n"
        "set \"SCENE_NAME=%~2\"\n"
        "set \"SCENE_TYPE=%~3\"\n\n"
        "if \"%SCENE_TYPE%\"==\"\" set \"SCENE_TYPE=parametric\"\n"
        "if \"%SCENE_NAME%\"==\"\" set \"SCENE_NAME=%~n1\"\n\n"
        f"cad new-scene --type \"%SCENE_TYPE%\" --name \"%SCENE_NAME%\" --output \"{scenes_dir_name}\\%SCENE_FILE%\"\n"
        "exit /b %errorlevel%\n"
    )
    _write_script_if_needed(target_dir / "new_scene.bat", new_scene_bat, force, created, skipped)

    # 5. bridge.bat
    bridge_bat = (
        "@echo off\n"
        "setlocal EnableExtensions\n"
        "cad-bridge %*\n"
        "exit /b %errorlevel%\n"
    )
    _write_script_if_needed(target_dir / "bridge.bat", bridge_bat, force, created, skipped)

    # Shell scripts for POSIX / Termux / macOS / Linux
    check_sh = (
        "#!/usr/bin/env bash\n"
        "set -e\n"
        "if [ $# -eq 0 ]; then\n"
        "    cad check --all\n"
        "else\n"
        "    cad check \"$@\"\n"
        "fi\n"
    )
    _write_script_if_needed(target_dir / "check.sh", check_sh, force, created, skipped)

    view_sh = (
        "#!/usr/bin/env bash\n"
        "exec cad \"$@\"\n"
    )
    _write_script_if_needed(target_dir / "view.sh", view_sh, force, created, skipped)

    export_sh = (
        "#!/usr/bin/env bash\n"
        "set -e\n"
        "if [ $# -eq 0 ]; then\n"
        f"    cad-save -f \"{scenes_dir_name}/{default_scene_stem}.py\" -o \"{export_dir_name}/{default_scene_stem}.stl\" --analyze-print\n"
        "else\n"
        "    cad-save \"$@\"\n"
        "fi\n"
    )
    _write_script_if_needed(target_dir / "export.sh", export_sh, force, created, skipped)

    bridge_sh = (
        "#!/usr/bin/env bash\n"
        "exec cad-bridge \"$@\"\n"
    )
    _write_script_if_needed(target_dir / "bridge.sh", bridge_sh, force, created, skipped)

    return created, skipped


def init_project(
    target_dir: Optional[Union[str, Path]] = None,
    name: Optional[str] = None,
    scenes_dir: Optional[str] = None,
    export_dir: Optional[str] = None,
    units: str = "mm",
    printer_bed: Union[str, Dict[str, Any]] = "bambu",
    default_scene: Optional[str] = None,
    bridge_port: int = 8765,
    wrappers: bool = True,
    create_example_scene: bool = True,
    install_skill: Optional[str] = None,
    agent: str = "antigravity",
    force: bool = False,
    create_cadrc: bool = True,
) -> ProjectInitResult:
    """
    Initialize a CAD modeling project in target_dir.

    Args:
        target_dir: Target directory on disk (default: current working directory).
        name: Human-readable project name. Defaults to folder name.
        scenes_dir: Relative path for scenes folder. Auto-detected if existing.
        export_dir: Relative path for exports folder. Auto-detected if existing.
        units: Linear units ('mm', 'cm', 'm', 'in').
        printer_bed: Printer bed preset name ('bambu', 'prusa', 'voron350') or dimensions ('300x300x300').
        default_scene: Default scene stem. Auto-detected from scenes folder if present.
        bridge_port: Port for CollabBridge HTTP/REST server.
        wrappers: Generate convenience runner scripts (.bat/.sh).
        create_example_scene: If scenes directory is empty, create a starter scene.
        install_skill: Destination for agent skill ('workspace', 'global', None).
        agent: Agent type ('antigravity', 'claude', 'cursor', etc.).
        force: Overwrite existing config files and scripts.
        create_cadrc: Also write .cadrc JSON config file.
    """
    root = Path(target_dir or Path.cwd()).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    project_name = name or root.name or "CADProject"
    created_files: List[str] = []
    skipped_files: List[str] = []

    # 1. Detect or establish scenes_dir
    effective_scenes_dir = "scenes"
    if scenes_dir:
        effective_scenes_dir = scenes_dir
    elif (root / "scenes").is_dir():
        effective_scenes_dir = "scenes"
    elif (root / "cad" / "scenes").is_dir():
        effective_scenes_dir = "cad/scenes"

    full_scenes_dir = root / effective_scenes_dir
    full_scenes_dir.mkdir(parents=True, exist_ok=True)

    # 2. Detect or establish export_dir
    effective_export_dir = "output"
    if export_dir:
        effective_export_dir = export_dir
    elif (root / "output").is_dir():
        effective_export_dir = "output"
    elif (root / "exports").is_dir():
        effective_export_dir = "exports"

    full_export_dir = root / effective_export_dir
    full_export_dir.mkdir(parents=True, exist_ok=True)

    # 3. Discover existing scenes or create starter scene
    existing_py_scenes = sorted(full_scenes_dir.glob("*.py"))
    scenes_discovered: List[str] = [p.stem for p in existing_py_scenes if not p.stem.startswith("__")]

    resolved_default_scene = default_scene
    if not resolved_default_scene:
        # Pick best candidate
        ignored_subs = ("backup", "test", "err", "__", "check", "save", "view", "bridge", "remesh")
        candidates = [s for s in scenes_discovered if not any(sub in s.lower() for sub in ignored_subs)]
        if candidates:
            resolved_default_scene = candidates[0]
        elif scenes_discovered:
            resolved_default_scene = scenes_discovered[0]

    # If no scenes exist and example requested, scaffold one
    if not scenes_discovered and create_example_scene:
        starter_stem = "example_part"
        starter_file = full_scenes_dir / f"{starter_stem}.py"
        starter_code = generate_scene_template(
            template_type="parametric",
            scene_name=f"{project_name} Starter Part",
        )
        starter_file.write_text(starter_code, encoding="utf-8")
        created_files.append(str(starter_file))
        scenes_discovered.append(starter_stem)
        if not resolved_default_scene:
            resolved_default_scene = starter_stem

    if not resolved_default_scene:
        resolved_default_scene = "example_part"

    # 4. Generate workspace config: cad.config.json
    config_dict: Dict[str, Any] = {
        "$schema": "https://raw.githubusercontent.com/sanchousf/ai-toolkit/main/cad/cad.config.schema.json",
        "name": project_name,
        "version": "1.0.0",
        "description": f"3D CAD project for {project_name}",
        "scenes_dir": effective_scenes_dir,
        "default_scene": resolved_default_scene,
        "units": units,
        "export_dir": effective_export_dir,
        "printer_bed": printer_bed,
        "bridge_port": bridge_port,
    }

    config_json_path = root / "cad.config.json"
    if config_json_path.exists() and not force:
        skipped_files.append(str(config_json_path))
    else:
        config_json_path.write_text(json.dumps(config_dict, indent=2), encoding="utf-8")
        created_files.append(str(config_json_path))

    # Also create .cadrc
    if create_cadrc:
        cadrc_path = root / ".cadrc"
        cadrc_dict = {
            "scenes_dir": effective_scenes_dir,
            "default_scene": resolved_default_scene,
            "units": units,
            "export_dir": effective_export_dir,
            "printer_bed": printer_bed,
            "bridge_port": bridge_port,
        }
        if cadrc_path.exists() and not force:
            skipped_files.append(str(cadrc_path))
        else:
            cadrc_path.write_text(json.dumps(cadrc_dict, indent=2), encoding="utf-8")
            created_files.append(str(cadrc_path))

    # 5. Generate launchers & wrappers
    if wrappers:
        c_wr, s_wr = generate_launcher_scripts(
            target_dir=root,
            scenes_dir_name=effective_scenes_dir,
            export_dir_name=effective_export_dir,
            default_scene_stem=resolved_default_scene,
            force=force,
        )
        created_files.extend(c_wr)
        skipped_files.extend(s_wr)

        # Generate README.md if not existing
        readme_path = root / "README.md"
        if not readme_path.exists() or force:
            readme_text = (
                f"# {project_name} - 3D CAD Project\n\n"
                f"Procedural 3D CAD modeling and print project powered by `sanchousf-ai-toolkit-cad`.\n\n"
                "## 📁 Directory Structure\n\n"
                "```text\n"
                f"{project_name}/\n"
                f"├── {effective_scenes_dir}/           # CAD scene definitions (.py)\n"
                f"├── {effective_export_dir}/           # Rendered 3D exports (.stl, .glb, etc.)\n"
                "├── cad.config.json   # CAD workspace configuration\n"
                "├── .cadrc            # Runtime configuration\n"
                "├── view.bat / run.bat# Interactive 3D CAD viewport\n"
                "├── check.bat         # Headless manifold and printability validator\n"
                "├── export.bat        # Headless 3D mesh exporter\n"
                "└── new_scene.bat     # Scaffold new scene templates\n"
                "```\n\n"
                "## 🚀 Common Commands\n\n"
                "- **Launch Viewport**: `view.bat` (or `cad`)\n"
                "- **Validate Scenes**: `check.bat` (or `cad check --all`)\n"
                f"- **Export 3D Model**: `export.bat` (or `cad-save -f {effective_scenes_dir}/{resolved_default_scene}.py -o {effective_export_dir}/{resolved_default_scene}.stl`)\n"
                "- **New Scene**: `new_scene.bat my_part.py \"My Part\" sketch`\n"
            )
            readme_path.write_text(readme_text, encoding="utf-8")
            created_files.append(str(readme_path))
        else:
            skipped_files.append(str(readme_path))

    # 6. Install Agent Skills if requested
    skill_installed: Optional[str] = None
    if install_skill:
        from ..skills import install_all_skills as do_install_all_skills

        if do_install_all_skills:
            try:
                dest = root if install_skill in ("workspace", "local", ".") else install_skill
                installed_paths = do_install_all_skills(destination=dest, agent=agent)
                skill_installed = str(installed_paths[0].parent) if installed_paths else None
            except Exception as e:
                skill_installed = f"error: {e}"

    return ProjectInitResult(
        project_name=project_name,
        project_dir=str(root),
        scenes_dir=effective_scenes_dir,
        export_dir=effective_export_dir,
        default_scene=resolved_default_scene,
        printer_bed=printer_bed,
        config_file=str(config_json_path),
        created_files=created_files,
        skipped_files=skipped_files,
        scenes_discovered=scenes_discovered,
        skill_installed=skill_installed,
    )


# ==============================================================================
# CLI Handlers
# ==============================================================================

def run_init_cli(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for 'cad init'."""
    parser = argparse.ArgumentParser(
        prog="cad init",
        description="Initialize a new CAD project with workspace configuration and convenience launchers.",
    )
    parser.add_argument("target", nargs="?", default=".", help="Target project directory (default: current directory)")
    parser.add_argument("--name", "-n", default=None, help="Project name (default: directory name)")
    parser.add_argument("--scenes-dir", "-d", default=None, help="Scenes directory relative to project root (default: scenes)")
    parser.add_argument("--export-dir", "-o", default=None, help="Exports directory relative to project root (default: output)")
    parser.add_argument("--bed", "-b", default="bambu", help="Target 3D printer bed preset or dimensions (e.g. 'bambu', '300x300x300')")
    parser.add_argument("--scene", "-s", default=None, help="Default scene stem or class name")
    parser.add_argument("--units", "-u", default="mm", choices=["mm", "cm", "m", "in"], help="Units of measurement (default: mm)")
    parser.add_argument("--port", "-p", type=int, default=8765, help="CollabBridge port (default: 8765)")
    parser.add_argument("--no-wrappers", action="store_true", help="Skip generating launcher scripts (view.bat, check.bat, etc.)")
    parser.add_argument("--no-example", action="store_true", help="Skip creating a starter scene if scenes folder is empty")
    parser.add_argument("--install-skill", nargs="?", const="workspace", default=None, help="Install AI agent skill ('workspace' or path)")
    parser.add_argument("--agent", default="antigravity", help="AI agent convention for --install-skill (antigravity, claude, cursor)")
    parser.add_argument("--force", "-f", action="store_true", help="Overwrite existing configuration and launcher scripts")
    parser.add_argument("--json", action="store_true", help="Output result as structured JSON")

    args = parser.parse_args(list(argv or sys.argv[1:]))

    try:
        res = init_project(
            target_dir=args.target,
            name=args.name,
            scenes_dir=args.scenes_dir,
            export_dir=args.export_dir,
            units=args.units,
            printer_bed=args.bed,
            default_scene=args.scene,
            bridge_port=args.port,
            wrappers=(not args.no_wrappers),
            create_example_scene=(not args.no_example),
            install_skill=args.install_skill,
            agent=args.agent,
            force=args.force,
        )

        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(f"\n[SUCCESS] Initialized CAD Project '{res.project_name}' in: {res.project_dir}\n")
            print(f"  * Config File:   {Path(res.config_file).name}")
            print(f"  * Scenes Dir:    {res.scenes_dir}/ ({len(res.scenes_discovered)} scene(s) available)")
            print(f"  * Default Scene: {res.default_scene}")
            print(f"  * Export Dir:    {res.export_dir}/")
            print(f"  * Printer Bed:   {res.printer_bed}")
            if res.skill_installed:
                print(f"  * Agent Skill:   {res.skill_installed}")

            if res.created_files:
                print(f"\n  Created ({len(res.created_files)}):")
                for cf in res.created_files:
                    print(f"    + {Path(cf).name}")

            if res.skipped_files and not args.force:
                print(f"\n  Kept existing ({len(res.skipped_files)}):")
                for sf in res.skipped_files:
                    print(f"    = {Path(sf).name}")

            print("\n[READY] Ready to model! Run 'view.bat' or 'cad' to launch viewport, 'check.bat' to validate.\n")
        return 0

    except Exception as e:
        if args.json:
            print(json.dumps({"error": str(e)}), file=sys.stderr)
        else:
            print(f"[ERROR] Failed to initialize CAD project: {e}", file=sys.stderr)
        return 1


def run_config_cli(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for 'cad config' subcommands."""
    args_list = list(argv or sys.argv[1:])
    subcmd = args_list[0].lower() if args_list and not args_list[0].startswith("-") else "show"
    sub_args = args_list[1:] if args_list and not args_list[0].startswith("-") else args_list

    if subcmd in ("schema", "--schema"):
        parser = argparse.ArgumentParser(prog="cad config schema", description="Dump workspace configuration JSON schema.")
        parser.add_argument("--json", action="store_true", default=True, help="Output as JSON (default: True)")
        print(json.dumps(WORKSPACE_CONFIG_SCHEMA, indent=2))
        return 0

    if subcmd in ("path", "file"):
        p = find_workspace_config_file()
        if p:
            print(str(p))
            return 0
        print("[INFO] No CAD workspace configuration file (.cadrc, cad.config.json, pyproject.toml) found.", file=sys.stderr)
        return 1

    if subcmd in ("validate", "check"):
        p = find_workspace_config_file()
        if not p:
            print("[ERROR] No configuration file found in workspace.", file=sys.stderr)
            return 1
        cfg = load_workspace_config(config_file=p)
        print(f"=== Validating Configuration: {p} ===")
        issues: List[str] = []
        # Check scenes_dir / scenes_dirs
        from .config import _extract_scenes_dirs_from_config
        s_dirs = _extract_scenes_dirs_from_config(cfg)
        if not s_dirs:
            issues.append("Missing 'scenes_dir' (or 'scenes_dirs') key in configuration.")
        else:
            for sd in s_dirs:
                if not Path(sd).is_dir():
                    issues.append(f"Configured scenes directory does not exist: {sd}")
        
        # Check printer bed
        bed = cfg.get("printer_bed")
        if bed:
            from .analysis import PrinterBedSpec
            spec = PrinterBedSpec.from_name_or_dimensions(bed)
            print(f"  * Resolved Printer Bed: {spec.name} ({spec.size_x:g}x{spec.size_y:g}x{spec.size_z:g} mm)")

        if issues:
            print("\n[FAIL] Configuration Issues Found:")
            for issue in issues:
                print(f"  - {issue}")
            return 1
        print("\n[OK] Configuration is valid!")
        return 0

    if subcmd in ("set", "get", "reset"):
        from .config import (
            DEFAULT_EDITOR_SETTINGS,
            get_global_settings_path,
            get_workspace_settings_path,
            load_editor_settings,
            reset_editor_settings,
            save_editor_settings,
        )

        def _parse_cli_val(raw_val: str) -> Any:
            s = str(raw_val).strip()
            low = s.lower()
            if low in ("true", "yes", "on"):
                return True
            if low in ("false", "no", "off"):
                return False
            try:
                return json.loads(s)
            except Exception:
                return s

        if subcmd == "set":
            p = argparse.ArgumentParser(
                prog="cad config set",
                description="Set an editor setting in workspace (.cad/settings.json) or global defaults.",
            )
            p.add_argument("key", help="Setting key (e.g. selection_highlight_mode, show_selection_badge, render_mode)")
            p.add_argument("value", help="Value (e.g. Silhouette, false, 1.5)")
            p.add_argument("--global", dest="is_global", action="store_true", help="Save to global user defaults (all workspaces)")
            p.add_argument("--config-dir", dest="config_dir", default=None, help="Target workspace directory")
            p.add_argument("--json", action="store_true", help="Output JSON")
            ns = p.parse_args(sub_args)
            norm_key = str(ns.key).strip().lower().replace("-", "_")
            val = _parse_cli_val(ns.value)
            scope = "global" if ns.is_global else "workspace"
            saved_path = save_editor_settings(
                {norm_key: val},
                scope=scope,
                config_dir=ns.config_dir,
                prune_workspace_overrides=ns.is_global,
            )
            if ns.json:
                print(json.dumps({"status": "ok", "scope": scope, "key": norm_key, "value": val, "file": str(saved_path)}, indent=2))
            else:
                print(f"[OK] Set {norm_key} = {val!r} ({scope}: {saved_path})")
            return 0

        if subcmd == "get":
            p = argparse.ArgumentParser(prog="cad config get", description="Read an effective editor setting.")
            p.add_argument("key", help="Setting key")
            p.add_argument("--config-dir", dest="config_dir", default=None, help="Target workspace directory")
            p.add_argument("--json", action="store_true", help="Output JSON")
            ns = p.parse_args(sub_args)
            norm_key = str(ns.key).strip().lower().replace("-", "_")
            eff = load_editor_settings(config_dir=ns.config_dir)
            if norm_key not in eff:
                print(f"[ERROR] Unknown setting key: {norm_key}", file=sys.stderr)
                return 1
            if ns.json:
                print(json.dumps({"key": norm_key, "value": eff[norm_key]}, indent=2))
            else:
                print(f"{eff[norm_key]}")
            return 0

        if subcmd == "reset":
            p = argparse.ArgumentParser(prog="cad config reset", description="Reset workspace or global editor settings.")
            p.add_argument("--global", dest="is_global", action="store_true", help="Reset global user defaults instead of workspace")
            p.add_argument("--config-dir", dest="config_dir", default=None, help="Target workspace directory")
            p.add_argument("--json", action="store_true", help="Output JSON")
            ns = p.parse_args(sub_args)
            scope = "global" if ns.is_global else "workspace"
            cleared_path = reset_editor_settings(scope=scope, config_dir=ns.config_dir)
            if ns.json:
                print(json.dumps({"status": "ok", "scope": scope, "file": str(cleared_path)}, indent=2))
            else:
                print(f"[OK] Reset {scope} editor settings ({cleared_path})")
            return 0

    # Default: show / list
    parser = argparse.ArgumentParser(prog="cad config show", description="Inspect active CAD workspace configuration.")
    parser.add_argument("--json", action="store_true", help="Output in machine-readable JSON format")
    parsed = parser.parse_args(sub_args)

    from .config import get_global_settings_path, get_workspace_settings_path, load_editor_settings
    cf = find_workspace_config_file()
    cfg = load_workspace_config(config_file=cf)
    editor_eff = load_editor_settings(config_file=cf)
    ws_settings_path = get_workspace_settings_path(config_file=cf)
    gl_settings_path = get_global_settings_path()

    if parsed.json:
        data = {
            "config_file": str(cf) if cf else None,
            "values": cfg,
            "workspace_settings_file": str(ws_settings_path),
            "global_settings_file": str(gl_settings_path),
            "editor_settings": editor_eff,
        }
        print(json.dumps(data, indent=2))
    else:
        print("=== Active CAD Workspace Configuration ===")
        print(f"Configuration File: {cf if cf else 'None (using engine defaults)'}")
        print(f"Workspace Settings: {ws_settings_path}")
        print(f"Global Settings   : {gl_settings_path}\n")
        if cfg:
            for k, v in cfg.items():
                if not k.startswith("_"):
                    print(f"  * {k}: {v}")
        else:
            print("  (Empty workspace configuration. Run 'cad init' to configure this workspace.)")
    return 0


def main(argv: Optional[Sequence[str]] = None):
    sys.exit(run_init_cli(argv))


if __name__ == "__main__":
    main()
