"""
Command-line manager for installing, updating, and inspecting AI-Toolkit subprojects.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from typing import Callable, Sequence

from ai_toolkit import __version__
from ai_toolkit.registry import SUBPROJECTS, Subproject, get_installed_version, parse_target

PipRunner = Callable[[list[str]], int]
CmdRunner = Callable[[list[str]], int]


def _default_pip_runner(pip_args: list[str]) -> int:
    return subprocess.call([sys.executable, "-m", "pip", *pip_args])


def _default_cmd_runner(cmd: list[str]) -> int:
    return subprocess.call(cmd)


def _resolve_targets(targets: Sequence[str]) -> list[str]:
    """Expand 'all' and validate subproject specs into deduplicated pip requirement strings."""
    specs: list[str] = []
    seen: set[str] = set()

    for raw in targets:
        if raw.strip().lower() == "all":
            for sub in SUBPROJECTS.values():
                if sub.package not in seen:
                    seen.add(sub.package)
                    specs.append(sub.package)
        else:
            _, pip_spec = parse_target(raw)
            if pip_spec not in seen:
                seen.add(pip_spec)
                specs.append(pip_spec)

    return specs


def _resolve_subprojects(targets: Sequence[str]) -> list[Subproject]:
    """Expand 'all' or subproject names into deduplicated Subproject objects."""
    resolved: list[Subproject] = []
    seen: set[str] = set()

    for raw in targets:
        if raw.strip().lower() == "all":
            for sub in SUBPROJECTS.values():
                if sub.name not in seen:
                    seen.add(sub.name)
                    resolved.append(sub)
        else:
            sub, _ = parse_target(raw)
            if sub.name not in seen:
                seen.add(sub.name)
                resolved.append(sub)

    return resolved


def _cmd_list(args: argparse.Namespace) -> int:
    rows = []
    for sub in SUBPROJECTS.values():
        installed_ver = get_installed_version(sub.package)
        if args.installed and installed_ver is None:
            continue
        rows.append(
            {
                "name": sub.name,
                "package": sub.package,
                "installed": installed_ver is not None,
                "version": installed_ver,
                "commands": list(sub.commands),
                "extras": list(sub.extras),
                "description": sub.description,
            }
        )

    if args.json:
        print(json.dumps({"ai_toolkit_version": __version__, "subprojects": rows}, indent=2))
        return 0

    print(f"ai-toolkit {__version__}\n")
    if not rows:
        print("No subprojects are currently installed.")
        return 0

    print(f"{'SUBPROJECT':<12} {'STATUS':<16} {'PACKAGE':<28} {'COMMANDS'}")
    print("-" * 86)
    for row in rows:
        status = f"v{row['version']}" if row["installed"] else "not installed"
        cmds = ", ".join(row["commands"]) if row["commands"] else "-"
        print(f"{row['name']:<12} {status:<16} {row['package']:<28} {cmds}")
    return 0


def _run_pip_action(
    pip_args: list[str],
    *,
    dry_run: bool,
    pip_runner: PipRunner,
) -> int:
    if dry_run:
        print("Dry run:", " ".join([sys.executable, "-m", "pip", *pip_args]))
        return 0
    return pip_runner(pip_args)


def _cmd_install(args: argparse.Namespace, pip_runner: PipRunner) -> int:
    try:
        specs = _resolve_targets(args.targets)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    pip_args = ["install"]
    if args.upgrade:
        pip_args.append("--upgrade")
    pip_args.extend(specs)
    return _run_pip_action(pip_args, dry_run=args.dry_run, pip_runner=pip_runner)


def _cmd_update(args: argparse.Namespace, pip_runner: PipRunner) -> int:
    if args.targets:
        try:
            specs = _resolve_targets(args.targets)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
    else:
        specs = [
            sub.package
            for sub in SUBPROJECTS.values()
            if get_installed_version(sub.package) is not None
        ]

    if args.include_self:
        specs.insert(0, "sanchousf-ai-toolkit")

    if not specs:
        print("No installed subprojects found to update. Use 'ai-toolkit install all' to install.")
        return 0

    pip_args = ["install", "--upgrade", *specs]
    return _run_pip_action(pip_args, dry_run=args.dry_run, pip_runner=pip_runner)


def _cmd_uninstall(args: argparse.Namespace, pip_runner: PipRunner) -> int:
    try:
        specs = _resolve_targets(args.targets)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    # Strip any extras for uninstall (pip uninstall expects distribution names)
    dist_names = [spec.split("[", 1)[0] for spec in specs]
    installed = [name for name in dist_names if get_installed_version(name) is not None]
    if not installed:
        print("None of the specified subprojects are currently installed.")
        return 0

    pip_args = ["uninstall"]
    if args.yes:
        pip_args.append("-y")
    pip_args.extend(installed)
    return _run_pip_action(pip_args, dry_run=args.dry_run, pip_runner=pip_runner)


def _cmd_install_skills(args: argparse.Namespace, cmd_runner: CmdRunner) -> int:
    if args.targets:
        try:
            selected = _resolve_subprojects(args.targets)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        to_install = [sub for sub in selected if get_installed_version(sub.package) is not None]
        skipped = [sub.name for sub in selected if get_installed_version(sub.package) is None]
        if skipped:
            print(
                f"Skipping uninstalled subproject(s): {', '.join(skipped)}. "
                "Install them first with 'ai-toolkit install <name>'.",
                file=sys.stderr,
            )
            if not to_install:
                return 1
    else:
        to_install = [
            sub for sub in SUBPROJECTS.values() if get_installed_version(sub.package) is not None
        ]
        if not to_install:
            print("No installed subprojects found. Install one first with 'ai-toolkit install all'.")
            return 0

    exit_code = 0
    for sub in to_install:
        if not sub.skill_install_args:
            print(f"Subproject '{sub.name}' does not provide bundled skills.")
            continue
        cmd = [sys.executable, *sub.format_skill_install_args(scope=args.scope, agent=args.agent)]
        if args.dry_run:
            print("Dry run:", " ".join(cmd))
            continue
        rc = cmd_runner(cmd)
        if rc != 0:
            exit_code = rc
    return exit_code


def _cmd_version(args: argparse.Namespace) -> int:
    if args.json:
        print(json.dumps({"package": "sanchousf-ai-toolkit", "version": __version__}, indent=2))
        return 0
    print(f"sanchousf-ai-toolkit {__version__}")
    return 0


def _cmd_help(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    subparsers_map: dict[str, argparse.ArgumentParser],
) -> int:
    if args.topic:
        sub = subparsers_map.get(args.topic)
        if sub is None:
            print(f"Unknown command: {args.topic}", file=sys.stderr)
            parser.print_help()
            return 2
        sub.print_help()
        return 0
    parser.print_help()
    return 0


def build_parser() -> tuple[argparse.ArgumentParser, dict[str, argparse.ArgumentParser]]:
    """Create the argument parser and subparser map for the ai-toolkit CLI."""
    parser = argparse.ArgumentParser(
        prog="ai-toolkit",
        description="Manage AI-Toolkit subprojects (install, update, list, uninstall, install-skills).",
    )
    parser.add_argument(
        "-v",
        "-V",
        "--version",
        action="version",
        version=f"sanchousf-ai-toolkit {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers_map: dict[str, argparse.ArgumentParser] = {}

    list_p = subparsers.add_parser("list", aliases=["status"], help="List available and installed subprojects")
    list_p.add_argument("-i", "--installed", action="store_true", help="Show only currently installed subprojects")
    list_p.add_argument("--json", action="store_true", help="Output status as JSON")
    subparsers_map["list"] = list_p
    subparsers_map["status"] = list_p

    install_p = subparsers.add_parser("install", help="Install one or more subprojects (or 'all')")
    install_p.add_argument(
        "targets",
        nargs="+",
        help="Subproject name(s) (e.g. cad, cad[remesh], video) or 'all'",
    )
    install_p.add_argument("-U", "--upgrade", action="store_true", help="Upgrade if already installed")
    install_p.add_argument("--dry-run", action="store_true", help="Print the pip command without running it")
    subparsers_map["install"] = install_p

    update_p = subparsers.add_parser("update", aliases=["upgrade"], help="Update installed or specified subprojects")
    update_p.add_argument(
        "targets",
        nargs="*",
        help="Optional subproject name(s) or 'all' (defaults to all currently installed subprojects)",
    )
    update_p.add_argument("--self", dest="include_self", action="store_true", help="Also update sanchousf-ai-toolkit")
    update_p.add_argument("--dry-run", action="store_true", help="Print the pip command without running it")
    subparsers_map["update"] = update_p
    subparsers_map["upgrade"] = update_p

    uninstall_p = subparsers.add_parser("uninstall", help="Uninstall one or more subprojects (or 'all')")
    uninstall_p.add_argument("targets", nargs="+", help="Subproject name(s) or 'all'")
    uninstall_p.add_argument("-y", "--yes", action="store_true", help="Do not ask for confirmation")
    uninstall_p.add_argument("--dry-run", action="store_true", help="Print the pip command without running it")
    subparsers_map["uninstall"] = uninstall_p

    skills_p = subparsers.add_parser(
        "install-skills",
        aliases=["install-skill"],
        help="Install bundled agent skills for installed subprojects",
    )
    skills_p.add_argument(
        "targets",
        nargs="*",
        help="Optional subproject name(s) or 'all' (defaults to all currently installed subprojects)",
    )
    skills_p.add_argument(
        "-s",
        "--scope",
        "--destination",
        default="workspace",
        help="Skill install scope: 'workspace' (default), 'global', 'print', or custom path",
    )
    skills_p.add_argument(
        "-a",
        "--agent",
        default="antigravity",
        help="Target AI agent convention (e.g. antigravity, claude, cursor, windsurf, copilot)",
    )
    skills_p.add_argument("--dry-run", action="store_true", help="Print the commands without running them")
    subparsers_map["install-skills"] = skills_p
    subparsers_map["install-skill"] = skills_p

    version_p = subparsers.add_parser("version", help="Show ai-toolkit version")
    version_p.add_argument("--json", action="store_true", help="Output version as JSON")
    subparsers_map["version"] = version_p

    help_p = subparsers.add_parser("help", help="Show help for ai-toolkit or a specific command")
    help_p.add_argument("topic", nargs="?", help="Optional command name to show help for")
    subparsers_map["help"] = help_p

    return parser, subparsers_map


def main(
    argv: Sequence[str] | None = None,
    pip_runner: PipRunner | None = None,
    cmd_runner: CmdRunner | None = None,
) -> int:
    """Entry point for the ai-toolkit CLI."""
    parser, subparsers_map = build_parser()
    args = parser.parse_args(argv)
    p_runner = pip_runner or _default_pip_runner
    c_runner = cmd_runner or _default_cmd_runner

    if args.command in ("list", "status"):
        return _cmd_list(args)
    if args.command == "install":
        return _cmd_install(args, p_runner)
    if args.command in ("update", "upgrade"):
        return _cmd_update(args, p_runner)
    if args.command == "uninstall":
        return _cmd_uninstall(args, p_runner)
    if args.command in ("install-skills", "install-skill"):
        return _cmd_install_skills(args, c_runner)
    if args.command == "version":
        return _cmd_version(args)
    if args.command == "help":
        return _cmd_help(args, parser, subparsers_map)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
