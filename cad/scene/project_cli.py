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
from cad.scene.inspect import _format_bytes, inspect_package
from cad.scene.package import DEFAULT_CADIGNORE_CONTENT, pack_project, unpack_package
from cad.scene.signing import (
    add_trusted_key,
    generate_keypair_files,
    list_trusted_keys,
    remove_trusted_key,
    resolve_keypair_paths,
    sign_content_digest,
)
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

    Args:
        target_dir: Directory to initialize as a new CAD project.
        name: Display name for the project, package, scene, or trusted key.
        trust: If ``True``, register the newly initialized directory as a Trusted Project Folder.
        registry_path: Optional override path to the host-owned trust or approvals registry JSON file.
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
    CADPaths.ignore_file_path(dest).write_text(
        DEFAULT_CADIGNORE_CONTENT,
        encoding="utf-8",
    )

    if trust:
        add_trusted_project(dest, registry_path=registry_path)
    return dest


def init_cadignore(project_dir: Path) -> Path:
    """
    Write a default ``.cadignore`` file inside an existing project directory.

    Raises:
        FileNotFoundError: If ``project_dir`` does not exist or is not a directory.
        FileExistsError: If ``.cadignore`` already exists in ``project_dir``.

    Args:
        project_dir: Path to the CAD project directory.
    """
    dest = Path(project_dir).expanduser().resolve()
    if not dest.is_dir():
        raise FileNotFoundError(f"Project directory does not exist: {dest}")
    ignore_path = CADPaths.ignore_file_path(dest)
    if ignore_path.exists():
        raise FileExistsError(
            f"{CADPaths.IGNORE_FILE} already exists at {ignore_path}. "
            "Edit it directly or remove it first if you want to regenerate defaults."
        )
    ignore_path.write_text(DEFAULT_CADIGNORE_CONTENT, encoding="utf-8")
    return ignore_path


def run_project_cli(argv: Sequence[str]) -> int:
    """
    Execute the ``cad project`` subcommand CLI (init, pack, unpack, inspect, init-ignore).

    Args:
        argv: Command-line argument sequence (excluding program name).
    """
    parser = argparse.ArgumentParser(
        prog="cad project",
        description=(
            "Create, package, and unpack isolated CAD projects (.cadpkg).\n"
            "\n"
            "Run `cad project <command> --help` for full options on any subcommand."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Commands & Arguments:\n"
            "  init <directory> [--name NAME] [--no-trust]\n"
            "      Create a new empty project skeleton (cad_project.json, scenes/main.py, assets/).\n"
            "      --name NAME       Display name in cad_project.json & scene selector (default: folder name).\n"
            "      --no-trust        Skip registering the folder as trusted (default: auto-trusted).\n"
            "\n"
            "  pack <directory> [-o OUTPUT] [--include-cache] [--entry REL_PATH] [--name NAME]\n"
            "       [--exclude GLOB]... [--no-default-ignore]\n"
            "      Bundle a project directory into a shareable, self-contained .cadpkg archive.\n"
            "      -o, --output PATH   Destination .cadpkg path (default: <parent>/<folder_name>.cadpkg).\n"
            "      --include-cache     Bundle .cad/cache/*.npz for instant loading (default: excluded).\n"
            "      --entry REL_PATH    Default scene opened in viewer (default: first .py scene alphabetically).\n"
            "      --name NAME         Package display name in manifest.json (default: folder name).\n"
            "      -e, --exclude GLOB  Exclude matching files/folders (repeatable; complements .cadignore).\n"
            "      --no-default-ignore Do not apply built-in exclusions when no .cadignore file exists.\n"
            "      --sign [KEY_FILE]   Sign manifest with an Ed25519 key (if omitted: uses ~/.cad/.cadkey.json).\n"
            "\n"
            "  unpack <package> <directory> [--trust]\n"
            "      Safely extract a .cadpkg archive into an empty directory for editing.\n"
            "      --trust           Also register unpacked folder as trusted (default: untrusted).\n"
            "\n"
            "  inspect <package> [--json] [--no-files]\n"
            "      Pre-flight inspect a .cadpkg without running any code (lists files, asset/cache\n"
            "      sizes, and flags suspicious Python AST imports/calls).\n"
            "      --json            Print machine-readable JSON inspection report.\n"
            "      --no-files        Omit individual file listing from text output.\n"
            "\n"
            "  init-ignore [directory]\n"
            "      Create a default .cadignore file inside an existing project directory\n"
            "      (fails with an error if .cadignore already exists; defaults to '.').\n"
            "\n"
            "Examples:\n"
            "  cad project init ./my_robot --name \"My Robot\"\n"
            "  cad project init-ignore ./existing_project\n"
            "  cad project pack ./my_robot -o my_robot.cadpkg --include-cache\n"
            "  cad project pack ./my_robot --entry scenes/assembly.py\n"
            "  cad project inspect my_robot.cadpkg\n"
            "  cad project unpack my_robot.cadpkg ./my_robot_edit --trust\n"
        ),
    )
    sub = parser.add_subparsers(dest="action", metavar="<command>", required=True)

    p_init = sub.add_parser(
        "init",
        help="Create a new empty CAD project and register it as trusted",
        description="Scaffold a new empty CAD project (cad_project.json, scenes/main.py, assets/) and register it as trusted.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  cad project init ./my_robot\n"
            "  cad project init ./my_robot --name \"My Robot\"\n"
            "  cad project init ./scratch_proj --no-trust\n"
        ),
    )
    p_init.add_argument("directory", help="Path to a new or empty project directory (required; fails if non-empty)")
    p_init.add_argument("--name", default=None, help="Display name in cad_project.json & scenes/main.py (if omitted: uses folder name)")
    p_init.add_argument("--no-trust", action="store_true", help="Do not register as a Trusted Project Folder (if omitted: auto-registers as trusted)")

    p_pack = sub.add_parser(
        "pack",
        help="Pack a project directory into a shareable .cadpkg archive",
        description=(
            "Bundle a CAD project folder into a shareable .cadpkg archive. Honors .cadignore "
            "(or built-in defaults when no .cadignore exists) plus --exclude globs, and runs a "
            "zero-execution post-pack security check."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  cad project pack ./my_robot\n"
            "  cad project pack ./my_robot -o dist/my_robot.cadpkg --include-cache\n"
            "  cad project pack ./my_robot --exclude \"scratch/*\" --exclude \"*.blend1\"\n"
            "  cad project pack ./my_robot --entry scenes/enclosure.py --name \"Enclosure v2\"\n"
        ),
    )
    p_pack.add_argument("directory", help="Source CAD project directory containing .py scenes (required)")
    p_pack.add_argument("-o", "--output", default=None, help="Output .cadpkg file path (if omitted: creates <parent>/<folder_name>.cadpkg)")
    p_pack.add_argument(
        "--include-cache",
        action="store_true",
        help=f"Bundle {CADPaths.cache_relpath().as_posix()}/{CADPaths.CACHE_GLOB} for instant loading (if omitted: cache is excluded)",
    )
    p_pack.add_argument("--entry", default=None, help="Relative path to default entry scene .py inside project (if omitted: first .py scene alphabetically)")
    p_pack.add_argument("--name", default=None, help="Package display name stored in manifest.json (if omitted: uses folder name)")
    p_pack.add_argument(
        "-e",
        "--exclude",
        action="append",
        default=[],
        metavar="GLOB",
        help="Exclude matching file/folder glob (repeatable; supports !pattern negation, complements .cadignore)",
    )
    p_pack.add_argument(
        "--no-default-ignore",
        action="store_true",
        help=f"Disable built-in default exclusions when no {CADPaths.IGNORE_FILE} file is present",
    )
    p_pack.add_argument(
        "--sign",
        "--sign-key",
        dest="sign_key",
        nargs="?",
        const="__DEFAULT__",
        default=None,
        metavar="KEY_FILE",
        help=(
            "Sign the package with an Ed25519 private key. If KEY_FILE is omitted (`--sign`), "
            "uses the default ~/.cad/.cadkey.json (created via `cad trust new-signature`)."
        ),
    )

    p_unpack = sub.add_parser(
        "unpack",
        help="Unpack a .cadpkg archive into a clean local directory",
        description="Safely extract a .cadpkg archive (with zip-slip & symlink protection) into an empty directory.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  cad project unpack my_robot.cadpkg ./my_robot_edit\n"
            "  cad project unpack my_robot.cadpkg ./my_robot_edit --trust\n"
        ),
    )
    p_unpack.add_argument("package", help="Path to the .cadpkg archive file (required)")
    p_unpack.add_argument("directory", help="Destination empty directory to extract into (required; fails if non-empty)")
    p_unpack.add_argument("--trust", action="store_true", help="Also register the unpacked directory as trusted (if omitted: remains untrusted)")

    p_inspect = sub.add_parser(
        "inspect",
        help="Safely inspect a .cadpkg archive without executing any code",
        description=(
            "Pre-flight inspect a .cadpkg archive without extracting files or running scene code. "
            "Lists every file, scene/asset/cache sizes, and flags suspicious Python AST imports/calls."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  cad project inspect my_robot.cadpkg\n"
            "  cad project inspect my_robot.cadpkg --json\n"
            "  cad project inspect my_robot.cadpkg --no-files\n"
        ),
    )
    p_inspect.add_argument("package", help="Path to the .cadpkg archive file to inspect (required)")
    p_inspect.add_argument("--json", dest="as_json", action="store_true", help="Output inspection report as JSON")
    p_inspect.add_argument("--no-files", action="store_true", help="Hide individual file list in text output")

    p_ignore = sub.add_parser(
        "init-ignore",
        help=f"Create a default {CADPaths.IGNORE_FILE} file in an existing project directory",
        description=(
            f"Create a prefilled default {CADPaths.IGNORE_FILE} file inside an existing project directory. "
            f"Fails with an error if {CADPaths.IGNORE_FILE} already exists."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  cad project init-ignore\n"
            "  cad project init-ignore ./my_existing_project\n"
        ),
    )
    p_ignore.add_argument(
        "directory",
        nargs="?",
        default=".",
        help="Path to an existing project directory (default: current directory '.')",
    )

    args = parser.parse_args(list(argv))
    try:
        if args.action == "init":
            proj = init_trusted_project(Path(args.directory), name=args.name, trust=not args.no_trust)
            status = "and registered as Trusted Project Folder" if not args.no_trust else "(not registered as trusted)"
            print(f"[OK] Initialized CAD project at {proj} {status}")
            return 0
        if args.action == "pack":
            src_dir = Path(args.directory).resolve()
            has_ignore = CADPaths.ignore_file_path(src_dir).is_file()
            if not has_ignore and not args.no_default_ignore:
                print(
                    f"[INFO] No {CADPaths.IGNORE_FILE} found in {src_dir.name}; using default exclusions "
                    f"(run `cad project init-ignore` to create one and customize what gets packed)."
                )
            use_sign = args.sign_key is not None
            sign_key_arg: Optional[Path] = (
                None if (not use_sign or args.sign_key == "__DEFAULT__") else Path(args.sign_key)
            )
            out = pack_project(
                src_dir,
                Path(args.output) if args.output else None,
                include_cache=bool(args.include_cache),
                entry_scene=args.entry,
                name=args.name,
                exclude=args.exclude or None,
                use_default_ignore=not bool(args.no_default_ignore),
                sign_fn=(lambda digest, kp=sign_key_arg: sign_content_digest(digest, kp)) if use_sign else None,
            )
            report = inspect_package(out)
            print(
                f"[OK] Packed project into {out} "
                f"({_format_bytes(report.archive_size_bytes)}, "
                f"{report.scene_count} scene(s), {report.asset_count} asset(s), "
                f"{report.cache_count} cache file(s) | Risk: {report.risk_level.upper()})"
            )
            flagged = [f for f in report.findings if f.severity in ("high", "medium")]
            if flagged:
                print(
                    f"[WARN] Post-pack security scan flagged {len(flagged)} {report.risk_level.upper()}-risk item(s):",
                    file=sys.stderr,
                )
                for f in flagged[:10]:
                    loc = f"{f.file}:{f.line}" if f.line > 0 else f.file
                    print(f"  [{f.severity.upper()}] {loc} — {f.symbol}: {f.detail}", file=sys.stderr)
                if len(flagged) > 10:
                    print(f"  ... and {len(flagged) - 10} more (run `cad project inspect {out.name}` for full details).", file=sys.stderr)
                print(
                    f"[WARN] Tip: If any flagged files are not needed for your scene, add them to {CADPaths.IGNORE_FILE} "
                    "or pass `--exclude <pattern>` and re-pack.",
                    file=sys.stderr,
                )
            return 0
        if args.action == "unpack":
            dest = unpack_package(Path(args.package), Path(args.directory))
            if args.trust:
                add_trusted_project(dest)
                print(f"[OK] Unpacked package to {dest} and registered as Trusted Project Folder")
            else:
                print(f"[OK] Unpacked package to {dest}")
            return 0
        if args.action == "inspect":
            report = inspect_package(Path(args.package))
            if args.as_json:
                print(json.dumps(report.to_dict(), indent=2))
            else:
                print(report.format_text(show_files=not args.no_files))
            return 0
        if args.action == "init-ignore":
            created = init_cadignore(Path(args.directory))
            print(f"[OK] Created default {CADPaths.IGNORE_FILE} at {created}")
            return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


def run_trust_cli(argv: Sequence[str]) -> int:
    """
    Execute the ``cad trust`` subcommand CLI (add, remove, list, new-signature, keygen, key-add/list/remove).

    Args:
        argv: Command-line argument sequence (excluding program name).
    """
    parser = argparse.ArgumentParser(
        prog="cad trust",
        description=(
            "Manage host-owned Trusted Project Folders (stored outside project directories).\n"
            "Trusted folders still run inside the OS sandbox, scoped strictly to that folder."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Commands & Arguments:\n"
            "  list\n"
            "      List all registered Trusted Project Folders.\n"
            "\n"
            "  add <directory> [-y|--yes]\n"
            "      Trust an existing project directory (scoped OS sandbox to that folder only).\n"
            "      -y, --yes         Confirm trusting a non-empty folder without prompting.\n"
            "\n"
            "  remove <directory>\n"
            "      Remove a directory from the Trusted Project Folder registry.\n"
            "\n"
            "  new-signature [--name AUTHOR] [--file PATH] [--no-trust] [-y|--yes]\n"
            "      Create a new Ed25519 signing keypair, add it to your trusted keyring, and print the public key.\n"
            "      --name AUTHOR     Author/library display label (optional).\n"
            "      --file PATH       Output path prefix (optional; if omitted, stores .cadkey.json\n"
            "                        and .cadpub inside ~/.cad/ for zero-config `--sign`).\n"
            "      --no-trust        Do not automatically add the new public key to your trusted keyring.\n"
            "      -y, --yes         Overwrite existing key without prompting.\n"
            "\n"
            "  keygen [prefix] [--name AUTHOR]\n"
            "      Generate an Ed25519 signing keypair (<prefix>.cadkey.json + <prefix>.cadpub).\n"
            "      prefix            Output path prefix without extension (default: ./cad_author).\n"
            "                        Fails if either output file already exists.\n"
            "      --name AUTHOR     Author/library display label embedded in key metadata\n"
            "                        (default: filename part of prefix).\n"
            "\n"
            "  key-add <name> <pubkey_or_file>\n"
            "      Add a trusted author or community library Ed25519 public key to host keyring.\n"
            "      name              Local display label shown on verified packages.\n"
            "      pubkey_or_file    Path to a .cadpub file OR raw 'cadpub1:<base64url>' string.\n"
            "\n"
            "  key-list\n"
            "      List all trusted public keys (name, 16-char key_id fingerprint, public key).\n"
            "\n"
            "  key-remove <name_or_key_id>\n"
            "      Remove a trusted public key by its display name or 16-char key_id.\n"
            "\n"
            "Examples:\n"
            "  cad trust list\n"
            "  cad trust add ./my_project --yes\n"
            "  cad trust keygen ./my_studio --name \"Acme 3D Studio\"\n"
            "  cad trust key-add \"Acme 3D Studio\" ./my_studio.cadpub\n"
            "  cad trust key-add \"Community Library\" cadpub1:11qYAYKxCrfVS_7TyWQHOg7hcvPapiMlrwIaaPcHURo\n"
            "  cad trust key-list\n"
            "  cad trust key-remove \"Acme 3D Studio\"\n"
            "  cad project pack ./my_project --sign-key ./my_studio.cadkey.json\n"
        ),
    )
    sub = parser.add_subparsers(dest="action", metavar="<command>", required=True)

    p_add = sub.add_parser("add", help="Trust an existing project directory (scoped sandbox)")
    p_add.add_argument("directory", help="Path to an existing project directory (refuses home/root/Downloads/Desktop)")
    p_add.add_argument("-y", "--yes", action="store_true", help="Confirm trusting an existing non-empty directory without prompting")

    p_rm = sub.add_parser("remove", help="Remove a directory from the Trusted Project Folder registry")
    p_rm.add_argument("directory", help="Project directory path to remove")

    sub.add_parser("list", help="List all registered Trusted Project Folders")

    p_ns = sub.add_parser(
        "new-signature",
        help="Create an Ed25519 signing keypair (defaults to ~/.cad/ for `cad project pack --sign`)",
        description=(
            "Create a new Ed25519 signing keypair (.cadkey.json + .cadpub) and print the public key.\n"
            "If --file is omitted, stores .cadkey.json and .cadpub inside ~/.cad/ so they are directly "
            "visible and preserved across Python upgrades, and `cad project pack . --sign` works with no path."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  cad trust new-signature\n"
            "  cad trust new-signature --name \"My Studio\"\n"
            "  cad trust new-signature --name \"My Studio\" --file C:\\Users\\me\\my_key\n"
        ),
    )
    p_ns.add_argument("--name", default=None, help="Optional author or library display label")
    p_ns.add_argument(
        "--file",
        dest="file_prefix",
        default=None,
        help="Optional output path prefix (if omitted: stores .cadkey.json and .cadpub in ~/.cad/)",
    )
    p_ns.add_argument(
        "--no-trust",
        action="store_true",
        help="Do not automatically add the generated public key to your local trusted keyring",
    )
    p_ns.add_argument("-y", "--yes", action="store_true", help="Overwrite existing signature key without prompting")

    p_kg = sub.add_parser(
        "keygen",
        help="Generate an Ed25519 signing keypair (.cadkey.json + .cadpub)",
        description=(
            "Generate a zero-dependency RFC 8032 Ed25519 signing keypair:\n"
            "  <prefix>.cadkey.json  Private key (KEEP SECRET; pass to `cad project pack --sign-key`)\n"
            "  <prefix>.cadpub       Public key  (shareable; recipients pass to `cad trust key-add`)\n"
            "Refuses to overwrite if either file already exists."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  cad trust keygen\n"
            "  cad trust keygen ./my_studio --name \"Acme 3D Studio\"\n"
        ),
    )
    p_kg.add_argument(
        "prefix",
        nargs="?",
        default="cad_author",
        help="Base output path without extension for <prefix>.cadkey.json and <prefix>.cadpub (default: ./cad_author)",
    )
    p_kg.add_argument(
        "--name",
        default=None,
        help="Author or library display label stored in key metadata (if omitted: uses filename part of prefix)",
    )

    p_ka = sub.add_parser(
        "key-add",
        help="Add a trusted author/library Ed25519 public key to host keyring",
        description=(
            "Register an author's or community library's Ed25519 public key in the host-owned keyring "
            "so `cad project inspect` verifies packages signed by that key."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  cad trust key-add \"Acme 3D Studio\" ./my_studio.cadpub\n"
            "  cad trust key-add \"Community Library\" cadpub1:11qYAYKxCrfVS_7TyWQHOg7hcvPapiMlrwIaaPcHURo\n"
        ),
    )
    p_ka.add_argument("name", help="Local display label for this trusted author or library (required)")
    p_ka.add_argument(
        "public_key",
        help="Path to a .cadpub file OR raw 'cadpub1:<base64url>' public key string (required)",
    )

    sub.add_parser(
        "key-list",
        help="List all trusted Ed25519 public keys in host keyring",
        description="List every trusted public key (display name, 16-char key_id fingerprint, and cadpub1:... string).",
    )

    p_kr = sub.add_parser(
        "key-remove",
        help="Remove a trusted public key by name or key ID",
        description="Remove a trusted author/library public key from the host keyring by display name or 16-char key_id.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  cad trust key-remove \"Acme 3D Studio\"\n"
            "  cad trust key-remove a1b2c3d4e5f60718\n"
        ),
    )
    p_kr.add_argument("target", help="Trusted key display name OR 16-char key_id from `cad trust key-list` (required)")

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
        if args.action == "new-signature":
            priv_cand, pub_cand = resolve_keypair_paths(args.file_prefix)
            overwrite = False
            if priv_cand.exists() or pub_cand.exists():
                existing = priv_cand if priv_cand.exists() else pub_cand
                print(f"[ERROR] Signature already exists at {existing}.", file=sys.stderr)
                if args.yes:
                    overwrite = True
                elif sys.stdin.isatty():
                    resp = input("Override existing signature key? [y/N]: ").strip().lower()
                    if resp not in ("y", "yes"):
                        print("Cancelled.")
                        return 1
                    overwrite = True
                else:
                    return 1
            priv_p, pub_p, kid, pub_str = generate_keypair_files(
                args.file_prefix,
                name=args.name,
                overwrite=overwrite,
            )
            label = (
                args.name
                or (Path(args.file_prefix).expanduser().name if args.file_prefix else "default")
            ).strip() or "default"
            if not args.no_trust:
                add_trusted_key(label, pub_str)
            print(f"[OK] Created Ed25519 signature keypair (key_id={kid}):")
            print(f"  Private key (KEEP SECRET): {priv_p}")
            print(f"  Public key  (shareable):   {pub_p}")
            print(f"  Public key:                {pub_str}")
            if not args.no_trust:
                print(f"  Trusted in keyring:        {label} (key_id={kid})")
            return 0
        if args.action == "keygen":
            priv_p, pub_p, kid, pub_str = generate_keypair_files(Path(args.prefix), name=args.name)
            print(f"[OK] Generated Ed25519 keypair (key_id={kid}):")
            print(f"  Private key (KEEP SECRET): {priv_p}")
            print(f"  Public key  (shareable):   {pub_p}")
            print(f"  Public key string:         {pub_str}")
            return 0
        if args.action == "key-add":
            entry = add_trusted_key(args.name, args.public_key)
            print(f"[OK] Added trusted key '{entry['name']}' (key_id={entry['key_id']})")
            return 0
        if args.action == "key-list":
            keys = list_trusted_keys()
            if not keys:
                print("No trusted signing keys registered.")
            else:
                for k in keys:
                    print(f"{k['name']}  key_id={k['key_id']}  {k['public_key']}")
            return 0
        if args.action == "key-remove":
            if remove_trusted_key(args.target):
                print(f"[OK] Removed trusted key: {args.target}")
                return 0
            print(f"[INFO] Key not found in trusted keyring: {args.target}")
            return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


__all__ = ["init_trusted_project", "init_cadignore", "run_project_cli", "run_trust_cli"]
