"""
Dynamic CLI argument parser for headless CAD Save (`cad-save`).

Mirrors :mod:`cad.core.bridge.cli_parser`: dynamically discovers command classes
from :mod:`cad.save.commands`, collects their command-specific arguments, and
supports both explicit subcommands (``cad-save export ...``, ``cad-save preview ...``,
``cad-save analyze ...``, ``cad-save scenes ...``) and legacy flag-driven
invocations (``cad-save -s my_scene -o out.stl -i preview.png``).
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Mapping, Optional, Sequence

from cad.version import __version__

from .commands import SaveCommand, get_command_map

CATEGORY_ORDER = ("Discovery", "Export", "Rendering", "Analysis", "General")

EXAMPLES_TEXT = """\
examples:
  # Explicit subcommands
  cad-save scenes --json
  cad-save export -s assembly_demo -o output/model.stl --merge
  cad-save preview -s my_scene -i preview.png --views front,side,iso --xray-bones
  cad-save analyze -s my_scene --printer-bed bambu --json

  # Save to memory and return/stream bytes without writing to disk
  cad-save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" --memory --format stl
  cad-save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" -o - > model.stl
  cad-save --code "from cad.scene import BoxModel; model = BoxModel(20, 20, 10)" --memory --json

  # Combined legacy flags (runs analyze + export + preview in one pass)
  cad-save -s my_scene -o output/model.stl -i preview.png --analyze-print
"""


def build_epilog(command_map: Mapping[str, SaveCommand]) -> str:
    """Build grouped CLI help epilog from registered save command metadata."""
    unique_commands: List[SaveCommand] = []
    seen_ids: set[int] = set()
    for cmd in command_map.values():
        if id(cmd) not in seen_ids:
            seen_ids.add(id(cmd))
            unique_commands.append(cmd)

    grouped: Dict[str, List[SaveCommand]] = {}
    for cmd in unique_commands:
        grouped.setdefault(cmd.category, []).append(cmd)

    ordered_categories = list(CATEGORY_ORDER) + [
        cat for cat in sorted(grouped.keys()) if cat not in CATEGORY_ORDER
    ]

    lines: List[str] = ["commands:"]
    for category in ordered_categories:
        cmds = grouped.get(category)
        if not cmds:
            continue
        lines.append(f"  # {category}")
        for cmd in sorted(cmds, key=lambda c: c.name):
            label = cmd.help_label()
            lines.append(f"  {label:<25} {cmd.help}")
        lines.append("")

    lines.append(EXAMPLES_TEXT)
    return "\n".join(lines)


def register_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Register scene selection, geometry preprocessing, and global options."""
    parser.add_argument(
        "-s",
        "-f",
        "--scene",
        "--scene-file",
        dest="scene",
        type=str,
        default=None,
        help="Scene name, stem, or direct file path (.py) to start or load.",
    )
    parser.add_argument(
        "--code",
        type=str,
        default=None,
        help="In-memory Python scene code string, or '-' to read from standard input.",
    )
    parser.add_argument(
        "-d",
        "--scenes-dir",
        type=str,
        default=None,
        help="Directory to scan for scene files (default: cad/scenes).",
    )
    parser.add_argument(
        "--primitive",
        "--primitives",
        nargs="+",
        default=None,
        help="Target primitive name(s) when loading test scene (e.g. 'Box', 'Sphere').",
    )
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        help="Override a scene parameter before evaluation (repeatable, e.g. --param pose='Wave Hello').",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results, scene lists, and diagnostics in structured JSON format.",
    )
    parser.add_argument(
        "--printer-bed",
        type=str,
        default=None,
        help="Target 3D printer bed preset or dimensions ('bambu', 'prusa', 'k1', 'ender3', 'voron350', or '250x210x220').",
    )
    parser.add_argument(
        "--auto-orient",
        action="store_true",
        help="Optimize 3D print orientation to minimize support volume and maximize bed contact before export.",
    )
    parser.add_argument(
        "--exploded",
        "--explode-ratio",
        dest="explode_ratio",
        type=float,
        default=None,
        help="Set assembly exploded view ratio between 0.0 (fully assembled) and 1.0 (fully exploded).",
    )
    parser.add_argument(
        "--view",
        "--gui",
        "--start-viewer",
        dest="start_viewer",
        action="store_true",
        default=None,
        help="Launch the interactive Dear PyGui 3D viewer after operations.",
    )
    parser.add_argument(
        "--no-view",
        dest="start_viewer",
        action="store_false",
        help="Do not launch the 3D viewer (default when saving STL or image).",
    )
    parser.add_argument(
        "--no-progress",
        dest="progress",
        action="store_false",
        default=True,
        help="Disable live terminal progress bar.",
    )

    # Exact Mesh Boolean Merging (Manifold3D)
    exact_group = parser.add_argument_group("Exact Mesh Boolean Merging (Manifold3D)")
    exact_group.add_argument(
        "-m",
        "--merge",
        "--boolean-merge",
        "--exact-merge",
        dest="boolean_merge",
        action="store_true",
        default=None,
        help="Perform exact 2-manifold CSG boolean union across all objects using Manifold3D.",
    )

    # SDF Group Merge & Remesh
    sdf_group = parser.add_argument_group("SDF Group Meshing & CSG Operations")
    sdf_group.add_argument(
        "--sdf-merge",
        "--merge-sdf",
        "--sdf-op",
        "--sdf-operation",
        dest="sdf_merge",
        nargs="?",
        const="union",
        default=None,
        help="Put all objects into an SDFGroup and merge them (union, smooth_union, difference, etc.).",
    )
    sdf_group.add_argument(
        "--sdf-voxel-size",
        "--voxel-size",
        dest="sdf_voxel_size",
        type=float,
        default=None,
        help="Voxel sampling step size in millimeters (default: from config or 0.5 mm).",
    )
    sdf_group.add_argument(
        "--sdf-res",
        "--sdf-resolution",
        dest="sdf_res",
        type=str,
        default=None,
        help="Optional explicit grid resolution count (e.g. 48 or '48x48x48').",
    )
    sdf_group.add_argument(
        "--sdf-k",
        "--sdf-radius",
        "--sdf-smoothness",
        dest="sdf_k",
        type=float,
        default=4.0,
        help="Smooth blend radius (k) or chamfer radius (r) in millimeters. Default: 4.0 mm.",
    )
    sdf_group.add_argument(
        "--sdf-simplify",
        dest="sdf_simplify",
        action="store_true",
        default=True,
        help="Enable post-meshing mesh decimation via MeshSimplifier (default: True).",
    )
    sdf_group.add_argument(
        "--no-sdf-simplify",
        dest="sdf_simplify",
        action="store_false",
        help="Disable post-meshing mesh decimation.",
    )
    sdf_group.add_argument(
        "--sdf-backend",
        dest="sdf_backend",
        type=str,
        default="auto",
        choices=["auto", "pyvista", "custom"],
        help="Simplifier backend after SDF meshing ('auto', 'pyvista', 'custom').",
    )
    sdf_group.add_argument(
        "--sdf-origin-mode",
        dest="sdf_origin_mode",
        type=str,
        default=None,
        choices=["ground", "center"],
        help="Origin alignment for the merged SDF mesh: 'ground' or 'center'.",
    )
    sdf_group.add_argument(
        "--sdf-chunk-size",
        "--chunk-size",
        dest="sdf_chunk_size",
        type=int,
        default=None,
        help="Chunk block size in cells (e.g. 64) for bounded memory meshing.",
    )
    sdf_group.add_argument(
        "--workers",
        dest="workers",
        type=int,
        default=None,
        help="Number of parallel worker threads for chunk meshing.",
    )

    # Cavity Detection & Solidify Plugging
    solidify_group = parser.add_argument_group("Cavity Detection & Solidify Plugging")
    solidify_group.add_argument(
        "--solidify",
        "--fill-cavity",
        "--plug-cavity",
        dest="solidify",
        action="store_true",
        default=False,
        help="Detect internal enclosed cavities/hollow spaces and plug them with boolean union before export.",
    )
    solidify_group.add_argument(
        "--plug-indices",
        "--plug-index",
        dest="plug_indices",
        type=str,
        default=None,
        help="Comma-separated list of 1-based cavity indices to plug (e.g. '1' or '1,3').",
    )
    solidify_group.add_argument(
        "--cavity-min-vol",
        dest="cavity_min_vol",
        type=float,
        default=50.0,
        help="Minimum cavity volume in mm³ to detect/plug (default: 50.0 mm³).",
    )
    solidify_group.add_argument(
        "--cavity-axis",
        dest="cavity_axis",
        type=str,
        default="Z",
        choices=["X", "Y", "Z"],
        help="Slicing axis for layer-based cavity detection (default: 'Z').",
    )
    solidify_group.add_argument(
        "--cavity-algorithm",
        "--cavity-algo",
        dest="cavity_algorithm",
        type=str,
        default="manifold",
        choices=["manifold", "linear_slice", "step_slice"],
        help="Algorithm for cavity detection: 'manifold', 'linear_slice', or 'step_slice'.",
    )
    solidify_group.add_argument(
        "--auto-cap",
        dest="cavity_auto_cap",
        action="store_true",
        default=False,
        help="Automatically cap boundary openings at max-z/min-z in manifold cavity mode.",
    )
    solidify_group.add_argument(
        "--no-auto-cap",
        dest="cavity_auto_cap",
        action="store_false",
        help="Disable auto-capping of boundary openings.",
    )
    solidify_group.add_argument(
        "--cavity-max-z",
        "--max-coord",
        dest="cavity_max_coord",
        type=float,
        default=None,
        help="Upper bound coordinate cutoff along cavity slicing axis in mm.",
    )
    solidify_group.add_argument(
        "--cavity-min-z",
        "--min-coord",
        dest="cavity_min_coord",
        type=float,
        default=None,
        help="Lower bound coordinate cutoff along cavity slicing axis in mm.",
    )
    solidify_group.add_argument(
        "--cavity-step",
        dest="cavity_step",
        type=float,
        default=0.5,
        help="Layer slicing distance step in mm for slice-based cavity detection (default: 0.5 mm).",
    )

    parser.add_argument(
        "--config-dir",
        type=str,
        default=None,
        help="Directory containing CAD workspace configuration (.cadrc, cad.config.json, pyproject.toml).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Direct path to configuration file (.cadrc, .json, .toml).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable step-by-step diagnostic pipeline tracing and print full call stacks on errors.",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Alias for --debug.",
    )


def build_arg_parser(
    command_map: Optional[Mapping[str, SaveCommand]] = None,
) -> argparse.ArgumentParser:
    """Construct the unified ArgumentParser for `cad-save`."""
    commands = command_map if command_map is not None else get_command_map()
    parser = argparse.ArgumentParser(
        prog="cad-save",
        description="3D CAD Toolkit CLI: Headless Scene Exporter, Snapshot Generator & Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=build_epilog(commands),
    )
    parser.add_argument(
        "-v",
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show program's version number and exit.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default=None,
        choices=sorted(commands.keys()),
        help="Optional explicit subcommand (e.g. 'export', 'preview', 'analyze', 'scenes').",
    )

    register_common_arguments(parser)

    # Dynamically collect command-specific arguments from all discovered SaveCommand classes
    seen_ids: set[int] = set()
    for cmd in commands.values():
        if id(cmd) in seen_ids:
            continue
        seen_ids.add(id(cmd))
        cmd.register_arguments(parser)

    return parser


def parse_save_args(
    argv: Optional[Sequence[str]] = None,
    command_map: Optional[Mapping[str, SaveCommand]] = None,
) -> argparse.Namespace:
    """Parse `cad-save` CLI arguments (supports optional leading subcommand or legacy flags)."""
    commands = command_map if command_map is not None else get_command_map()
    parser = build_arg_parser(command_map=commands)
    args = parser.parse_args(list(argv) if argv is not None else None)
    return args
