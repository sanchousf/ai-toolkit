"""
CLI argument parser for CollabBridge (`cad-bridge`).

Dynamically populates valid commands and grouped help text from the discovered
command classes in :mod:`cad.core.bridge.commands`. Supports running either a
single command or a sequence of commands separated by ``--then``.
"""

from __future__ import annotations

import argparse
import sys
from typing import Dict, List, Mapping, Optional, Sequence

from cad.version import __version__

from .commands import BridgeCommand, get_command_map

BATCH_SEPARATOR = "--then"
DEFAULT_BRIDGE_PORT = 8765

CATEGORY_ORDER: Sequence[str] = (
    "Scene & In-Memory Code Management",
    "Status & Diagnostics",
    "Interaction & Transform",
    "3D Scratchpad & Annotations",
    "Analysis & Operations",
)

EXAMPLES_TEXT = """\
examples:
  # Create a new in-memory scene tab
  cad-bridge new-scene "My Animated Part"

  # Push in-memory Python code into the active viewer (zero files created)
  cad-bridge push-code "from cad.scene import CylinderModel; model = CylinderModel(10, 30)" my_part

  # Push code from stdin
  cat scene.py | cad-bridge push-code - my_part

  # Read active scene's source code
  cad-bridge code

  # Toggle cross-section clipping plane
  cad-bridge section Z 5.0
  cad-bridge section X 0.0 --flip
  cad-bridge section clear

  # Solidify cavity / plug hollow space
  cad-bridge solidify
  cad-bridge plug "Housing_Assembly" --plug-only

  # Switch between scenes (both on-disk and in-memory)
  cad-bridge scene "in_memory_scene"
  cad-bridge scene "parametric_demo"

  # Chain multiple commands in a single invocation
  cad-bridge select Box --then translate 10,0,0 --then camera reset
"""


def build_epilog(command_map: Mapping[str, BridgeCommand]) -> str:
    """Build grouped CLI help epilog from registered command metadata."""
    unique_commands: List[BridgeCommand] = []
    seen_ids: set[int] = set()
    for cmd in command_map.values():
        if id(cmd) not in seen_ids:
            seen_ids.add(id(cmd))
            unique_commands.append(cmd)

    grouped: Dict[str, List[BridgeCommand]] = {}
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


def build_parser(
    command_map: Optional[Mapping[str, BridgeCommand]] = None,
    default_port: int = DEFAULT_BRIDGE_PORT,
) -> argparse.ArgumentParser:
    """Construct the ArgumentParser for CollabBridge CLI commands."""
    commands = command_map if command_map is not None else get_command_map()
    parser = argparse.ArgumentParser(
        prog="cad-bridge",
        description="CollabBridge CLI: Query & Control Running 3D CAD Viewer",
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
        choices=sorted(commands.keys()),
        help="Action to perform (chain multiple commands with '--then')",
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Target scene name, object name, tool mode, or command parameter",
    )
    parser.add_argument(
        "value",
        nargs="?",
        default=None,
        help="Secondary parameter (e.g. delta [x,y,z], factor, or radius)",
    )
    parser.add_argument("--json", action="store_true", help="Output raw JSON response")
    parser.add_argument(
        "--details", "--detailed",
        dest="details",
        action="store_true",
        help="Include exact defect edge coordinates/bounds and shell breakdown (for print-check)",
    )
    parser.add_argument(
        "--ascii",
        "--ascii-stl",
        dest="ascii_stl",
        action="store_true",
        help="Export STL in ASCII format",
    )
    parser.add_argument("--flip", action="store_true", help="Invert section clipping plane normal")
    parser.add_argument("--clear", action="store_true", help="Clear section clipping plane")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace existing scenes when pushing a project",
    )
    parser.add_argument(
        "--close-holes",
        action="store_true",
        default=True,
        help="Close internal hub holes when filling cavity",
    )
    parser.add_argument(
        "--plug-only",
        action="store_true",
        help="Return cavity plug only rather than solid merge",
    )
    parser.add_argument(
        "--algorithm",
        "--cavity-algo",
        dest="algorithm",
        default=None,
        choices=["manifold", "linear_slice", "step_slice"],
        help="Cavity detection algorithm ('manifold', 'linear_slice', 'step_slice')",
    )
    parser.add_argument(
        "--auto-cap",
        dest="auto_cap",
        action="store_true",
        default=False,
        help="Auto-cap cavity openings at boundary in manifold mode",
    )
    parser.add_argument(
        "--no-auto-cap",
        dest="auto_cap",
        action="store_false",
        help="Disable auto-capping boundary openings",
    )
    parser.add_argument(
        "--axis",
        dest="axis",
        type=str,
        default="Z",
        choices=["X", "Y", "Z"],
        help="Cavity slicing axis (default: Z)",
    )
    parser.add_argument(
        "--step",
        dest="step",
        type=float,
        default=0.5,
        help="Layer slicing step in mm (default: 0.5)",
    )
    parser.add_argument(
        "--min-vol",
        "--min-volume",
        dest="min_vol",
        type=float,
        default=50.0,
        help="Minimum cavity volume in mm³ (default: 50.0)",
    )
    parser.add_argument(
        "--min-z",
        "--min-coord",
        dest="min_coord",
        type=float,
        default=None,
        help="Lower cutoff coordinate in mm",
    )
    parser.add_argument(
        "--max-z",
        "--max-coord",
        dest="max_coord",
        type=float,
        default=None,
        help="Upper cutoff coordinate in mm",
    )
    parser.add_argument(
        "--show-bones",
        dest="show_bones",
        action="store_true",
        help="Render Bone gizmos in screenshot output",
    )
    parser.add_argument(
        "--xray-bones",
        dest="xray_bones",
        action="store_true",
        help="Render translucent mesh with X-ray Bone gizmos in screenshot output",
    )
    parser.add_argument(
        "--bone-labels",
        dest="bone_labels",
        action="store_true",
        help="Draw bone name labels in screenshot output",
    )
    parser.add_argument(
        "--bone-axes",
        dest="bone_axes",
        action="store_true",
        help="Draw local RGB hinge (+X Red), dorsal (+Y Green), and shaft (+Z Blue) axes on each bone",
    )
    parser.add_argument(
        "--views",
        dest="views",
        type=str,
        default=None,
        help="Comma-separated views for multi-view screenshot contact sheet (e.g. 'front,side,iso')",
    )
    parser.add_argument(
        "--focus",
        dest="focus",
        type=str,
        default=None,
        help="Object or bone name to frame tightly in screenshot output",
    )
    parser.add_argument(
        "--rulers",
        "--grid-overlay",
        dest="show_rulers",
        action="store_true",
        help="Draw world-space millimeter coordinate grid and edge rulers in screenshot output",
    )
    parser.add_argument(
        "--ruler-step",
        dest="ruler_step",
        type=float,
        default=None,
        help="Optional millimeter ruler spacing for --rulers screenshots",
    )
    parser.add_argument(
        "--live",
        dest="live",
        action="store_true",
        help="Grab the live viewport framebuffer directly from the running viewer (instant snapshot)",
    )
    parser.add_argument(
        "--resolution",
        dest="resolution",
        type=str,
        default=None,
        help="Image resolution WxH for snapshot/screenshot (e.g. '1280x720')",
    )
    parser.add_argument(
        "--width",
        dest="width",
        type=int,
        default=None,
        help="Image width in pixels for snapshot/screenshot",
    )
    parser.add_argument(
        "--height",
        dest="height",
        type=int,
        default=None,
        help="Image height in pixels for snapshot/screenshot",
    )
    parser.add_argument(
        "--render-mode",
        dest="render_mode",
        type=str,
        default=None,
        help="Render mode for snapshot/screenshot (e.g. 'Shaded', 'Wireframe', 'Shaded + Wireframe')",
    )
    parser.add_argument(
        "--origin",
        dest="origin",
        type=str,
        default=None,
        help="Optional 3D origin 'x,y,z' for oblique scan-sections limb isolation",
    )
    parser.add_argument(
        "--radius",
        dest="radius",
        type=float,
        default=None,
        help="Optional cylindrical filter radius in mm for scan-sections with --origin",
    )
    parser.add_argument(
        "--min-branch-ratio",
        dest="min_branch_ratio",
        type=float,
        default=None,
        help="Minimum geodesic branch length ratio (0..1) for skeleton-graph extremity detection",
    )
    parser.add_argument(
        "--bend-angle",
        dest="bend_angle",
        type=float,
        default=None,
        help="Minimum turning angle in degrees for skeleton-graph bend joint detection",
    )
    parser.add_argument(
        "-p",
        "--port",
        type=int,
        default=None,
        help=f"Bridge HTTP port (default: from config or {default_port})",
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default=None,
        help="Directory containing CAD workspace configuration",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to CAD configuration file (.cadrc, .json, .toml)",
    )
    return parser


def _split_command_batches(raw_args: Sequence[str], separator: str = BATCH_SEPARATOR) -> List[List[str]]:
    """Split raw argv tokens into command segments delimited by ``separator``."""
    batches: List[List[str]] = []
    current: List[str] = []
    for token in raw_args:
        if token == separator:
            batches.append(current)
            current = []
        else:
            current.append(token)
    batches.append(current)
    return batches


def parse_bridge_args(
    argv: Optional[Sequence[str]] = None,
    command_map: Optional[Mapping[str, BridgeCommand]] = None,
    default_port: int = DEFAULT_BRIDGE_PORT,
) -> List[argparse.Namespace]:
    """
    Parse CLI arguments into a list of parsed command namespaces.

    Single-command invocations return a 1-element list. Multi-command batches
    separated by ``--then`` return one Namespace per command, inheriting
    connection/config options (``--port``, ``--config-dir``, ``--config``)
    from the first command unless explicitly overridden.
    """
    parser = build_parser(command_map=command_map, default_port=default_port)
    raw_args = list(sys.argv[1:] if argv is None else argv)

    if BATCH_SEPARATOR not in raw_args:
        return [parser.parse_args(raw_args)]

    segments = _split_command_batches(raw_args, separator=BATCH_SEPARATOR)
    if any(len(seg) == 0 for seg in segments):
        parser.error(f"Empty command segment around '{BATCH_SEPARATOR}'")

    parsed_list = [parser.parse_args(seg) for seg in segments]

    first = parsed_list[0]
    for ns in parsed_list[1:]:
        if ns.port is None:
            ns.port = first.port
        if ns.config_dir is None:
            ns.config_dir = first.config_dir
        if ns.config is None:
            ns.config = first.config

    return parsed_list


__all__ = [
    "BATCH_SEPARATOR",
    "CATEGORY_ORDER",
    "build_epilog",
    "build_parser",
    "parse_bridge_args",
]
