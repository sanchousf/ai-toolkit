"""Detect hollow cavities and plug/solidify with boolean union."""

from __future__ import annotations

import argparse
from typing import Any, Dict

from .base import BridgeCommand, CommandContext


class FillCavityCommand(BridgeCommand):
    name = "fill-cavity"
    aliases = ("cavity", "solidify", "plug")
    category = "Analysis & Operations"
    usage = "solidify, plug, fill-cavity [target]"
    help = "Detect hollow cavities and plug with boolean union (preserves assembly structure)"

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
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

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        target_obj = args.target if args.target not in ("--plug-only", "--close-holes") else None
        plug_only = bool(getattr(args, "plug_only", False) or args.command == "plug")
        close_holes = bool(getattr(args, "close_holes", True))
        cmd_data: Dict[str, Any] = {
            "target": target_obj,
            "plug_only": plug_only,
            "close_internal_holes": close_holes,
        }
        if getattr(args, "algorithm", None):
            cmd_data["algorithm"] = args.algorithm
        if getattr(args, "auto_cap", False):
            cmd_data["auto_cap"] = args.auto_cap
        if getattr(args, "axis", None):
            cmd_data["axis"] = args.axis
        if getattr(args, "step", None) is not None:
            cmd_data["step"] = args.step
        if getattr(args, "min_vol", None) is not None:
            cmd_data["min_volume"] = args.min_vol
        if getattr(args, "min_coord", None) is not None:
            cmd_data["min_coord"] = args.min_coord
        if getattr(args, "max_coord", None) is not None:
            cmd_data["max_coord"] = args.max_coord
        res = ctx.send_command("fill_cavity", cmd_data)
        print(f"Result: {res}")
        return res
