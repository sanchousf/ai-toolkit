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
