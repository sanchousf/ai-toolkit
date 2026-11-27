"""Sweep a 3D scratchpad stroke into a solid tube CADPart."""

from __future__ import annotations

import argparse
from typing import Any

from .base import BridgeCommand, CommandContext


class SweepCommand(BridgeCommand):
    name = "sweep"
    category = "3D Scratchpad & Annotations"
    usage = "sweep [idx] [radius]"
    help = "Sweep 3D stroke into a solid tube CADPart"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        radius = float(args.target) if args.target else 2.5
        res = ctx.send_command("scratchpad/to_solid", {"radius": radius})
        print(f"Result: {res}")
        return res
