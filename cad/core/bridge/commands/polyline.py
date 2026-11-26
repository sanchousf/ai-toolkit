"""Convert a 3D scratchpad stroke into a PolylineModel."""

from __future__ import annotations

import argparse
from typing import Any

from .base import BridgeCommand, CommandContext


class PolylineCommand(BridgeCommand):
    name = "polyline"
    category = "3D Scratchpad & Annotations"
    usage = "polyline [idx] [thick]"
    help = "Convert stroke into a PolylineModel"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        thickness = float(args.target) if args.target else 1.5
        res = ctx.send_command("scratchpad/to_polyline", {"thickness": thickness})
        print(f"Result: {res}")
        return res
