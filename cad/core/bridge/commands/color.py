"""Query or set active scratchpad stroke color."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .base import BridgeCommand, CommandContext


class ColorCommand(BridgeCommand):
    name = "color"
    category = "3D Scratchpad & Annotations"
    usage = "color [name] [idx]"
    help = "Query or set stroke color"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        if args.target:
            s_idx = int(args.value) if args.value is not None else None
            res = ctx.send_command("scratchpad/color", {"color": args.target, "stroke_index": s_idx})
            print(f"Result: {res}")
            return res

        res = ctx.get_json("scratchpad/color", timeout=5.0)
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            print(f"Active Stroke Color: {res.get('active_color_name')} ({res.get('active_stroke_color')})")
            print(f"Available Palette: {', '.join(res.get('available_palette', {}).keys())}")
        return res
