"""List or clear active 3D measurements."""

from __future__ import annotations

import argparse
from typing import Any

from .base import BridgeCommand, CommandContext


class MeasureCommand(BridgeCommand):
    name = "measure"
    category = "Interaction & Transform"
    usage = "measure [clear]"
    help = "List active 3D measurements or clear them"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        if args.target == "clear":
            res = ctx.send_command("measure", {"action": "clear"})
            print(f"Result: {res}")
            return res

        res = ctx.query_status()
        measures = res.get("measurements", [])
        if not measures:
            print("(No active measurements on scene. Switch to Measure tool [M] and click two points.)")
        else:
            print(f"=== Active Measurements ({len(measures)}) ===")
            for i, m in enumerate(measures, 1):
                p1 = m.get("point1", [0, 0, 0])
                p2 = m.get("point2", [0, 0, 0])
                dist = m.get("distance_mm", 0.0)
                print(
                    f"  #{i}: [{p1[0]:.1f}, {p1[1]:.1f}, {p1[2]:.1f}] -> "
                    f"[{p2[0]:.1f}, {p2[1]:.1f}, {p2[2]:.1f}] = {dist:.2f} mm"
                )
        return measures
