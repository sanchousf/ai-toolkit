"""Scale selected or named object uniformly or per-axis."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from .base import BridgeCommand, CommandContext


class ScaleCommand(BridgeCommand):
    name = "scale"
    category = "Interaction & Transform"
    usage = "scale <factor>"
    help = "Scale selected object"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        target_obj = args.target if args.value is not None else None
        val_str = args.value if args.value is not None else args.target
        if not val_str:
            print("Error: Specify scale factor, e.g.: python bridge.py scale 1.5")
            sys.exit(1)
        factor: Any = [float(x.strip()) for x in val_str.split(",")] if "," in val_str else float(val_str)
        res = ctx.send_command("object/scale", {"name": target_obj, "scale": factor})
        print(f"Result: {res}")
        return res
