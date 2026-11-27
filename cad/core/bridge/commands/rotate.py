"""Rotate selected or named object by rx,ry,rz degrees."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from .base import BridgeCommand, CommandContext


class RotateCommand(BridgeCommand):
    name = "rotate"
    category = "Interaction & Transform"
    usage = "rotate <rx,ry,rz>"
    help = "Rotate selected object in degrees"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        target_obj = args.target if args.value is not None else None
        vec_str = args.value if args.value is not None else args.target
        if not vec_str:
            print("Error: Specify rotation delta degrees, e.g.: python bridge.py rotate 0,0,45")
            sys.exit(1)
        delta = [float(x.strip()) for x in vec_str.split(",")]
        res = ctx.send_command("object/rotate", {"name": target_obj, "delta": delta})
        print(f"Result: {res}")
        return res
