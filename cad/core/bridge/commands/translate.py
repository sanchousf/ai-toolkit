"""Translate selected or named object by dx,dy,dz."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from .base import BridgeCommand, CommandContext


class TranslateCommand(BridgeCommand):
    name = "translate"
    category = "Interaction & Transform"
    usage = "translate <dx,dy,dz>"
    help = "Translate selected object (or target object)"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        target_obj = args.target if args.value is not None else None
        vec_str = args.value if args.value is not None else args.target
        if not vec_str:
            print("Error: Specify translation delta, e.g.: python bridge.py translate 10,0,0")
            sys.exit(1)
        delta = [float(x.strip()) for x in vec_str.split(",")]
        res = ctx.send_command("object/translate", {"name": target_obj, "delta": delta})
        print(f"Result: {res}")
        return res
