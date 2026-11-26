"""Set assembly exploded view ratio (0.0 to 1.0)."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from .base import BridgeCommand, CommandContext


class ExplodeCommand(BridgeCommand):
    name = "explode"
    category = "Analysis & Operations"
    usage = "explode <ratio>"
    help = "Set assembly exploded view ratio (0.0 to 1.0)"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        if args.target is None:
            print("Error: Specify exploded ratio (0.0 to 1.0), e.g.: bridge.bat explode 0.5")
            sys.exit(1)
        ratio = float(args.target)
        res = ctx.send_command("assembly/explode", {"ratio": ratio})
        print(f"Result: {res}")
        return res
