"""Select an object by name in the running viewer."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from .base import BridgeCommand, CommandContext


class SelectCommand(BridgeCommand):
    name = "select"
    category = "Interaction & Transform"
    usage = "select <name>"
    help = "Select an object by name"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        if not args.target:
            print("Error: Specify object name, e.g.: python bridge.py select <object_name>")
            sys.exit(1)
        res = ctx.send_command("select", {"name": args.target})
        print(f"Result: {res}")
        return res
