"""Switch active scene in the running CAD viewer."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from .base import BridgeCommand, CommandContext


class SceneCommand(BridgeCommand):
    name = "scene"
    category = "Scene & In-Memory Code Management"
    usage = "scene <name>"
    help = "Switch to a specific scene (on-disk or in-memory)"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        if not args.target:
            print("Error: Specify target scene name, e.g.: python bridge.py scene test")
            sys.exit(1)
        res = ctx.send_command("scene", {"scene": args.target})
        print(f"Result: {res}")
        return res
