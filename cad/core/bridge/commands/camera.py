"""Reset or set camera preset in the running viewer."""

from __future__ import annotations

import argparse
from typing import Any

from .base import BridgeCommand, CommandContext


class CameraCommand(BridgeCommand):
    name = "camera"
    category = "Interaction & Transform"
    usage = "camera <preset>"
    help = "Reset or set camera view ('iso', 'top', 'front', etc.)"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        res = ctx.send_command("camera", {"action": args.target or "reset"})
        print(f"Result: {res}")
        return res
