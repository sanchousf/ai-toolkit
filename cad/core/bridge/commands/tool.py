"""Set active viewport tool mode."""

from __future__ import annotations

import argparse
from typing import Any

from .base import BridgeCommand, CommandContext


class ToolCommand(BridgeCommand):
    name = "tool"
    category = "Interaction & Transform"
    usage = "tool [mode]"
    help = "Set active viewport tool mode ('select', 'translate', 'rotate', 'scale', 'measure')"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        mode = args.target or "select"
        res = ctx.send_command("tool", {"mode": mode})
        print(f"Tool mode: {res}")
        return res
