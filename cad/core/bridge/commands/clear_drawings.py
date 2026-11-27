"""Clear all 3D scratchpad drawn annotations."""

from __future__ import annotations

import argparse
from typing import Any

from .base import BridgeCommand, CommandContext


class ClearDrawingsCommand(BridgeCommand):
    name = "clear-drawings"
    category = "3D Scratchpad & Annotations"
    help = "Clear all 3D drawn annotations"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        res = ctx.send_command("drawings/clear", {})
        print(f"Result: {res}")
        return res
