"""Find optimal 3D print orientation to minimize overhangs."""

from __future__ import annotations

import argparse
from typing import Any

from .base import BridgeCommand, CommandContext


class AutoOrientCommand(BridgeCommand):
    name = "auto-orient"
    category = "Analysis & Operations"
    usage = "auto-orient [bed]"
    help = "Find optimal print orientation to minimize overhangs"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        bed = args.target or "bambu"
        res = ctx.send_command("analysis/auto_orient", {"bed_spec": bed})
        print(f"Result: {res}")
        return res
