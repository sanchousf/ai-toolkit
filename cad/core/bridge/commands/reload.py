"""Force reload active scene from disk or memory."""

from __future__ import annotations

import argparse
from typing import Any

from .base import BridgeCommand, CommandContext


class ReloadCommand(BridgeCommand):
    name = "reload"
    category = "Interaction & Transform"
    help = "Force reload active scene from disk or memory"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        res = ctx.send_command("reload", {"force": True})
        print(f"Result: {res}")
        return res
