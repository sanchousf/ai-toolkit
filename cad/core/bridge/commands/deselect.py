"""Clear object selection in the running viewer."""

from __future__ import annotations

import argparse
from typing import Any

from .base import BridgeCommand, CommandContext


class DeselectCommand(BridgeCommand):
    name = "deselect"
    category = "Interaction & Transform"
    help = "Clear object selection"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        res = ctx.send_command("deselect", {})
        print(f"Result: {res}")
        return res
