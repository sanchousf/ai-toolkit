"""Cleanly shut down a running CAD viewer instance (headless or GUI) via CollabBridge."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .base import BridgeCommand, CommandContext


class ShutdownCommand(BridgeCommand):
    name = "shutdown"
    aliases = ("close", "stop")
    category = "Viewer & Scene Control"
    help = "Cleanly shut down a running CAD viewer instance (especially headless sessions)"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        res = ctx.send_command("shutdown", {})
        print(json.dumps(res, indent=2))
        return res
