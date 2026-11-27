"""Validate a scene file via the running viewer."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .base import BridgeCommand, CommandContext


class ValidateCommand(BridgeCommand):
    name = "validate"
    category = "Status & Diagnostics"
    usage = "validate <scene>"
    help = "Validate a scene file before switching"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        res = ctx.send_command("action/validate", {"type": "scene", "scene": args.target})
        print(json.dumps(res, indent=2))
        return res
