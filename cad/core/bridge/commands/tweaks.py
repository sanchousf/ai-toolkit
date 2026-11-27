"""Inspect recorded UI property tweaks."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .base import BridgeCommand, CommandContext


class TweaksCommand(BridgeCommand):
    name = "tweaks"
    category = "Status & Diagnostics"
    help = "Inspect recorded UI parameter tweaks"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        res = ctx.query_status()
        tweaks = res.get("ui_tweaks", {})
        if tweaks:
            print(json.dumps(tweaks, indent=2))
        else:
            print("(No UI tweaks recorded)")
        return tweaks
