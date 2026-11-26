"""Query live viewer status snapshot."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .base import BridgeCommand, CommandContext


class StatusCommand(BridgeCommand):
    name = "status"
    category = "Status & Diagnostics"
    help = "Query viewer state, bounding box, face counts, and camera"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        res = ctx.query_status()
        print(json.dumps(res, indent=2))
        return res
