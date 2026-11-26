"""List active scene and all available scenes."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .base import BridgeCommand, CommandContext


class ScenesCommand(BridgeCommand):
    name = "scenes"
    category = "Scene & In-Memory Code Management"
    help = "List active scene and all available scenes"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        res = ctx.query_status()
        if getattr(args, "json", False):
            payload = {
                "active_scene": res.get("active_scene"),
                "available_scenes": res.get("available_scenes", []),
            }
            print(json.dumps(payload, indent=2))
        else:
            print(f"Active Scene: {res.get('active_scene')}")
            print(f"Available Scenes: {', '.join(res.get('available_scenes', []))}")
        return res
