"""Create a new isolated in-memory scene in the running viewer."""

from __future__ import annotations

import argparse
from typing import Any

from .base import BridgeCommand, CommandContext


class NewSceneCommand(BridgeCommand):
    name = "new-scene"
    aliases = ("create-scene",)
    category = "Scene & In-Memory Code Management"
    usage = "new-scene, create-scene"
    help = "Create a new isolated in-memory scene without modifying on-disk scenes"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        name_val = args.target or "New In-Memory Scene"
        res = ctx.send_command("scene/new", {"name": name_val})
        print(f"Result: {res}")
        return res
