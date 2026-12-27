"""List all currently running CAD viewer instances (GUI and headless)."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .base import BridgeCommand, CommandContext


class InstancesCommand(BridgeCommand):
    name = "instances"
    aliases = ("list-instances", "ps")
    category = "Status & Diagnostics"
    help = "List all running CAD viewer instances (GUI and headless) with their ports, workspaces, and active scenes"

    def register_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--no-probe",
            action="store_true",
            default=False,
            help="Skip live HTTP /status probe and return descriptor metadata only.",
        )

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        from ..collab_bridge import list_bridge_instances

        items = list_bridge_instances(probe_live=not bool(getattr(args, "no_probe", False)))
        res = {"count": len(items), "instances": items}
        print(json.dumps(res, indent=2))
        return res
