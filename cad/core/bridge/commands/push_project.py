"""Push a project directory (cad.config.json / scenes/) to the running viewer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from .base import BridgeCommand, CommandContext


class PushProjectCommand(BridgeCommand):
    name = "push-project"
    aliases = ("load-project",)
    category = "Scene & In-Memory Code Management"
    usage = "push-project, load-project"
    help = "Push a project directory (cad.config.json / scenes/) to running viewer"

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument(
            "--replace",
            action="store_true",
            help="Replace existing scenes when pushing a project",
        )

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        proj_dir = Path(args.target or ".").expanduser().resolve()
        if not proj_dir.is_dir():
            print(f"[CollabBridge Client Error] Project directory not found: {proj_dir}")
            sys.exit(1)
        payload = {
            "path": str(proj_dir),
            "default_scene": args.value,
            "replace": bool(getattr(args, "replace", False)),
        }
        res = ctx.send_command("project/load", payload)
        print(f"Result: {res}")
        return res
