"""Inject or update in-memory scene code in the running viewer."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from .base import BridgeCommand, CommandContext


class PushCodeCommand(BridgeCommand):
    name = "push-code"
    aliases = ("load-code",)
    category = "Scene & In-Memory Code Management"
    usage = "push-code, load-code"
    help = "Inject / update in-memory scene code in running viewer (or '-' for stdin)"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        if args.target == "-":
            code_str = sys.stdin.read()
        elif args.target and (os.path.isfile(args.target) or args.target.endswith(".py")):
            code_str = Path(args.target).read_text(encoding="utf-8")
        elif args.target:
            code_str = args.target
        else:
            code_str = sys.stdin.read()
        name_val = args.value or "in_memory_scene"
        res = ctx.send_command("scene/code", {"code": code_str, "name": name_val})
        print(f"Result: {res}")
        return res
