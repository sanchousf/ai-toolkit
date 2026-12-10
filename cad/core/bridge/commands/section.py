"""Configure or clear the interactive cross-section clipping plane."""

from __future__ import annotations

import argparse
from typing import Any

from .base import BridgeCommand, CommandContext


class SectionCommand(BridgeCommand):
    name = "section"
    aliases = ("clip",)
    category = "Analysis & Operations"
    usage = "section, clip [ax] [off]"
    help = "Interactive clipping / cross-section plane (e.g. 'section Z 12.0', 'section X 0.0 --flip')"

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument("--flip", action="store_true", help="Invert section clipping plane normal")
        parser.add_argument("--clear", action="store_true", help="Clear section clipping plane")

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        if args.target in ("clear", "reset") or getattr(args, "clear", False):
            res = ctx.send_command("section", {"action": "clear"})
            print(f"Result: {res}")
            return res

        axis = args.target or "Z"
        offset = float(args.value) if args.value is not None else 0.0
        flip = bool(getattr(args, "flip", False))
        res = ctx.send_command("section", {"axis": axis, "offset": offset, "flip": flip, "enabled": True})
        print(f"Result: {res}")
        return res
