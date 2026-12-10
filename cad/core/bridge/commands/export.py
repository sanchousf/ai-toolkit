"""Export current scene model to a CAD file or in-memory base64 payload."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .base import BridgeCommand, CommandContext


class ExportCommand(BridgeCommand):
    name = "export"
    category = "Analysis & Operations"
    usage = "export <path> [fmt]"
    help = "Export current scene model to STL, OBJ, GLB, etc."

    @classmethod
    def register_arguments(cls, parser: Any) -> None:
        parser.add_argument(
            "--ascii",
            "--ascii-stl",
            dest="ascii_stl",
            action="store_true",
            help="Export STL in ASCII format",
        )

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        if not args.target:
            print("Error: Specify output file path, e.g.: bridge.bat export model.glb (or 'memory' / '-' for in-memory)")
            sys.exit(1)
        target_p = args.target
        is_ascii = getattr(args, "ascii_stl", False) or getattr(args, "value", "") in ("ascii", "stl_ascii")
        if target_p in ("-", "memory"):
            res = ctx.send_command("export", {"in_memory": True, "format": args.value or "stl", "ascii": is_ascii})
        else:
            res = ctx.send_command("export", {"file_path": target_p, "format": args.value, "ascii": is_ascii})

        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            if res.get("in_memory"):
                fmt_desc = f"{res.get('format', '').upper()} (ASCII)" if res.get("ascii") else res.get("format", "").upper()
                print(f"Exported in memory: {res.get('size_bytes')} bytes ({fmt_desc})")
            else:
                print(f"Result: {res}")
        return res
