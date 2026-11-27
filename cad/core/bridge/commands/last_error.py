"""Show last recorded runtime error or diagnostics."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .base import BridgeCommand, CommandContext


class LastErrorCommand(BridgeCommand):
    name = "last-error"
    aliases = ("diagnostics",)
    category = "Status & Diagnostics"
    usage = "last-error, diagnostics"
    help = "Show last runtime error or exception traceback"

    def execute(self, args: argparse.Namespace, ctx: CommandContext) -> Any:
        res = ctx.get_json("diagnostics/last-error", timeout=10.0)
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
        else:
            err = res.get("last_error")
            if err:
                print("=== Last Recorded Error ===")
                print(f"Code: {err.get('code')} | Title: {err.get('title')}")
                print(f"Message: {err.get('message')}")
                if err.get("location"):
                    print(f"Location: {err.get('location')}")
                if err.get("hint"):
                    print(f"Hint: {err.get('hint')}")
            else:
                print("(No errors recorded)")
        return res
